"""Failure memory, cause-specific strategies and the error taxonomy of a run.

Failure memory (per task): a rejected answer is remembered with its normalized value, a
fingerprint of the cited evidence text, the cause code and the repairs already tried. The same
answer on the same evidence content is not checked again; new evidence or a technical correction
(a repaired citation, a re-read table) allows a new check.

Strategies: the next step follows the cause, not a generic "try again".

* source (MISSING_CITATION, MISATTRIBUTED_QUOTE) -> repair the source attribution
* parser (COLUMNS_NOT_FOUND, TABLE_PARSER) -> prepare the data again (table view, other mode)
* logic (CONTRADICTION, WRONG_ROLE, WRONG_ENTITY_TYPE, WRONG_AGGREGATION) -> change the solution
* missing (MISSING_INFORMATION) -> targeted research for the missing fact
* repeated (same cause twice for the same answer) -> alternative strategy

Taxonomy: every task outcome and failed event gets exactly one class (CLASSES), so that a
report can separate model errors from infrastructure.
"""

import hashlib
import re

from .spans import norm

CLASSES = (
    "MODEL_REASONING_ERROR", "MODEL_TOOL_SELECTION_ERROR", "MODEL_ARGUMENT_ERROR", "MODEL_OUTPUT_FORMAT_ERROR",
    "TOOL_EXECUTION_ERROR", "SOURCE_ACCESS_ERROR", "SOURCE_EXTRACTION_ERROR", "TABLE_PARSER_ERROR",
    "CITATION_ERROR", "VERIFICATION_ERROR", "MISSING_RESOURCE", "CONTEXT_LIMIT", "TIMEOUT", "REPEATED_ACTION",
    "INSUFFICIENT_EVIDENCE", "INFRASTRUCTURE_ERROR",
)

CATEGORY = {
    "MISSING_CITATION": "source", "MISATTRIBUTED_QUOTE": "source",
    "COLUMNS_NOT_FOUND": "parser", "TABLE_PARSER": "parser",
    "CONTRADICTION": "logic", "WRONG_ROLE": "logic", "WRONG_ENTITY_TYPE": "logic", "WRONG_AGGREGATION": "logic",
    "FORMAT_ERROR": "format", "REJECTED": "logic",
    "MISSING_INFORMATION": "missing",
}
STRATEGY = {
    "source": "repair the source attribution: cite the opened fact that contains the quoted text",
    "parser": "prepare the data again: read the same page as a table (tables_only) or in the other mode, "
              "then select the row in code",
    "logic": "change the solution: the rejected value contradicts the evidence; choose the candidate the "
             "evidence links to the asked relation",
    "missing": "research the missing fact directly (one targeted search or read)",
    "format": "keep the value, fix only the answer format",
    "repeated": "the same failure happened again: use an alternative strategy (another source type, "
                "another page section, or compose the answer from the evidence already read)",
}


def category(code):
    return CATEGORY.get(code or "", "logic" if code else "missing")


def fingerprint(facts):
    """Hash of the cited evidence: source URL and text. Fact IDs are excluded, so the same page
    text read again under a new ID is not new evidence; another source with the same text is."""
    h = hashlib.sha1()
    for text in sorted(str(f.get("url") or (f.get("arguments") or {}).get("url") or f.get("source", ""))
                       + "\n" + " ".join(str(f.get("text", "")).split()) for f in facts):
        h.update(text.encode("utf-8", "replace"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def strategy(rejected, answer, code):
    """(category, instruction) for the next step after a rejection of answer with code."""
    entry = (rejected or {}).get(norm(answer)) or {}
    same = sum(1 for a in entry.get("attempts", []) if a.get("code") == code)
    cat = "repeated" if same >= 2 else category(code)
    return cat, STRATEGY[cat]


def seen_content(rejected, answer, print_):
    """True when this answer was already rejected on exactly this evidence content."""
    entry = (rejected or {}).get(norm(answer))
    return bool(entry) and any(a.get("fingerprint") == print_ and not a.get("corrected")
                               for a in entry.get("attempts", []))


# --- taxonomy ---------------------------------------------------------------------------------

def classify_event(e):
    """The class of one failed event, or None for events that are not failures."""
    action = e.get("action")
    if e.get("error_class") in CLASSES:
        return e["error_class"]
    text = " ".join(str(e.get(k) or "") for k in ("error_message", "detail", "reason", "error"))
    if action == "tool" and not e.get("success"):
        if e.get("duplicate") or "already attempted" in text or "BLOCKED" in text:
            return "REPEATED_ACTION"
        if "Invalid call" in text or "File scope" in text:
            return "MODEL_ARGUMENT_ERROR"
        if re.search(r"\bHTTP (?:40[0-9]|41\d|42\d|45\d)\b|source paused|forbidden", text):
            return "SOURCE_ACCESS_ERROR"
        if re.search(r"time(?:d)?\s?out", text, re.I):
            return "TIMEOUT"
        if re.search(r"HTTP 5\d\d|getaddrinfo|ConnectError|Connection|HTTP 202|HTTP 429", text):
            return "SOURCE_ACCESS_ERROR"
        if re.search(r"No usable evidence|Empty|no readable text", text, re.I):
            return "SOURCE_EXTRACTION_ERROR"
        return "TOOL_EXECUTION_ERROR"
    if action in ("model_error", "planner_error"):
        kind = e.get("kind") or e.get("error_kind") or ""
        if kind in ("model_unreachable", "model_http"):
            return "INFRASTRUCTURE_ERROR"
        if kind in ("context_budget",):
            return "CONTEXT_LIMIT"
        if kind == "timeout":
            return "TIMEOUT"
        return "MODEL_OUTPUT_FORMAT_ERROR"
    if action == "context_overflow":
        return "CONTEXT_LIMIT"
    if action == "repeat_rejection":
        return "REPEATED_ACTION"
    if action in ("video_unavailable", "attachment_error"):
        return "MISSING_RESOURCE"
    if action == "verify_error":
        code = e.get("code") or ""
        if code in ("MISSING_CITATION", "MISATTRIBUTED_QUOTE") or "quote not found" in text:
            return "CITATION_ERROR"
        if code in ("COLUMNS_NOT_FOUND", "TABLE_PARSER") or "no opened table has columns" in text:
            return "TABLE_PARSER_ERROR"
        if "already rejected" in text:
            return "REPEATED_ACTION"
        return "VERIFICATION_ERROR"
    return None


def final_cause(row, trace):
    """One class for a task that ended without a verified answer, else None.

    The last decisive event wins: a missing resource or infrastructure failure explains an empty
    answer better than the verification errors it caused.
    """
    if row.get("status") == "ok" and str(row.get("answer", "")).strip():
        return None
    if row.get("status") == "timeout":
        return "TIMEOUT"
    classes = [c for e in trace if (c := classify_event(e))]
    for wanted in ("MISSING_RESOURCE", "INFRASTRUCTURE_ERROR"):
        if wanted in classes:
            return wanted
    partial = next((e for e in reversed(trace) if e.get("action") == "partial"), {})
    message = str(partial.get("error_message") or "")
    if partial.get("error_class") in CLASSES:
        return partial["error_class"]
    if "quote not found" in message or "MISATTRIBUTED" in message:
        return "CITATION_ERROR"
    if "no opened table has columns" in message:
        return "TABLE_PARSER_ERROR"
    if partial.get("reason") == "verify_rejections":
        return "REPEATED_ACTION" if "REPEATED_ACTION" in classes[-3:] else "VERIFICATION_ERROR"
    if partial.get("reason") in ("no_progress", "step_limit"):
        access = sum(c == "SOURCE_ACCESS_ERROR" for c in classes)
        if access >= 2:
            return "SOURCE_ACCESS_ERROR"
        return "INSUFFICIENT_EVIDENCE"
    if row.get("status") == "error":
        return "INFRASTRUCTURE_ERROR" if re.search(r"ConnectError|11434|Ollama", str(row.get("error_message"))) \
            else "TOOL_EXECUTION_ERROR"
    return classes[-1] if classes else "INSUFFICIENT_EVIDENCE"
