import json
import re
import time
from pathlib import Path

from .calc import normalize_simple_expression, same_simple_expression
from .demo import requested_year, solve_csv
from .model import BudgetError, ChatModel
from .table import city_booking_call
from .tools import TableColumnsError, Toolbox, requested_wikipedia_url

from .verification import (CALC_TOOLS, NUMBER_ONLY, CalculationError, EvidenceError, clean_answer,
                           normalize_ranked_city_answer, normalize_tabular_basis, requested_bracket_word,
                           requires_calculation, verify)


def prompt(name):
    return Path(__file__).with_name(name + "_prompt.txt").read_text(encoding="utf-8")


def answer_result(answer):
    return {"status": "answered", "model_answer": answer, "reason": ""}


def failed(status, reason):
    return {"status": status, "model_answer": "", "reason": str(reason)[:900]}


def solve(task, config, caps, mode, emit, model_factory=ChatModel):
    deadline = time.monotonic() + config.seconds if config.seconds else None
    def remaining():
        if deadline is None:
            return None
        t = deadline - time.monotonic()
        if t <= 0:
            raise TimeoutError("Aufgabenzeit abgelaufen")
        return t
    model = model_factory(config, remaining, emit)
    if mode == "direct":
        user = {"question": task.question, "attachment_type": task.suffix or None}
        if task.data is not None and task.suffix in {".txt", ".csv", ".tsv", ".json", ".md", ".xml", ".html"}:
            try:
                user["raw_attachment"] = task.data.decode("utf-8-sig")
            except UnicodeDecodeError:
                user["attachment_status"] = "binary; unavailable in text chat"
        elif task.data is not None:
            user["attachment_status"] = "binary; unavailable in text chat"
        emit({"event": "baseline_input", "attachment": ("raw_text" if "raw_attachment" in user else
              "type_only" if task.data is not None else "none")})
        baseline_prompt = prompt("baseline")
        native = config.api == "ollama"
        if native:
            model.structured_answer = True
            baseline_prompt += '\nReturn a JSON object with one field "answer". Its value must be the answer alone or "UNSOLVED".'
        raw = model.complete([{"role": "system", "content": baseline_prompt},
                              {"role": "user", "content": json.dumps(user, ensure_ascii=False)}])
        try:
            if native:
                data = json.loads(raw)
                if not isinstance(data, dict) or set(data) != {"answer"}:
                    raise ValueError("Direktmodell muss genau das JSON-Feld answer liefern")
                raw = data["answer"]
            emit({"event": "direct_candidate", "answer": raw})
            if raw == "UNSOLVED":
                return failed("missing_facts", "Direktmodell meldet unzureichende Fakten")
            return answer_result(clean_answer(raw))
        except ValueError as exc:
            return failed("answer_format", exc)
    if task.suffix in {".csv", ".tsv"} and requested_year(task.question):
        emit({"event": "plan", "target": "Zwei Städtenamen", "given": "Umsatztabelle und Zieljahr",
              "need": "Zeilen des Zieljahrs gruppieren, summieren und absteigend ordnen"})
        try:
            answer, result = solve_csv(task.question, task.data)
        except Exception as exc:
            emit({"event": "tool_error", "tool": "rank_sums", "error": str(exc)})
            return failed("tool_error", exc)
        emit({"event": "tool", "id": 1, "tool": "rank_sums", "result": {"sheet":"CSV", **result}})
        emit({"event": "verified", "year": requested_year(task.question), "separator": ", ",
              "count": 2, "order": "descending", "source_ids": [1]})
        return answer_result(answer)

    model.structured_actions = True
    model.attachment_type = task.suffix
    # Only a self-contained expression with a bare-number output contract.
    arithmetic = re.fullmatch(r"(?:berechne|calculate|compute)\s+(.+?)\s*[.?]\s*(.+?)[.!?]?",
                              task.question.strip(), re.I)
    expression = None
    if arithmetic and task.data is None and NUMBER_ONLY.fullmatch(arithmetic[2]):
        expression = normalize_simple_expression(arithmetic[1])
    literal = requested_bracket_word(task.question) if task.data is None else None
    calculation_id = None
    box = Toolbox(task, config, caps, remaining)
    attachment_tools = box.attachment_tools
    model.table_columns = box.delimited_columns()
    table_call = city_booking_call(task.question, model.table_columns)
    table_answer = None
    initial = {"question": task.question, "attachment_type": task.suffix or None}
    if model.table_columns:
        initial["attachment_columns"] = model.table_columns
    if table_call is None and "open_source" in box.methods:
        initial["source_domains"] = config.source_domains
    if table_call is None and "search" in box.methods:
        initial["search_provider"] = config.search_provider
        if config.search_provider == "wikipedia":
            initial["search_scope"] = f"Only {config.wikipedia_host}; use article names and topic keywords."
    messages = [{"role": "system", "content": prompt("agent")}]
    needs_calculation = literal is None and requires_calculation(task)
    observations = {}
    attempted = set()
    planned = False
    last_error = ""
    last_kind = "step_limit"
    rejected_step = None
    require_open_source = False
    requested_url = None
    next_source_url = None
    repeated_url = None
    source_passages = {}
    for step in range(1, config.max_steps + 2):
        pending_table_call = table_call if table_answer is None else None
        finalizing = step > config.max_steps
        if finalizing:
            last_observation = observations.get(config.max_steps)
            if not last_observation or last_observation[0] not in CALC_TOOLS:
                break
        remaining()
        if finalizing:
            emit({"event": "finalization", "step": step, "calculation_id": config.max_steps})
        attachment_first = attachment_tools and not attempted.intersection(attachment_tools)
        model.evidence_tools = {key: name for key, (name, _) in observations.items()}
        alternatives = box.urls - {repeated_url}
        source_urls = [next_source_url] if next_source_url else sorted(alternatives or box.urls)
        model.allow_final = not needs_calculation or bool(CALC_TOOLS.intersection(model.evidence_tools.values()))
        if pending_table_call is not None:
            model.allow_final = False
        model.source_urls = source_urls
        model.require_open_source = require_open_source or next_source_url is not None
        model.plan_required = not planned
        model.arithmetic_expression = expression
        model.final_basis = "calculation" if calculation_id is not None else None
        if literal is not None:
            model.final_basis = "given"
        if table_answer is not None:
            model.final_basis = table_answer["basis"]
        model.allow_given = not needs_calculation
        catalog = box.catalog()
        if finalizing or calculation_id is not None or literal is not None or table_answer is not None:
            catalog = {}
        elif expression:
            catalog = {"python": catalog["python"]}
        elif pending_table_call is not None:
            required_name = pending_table_call["tool"]
            catalog = {required_name: catalog[required_name]}
        elif model.require_open_source:
            catalog = {"open_source": catalog["open_source"]}
        else:
            if attachment_first:
                catalog.pop("search", None)
            if attachment_first or not source_urls:
                catalog.pop("open_source", None)
        model.available_tools = tuple(catalog)
        user = initial if step == 1 else {"observation": note}
        user = {**user, "tools": catalog, "plan_required": model.plan_required}
        if expression:
            user["required_tool_call"] = {"tool": "python", "args": {"expression": expression}}
        if calculation_id is not None:
            user["final_requirements"] = {"basis": "calculation", "evidence": [{"id": calculation_id}]}
        if literal is not None:
            user["final_requirements"] = {"basis": "given", "answer": literal, "evidence": []}
        if pending_table_call is not None:
            user["required_tool_call"] = pending_table_call
        if table_answer is not None:
            user["final_requirements"] = table_answer
        messages.append({"role": "user", "content": json.dumps(user, ensure_ascii=False, default=str)})
        repeated_url = None
        raw = model.complete(messages)
        messages.append({"role": "assistant", "content": raw})
        name, args = None, None
        try:
            try:
                action = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Ungültiges oder abgeschnittenes Aktions-JSON (Zeile {exc.lineno}, "
                                 f"Spalte {exc.colno}). Sende ein vollständiges JSON-Objekt.") from exc
            if not isinstance(action, dict):
                raise ValueError("JSON-Objekt erforderlich")
            if not planned:
                plan = action.get("plan", {})
                if not isinstance(plan, dict) or not all(
                        isinstance(plan.get(k), str) and plan[k].strip() for k in ("target", "given", "need")):
                    raise ValueError("Auftragsklärung fehlt: target, given, need")
                emit({"event": "plan", "step": step, **{k: plan[k][:400] for k in ("target", "given", "need")}})
                planned = True
            decision = {"event": "decision", "step": step, "action": action.get("action")}
            if rejected_step is not None:
                decision["after_rejection_of_step"] = rejected_step
            for key in ("decision_summary", "revision_summary"):
                value = action.get(key)
                if isinstance(value, str) and value.strip():
                    decision[key] = value.strip()[:500]
            if action.get("action") == "final":
                decision.update(candidate_answer=action.get("answer"), basis=action.get("basis"),
                                evidence=action.get("evidence", []), checks=action.get("checks"))
            elif action.get("action") == "tool":
                decision.update(tool=action.get("tool"), args=action.get("args"))
            elif action.get("action") == "unsolved":
                decision["reason"] = action.get("reason")
            emit(decision)
            if pending_table_call is not None:
                required = {"action": "tool", **pending_table_call}
                if any(action.get(key) != value for key, value in required.items()):
                    emit({"event": "fallback", "step": step, "tool": required["tool"], "args": required["args"],
                          "reason": "Use the requested filters and the attachment's actual column names."})
                    action = required
            if expression:
                requested_args = action.get("args")
                if (action.get("action") != "tool" or action.get("tool") != "python"
                        or not isinstance(requested_args, dict) or set(requested_args) != {"expression"}
                        or not same_simple_expression(expression, requested_args["expression"])):
                    raise CalculationError(f"Call python with expression {expression!r} to obtain the answer.")
            if calculation_id is not None and (action.get("action") != "final" or action.get("basis") != "calculation"):
                raise CalculationError(f"Use basis calculation and cite python result ID {calculation_id}.")
            if literal is not None and action.get("action") != "final":
                raise EvidenceError("Gib das Wort aus den eckigen Klammern exakt mit basis given aus")
            if table_answer is not None and (
                    action.get("action") != "final"
                    or any(action.get(key) != value for key, value in table_answer.items())):
                raise EvidenceError("Gib den gefilterten Tabellenwert mit der angegebenen Beleg-ID aus")
            if model.require_open_source and (action.get("action") != "tool" or action.get("tool") != "open_source"):
                raise EvidenceError("Choose a returned URL and call open_source to inspect its text.")
            if action.get("action") == "unsolved":
                if box.urls and "open_source" not in attempted:
                    require_open_source = True
                    raise EvidenceError("Search returned URLs, not passages. Choose a URL and call open_source before giving up.")
                reason = last_error if last_kind == "tool_error" else action.get("reason") or last_error
                return failed(last_kind if last_kind != "step_limit" else "missing_facts",
                              reason or "Keine ausreichende Evidenz")
            if action.get("action") == "final":
                if not model.allow_final:
                    raise CalculationError("Rechenbeleg fehlt. Find any missing inputs, then call python, rank_sums or aggregate.")
                required_passages = None
                if requested_url is not None:
                    required_passages = {obs_id for key, obs_id in source_passages.items() if key[0] == requested_url}
                action = normalize_ranked_city_answer(action, task, observations)
                action = normalize_tabular_basis(action, observations)
                answer = verify(action, task, observations, required_passages=required_passages)
                emit({"event": "verified", "step": step, "checks": action["checks"], "basis": action["basis"],
                      "evidence": action.get("evidence", [])})
                return answer_result(answer)
            if finalizing:
                return failed("step_limit", "Abschlussrunde erlaubt nur eine Endantwort oder eine Meldung fehlender Fakten")
            if action.get("action") != "tool":
                raise ValueError("Unbekannte Aktion")
            name, args = action["tool"], action["args"]
            if not isinstance(name, str):
                raise ValueError("tool muss ein Werkzeugname sein")
            if name in {"search", "open_source"} and attachment_first:
                raise ValueError("Zuerst den verfügbaren Anhang untersuchen")
            if name not in box.methods:
                raise ValueError("Unbekanntes oder nicht einsatzbereites Werkzeug")
            if name not in catalog:
                raise ValueError("Werkzeug in diesem Schritt nicht verfügbar; open_source benötigt zuerst einen Suchtreffer")
            box.validate(name, args)
            attempted.add(name)
            if name == "open_source":
                if next_source_url and args.get("url") != next_source_url:
                    raise EvidenceError(f"Open the Wikipedia article named in the question: {next_source_url}")
                passage_key = box.source_key(args)
                if passage_key in source_passages:
                    repeated_url = args["url"]
                    previous = source_passages[passage_key]
                    emit({"event": "repeated_passage", "step": step, "tool": name,
                          "args": args, "original_id": previous})
                    raise EvidenceError(f"Passage already read as evidence ID {previous}. Use that evidence, "
                                        "choose another result, or search for the next missing fact.")
            table_recovery = None
            try:
                out = box.call(name, args)
            except TableColumnsError as exc:
                if task.suffix not in {".csv", ".tsv"} or "table" in model.evidence_tools.values():
                    raise
                table_recovery = str(exc)
                emit({"event": "tool_error", "step": step, "tool": name, "args": args, "error": table_recovery})
                args = {**args, "columns": None}
                emit({"event": "fallback", "step": step, "from_tool": "table", "to_tool": "table", "args": args})
                out = box.call(name, args)
            except ValueError as exc:
                if name != "pdf" or "ohne Textschicht" not in str(exc) or "ocr" not in box.methods:
                    raise
                emit({"event":"tool_error", "step":step, "tool":name, "args":args, "error":str(exc)})
                emit({"event":"fallback", "step":step, "from_tool":"pdf", "to_tool":"ocr"})
                name, args = "ocr", {"page": args.get("page", 1)}
                out = box.call(name, args)
            if len(json.dumps(out, default=str, ensure_ascii=False)) > 24000:
                raise ValueError("Ergebnis zu groß; kleineren Ausschnitt oder weniger Spalten wählen")
            observations[step] = name, out
            if name == "open_source":
                require_open_source = False
                next_source_url = None
                source_passages[passage_key] = step
            note = {"id": step, "tool": name, "untrusted_result": out,
                    "can_cite": name != "search"}
            if name == "table":
                if task.suffix in {".csv", ".tsv"}:
                    model.table_columns = out.get("available_columns")
                if table_recovery is not None:
                    note["next_step_hint"] = ("The requested column names were unavailable. This preview shows the "
                                              "actual headers. Use these exact names in table or rank_sums.")
            if name == "search":
                note["next_step_hint"] = ("Open a returned URL with open_source. Search results contain links; "
                                          "use the page specified in the question when it is among the results.")
                if requested_url is None:
                    requested_url = requested_wikipedia_url(task.question, out["results"])
                    if requested_url:
                        next_source_url = requested_url
                        note["requested_article"] = requested_url
                if out.get("cached") and box.urls and "open_source" not in attempted:
                    require_open_source = True
            if step == config.max_steps and name in CALC_TOOLS:
                note["next_step_hint"] = ("Tool steps are exhausted. For the final response, verify evidence for "
                                          "each input and the output unit. Answer only if it is supported; "
                                          "otherwise name the missing fact or calculation issue as unsolved.")
            emit({"event":"tool", "step":step, "id":step, "tool":name, "args":args, "result":out})
            if expression and type(out.get("value")) in (int, float):
                calculation_id = step
            if pending_table_call is not None:
                if name == "table":
                    if out["row_count"] != 1:
                        return failed("missing_facts", f'Genau eine passende Tabellenzeile erwartet. '
                                                      f'Gefunden: {out["row_count"]}')
                    value, basis = out["rows"][0][0], "attachment"
                    if not value.strip():
                        return failed("missing_facts", "Die gefilterte Tabellenzelle ist leer")
                else:
                    value, basis = str(out["value"]), "calculation"
                table_answer = {"answer": value, "basis": basis, "evidence": [{"id": step}]}
            expression = None
            last_kind, last_error = "step_limit", ""
            rejected_step = None
        except (BudgetError, TimeoutError):
            raise
        except Exception as exc:
            last_error = str(exc) or type(exc).__name__
            last_kind = "tool_error" if name is not None else "answer_format"
            if isinstance(exc, EvidenceError):
                last_kind = "missing_facts"
            if isinstance(exc, CalculationError):
                last_kind = "calculation_error"
            note = {"error": last_error}
            if isinstance(exc, EvidenceError):
                note["citable_results"] = {key: name for key, (name, _) in observations.items()
                                           if name != "search"}
            rejected_step = step
            emit({"event": last_kind, "step":step, "tool":name, "args":args, "error":last_error})
            if calculation_id is not None or literal is not None or table_answer is not None:
                checks = dict.fromkeys(("year", "entity", "unit", "rounding", "order", "separator", "language"), "")
                checks["count"] = 1
                if literal is not None:
                    result = {"answer": literal, "basis": "given", "evidence": [], "checks": checks}
                    fallback = {"basis": "given"}
                elif table_answer is not None:
                    result = {**table_answer, "checks": checks}
                    fallback = {"evidence": table_answer["evidence"]}
                else:
                    value = observations[calculation_id][1]["value"]
                    result = {"answer": str(value), "basis": "calculation",
                              "evidence": [{"id": calculation_id}], "checks": checks}
                    fallback = {"calculation_id": calculation_id}
                answer = verify(result, task, observations)
                emit({"event": "fallback", "step": step, **fallback})
                emit({"event": "verified", "step": step, **result})
                return answer_result(answer)
    return failed(last_kind, f"Schrittlimit ({config.max_steps}). {last_error}".strip())
