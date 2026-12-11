import json
import os
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.error import HTTPError


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class BudgetError(Exception):
    pass


def action_schema(first_turn, arithmetic_expression=None, available_tools=None, evidence_tools=None,
                  source_urls=None, require_open_source=False, allow_final=True):
    """Constrain local agent replies to the fields the solver understands."""
    text = {"type": "string"}
    def record(fields, required):
        return {"type": "object", "properties": fields, "required": required,
                "additionalProperties": False}

    summaries = {"decision_summary": text, "revision_summary": text}
    plan = record(dict.fromkeys(("target", "given", "need"), text), ["target", "given", "need"])
    if arithmetic_expression is not None:
        args = record({"expression": {"enum": [arithmetic_expression]}}, ["expression"])
        fields = {"action": {"enum": ["tool"]}, "tool": {"enum": ["python"]}, "args": args,
                  "plan": plan}
        return record({**fields, **summaries}, list(fields))
    integer = {"type": "integer"}
    source = record({"url": text if source_urls is None else {"enum": source_urls},
                     "needle": text, "offset": integer, "page": integer}, ["url"])
    if require_open_source:
        fields = {"action": {"enum": ["tool"]}, "tool": {"enum": ["open_source"]}, "args": source}
        return record({**fields, **summaries}, list(fields))
    checks = dict.fromkeys(("year", "entity", "unit", "rounding", "order", "separator", "language"), text)
    checks["count"] = integer
    evidence = {"type": "array", "items": record({"id": integer, "quote": text}, ["id"])}
    if evidence_tools is not None:
        passages = [key for key, name in evidence_tools.items() if name == "open_source"]
        other = [key for key, name in evidence_tools.items() if name not in {"search", "open_source"}]
        citations = []
        if passages:
            citations.append(record({"id": {"enum": passages}, "quote": text}, ["id", "quote"]))
        if other:
            citations.append(record({"id": {"enum": other}, "quote": text}, ["id"]))
        if not citations:
            evidence["maxItems"] = 0
        else:
            evidence["items"] = citations[0] if len(citations) == 1 else {"oneOf": citations}
    variants = []
    generic_args = {"type": "object", "additionalProperties": True}
    tool_actions = []
    if available_tools is None:
        tool_actions.append(("tool", {"tool": text, "args": generic_args}))
    else:
        typed_tools = {
            "python": record({"expression": text}, ["expression"]),
            "search": record({"query": text}, ["query"]),
            "open_source": source,
        }
        for name, args in typed_tools.items():
            if name in available_tools and (name != "open_source" or source_urls != []):
                tool_actions.append(("tool", {"tool": {"enum": [name]}, "args": args}))
        others = [name for name in available_tools if name not in typed_tools]
        if others:
            tool_actions.append(("tool", {"tool": {"enum": others}, "args": generic_args}))
    bases = ["attachment", "research", "calculation"]
    if evidence_tools is None or "search" not in evidence_tools.values():
        bases.insert(0, "given")
    if allow_final:
        tool_actions.append(("final", {"answer": text, "basis": {"enum": bases},
                                       "evidence": evidence, "checks": record(checks, list(checks))}))
    tool_actions.append(("unsolved", {"reason": text}))
    for action, fields in tool_actions:
        properties = {"action": {"enum": [action]}}
        properties["plan"] = plan
        properties.update(fields)
        required = [key for key in properties if first_turn or key != "plan"]
        variants.append(record({**properties, **summaries}, required))
    return {"oneOf": variants}


class ChatModel:
    """OpenAI-compatible chat completions. No tools or automatic retries at provider."""
    def __init__(self, config, remaining, emit):
        self.available_tools = None
        self.evidence_tools = None
        self.source_urls = None
        self.require_open_source = False
        self.allow_final = True
        self.arithmetic_expression = None
        self.structured_actions = False
        self.structured_answer = False
        self.c = config
        self.remaining = remaining
        self.emit = emit
        self.call_number = 0
        self.charged_tokens = 0

    def complete(self, messages):
        if not self.c.model_ready():
            raise ValueError(f"Modellschlüssel fehlt: {self.c.key_env}")
        c = self.c
        # Reserve a conservative byte-based token upper estimate including chat framing.
        input_bound = len(json.dumps(messages, ensure_ascii=False).encode()) + 256 + 32*len(messages)
        token_reserve = input_bound + c.output_tokens
        if self.charged_tokens + token_reserve > c.total_tokens:
            raise BudgetError("Nächster Modellaufruf überschreitet das konfigurierte Tokenbudget")
        self.charged_tokens += token_reserve
        self.call_number += 1
        self.emit({"event": "request", "call": self.call_number,
                   "reserved_tokens": token_reserve})
        headers = {"Content-Type": "application/json"}
        if c.key_env:
            headers["Authorization"] = "Bearer " + os.environ[c.key_env]
        body = {"model": c.model, "messages": messages, c.token_parameter: c.output_tokens}
        url = c.endpoint.rstrip("/") + "/chat/completions"
        if c.ollama_think is not None:
            url = c.endpoint.rstrip("/").removesuffix("/v1") + "/api/chat"
            body = {"model": c.model, "messages": messages, "think": c.ollama_think,
                    "stream": False, "options": {"num_predict": c.output_tokens}}
            if self.structured_actions:
                body["format"] = action_schema(not any(msg["role"] == "assistant" for msg in messages),
                                               self.arithmetic_expression, self.available_tools, self.evidence_tools,
                                               self.source_urls, self.require_open_source, self.allow_final)
            elif self.structured_answer:
                body["format"] = {
                    "type": "object", "required": ["answer"], "additionalProperties": False,
                    "properties": {"answer": {"type": "string", "description": "Only the requested answer"}},
                }
            if self.structured_actions or self.structured_answer:
                body["options"]["temperature"] = 0
                body["options"]["repeat_penalty"] = c.ollama_repeat_penalty
        req = Request(url, data=json.dumps(body).encode(), headers=headers)
        try:
            with build_opener(NoRedirect()).open(req, timeout=self.remaining()) as resp:
                response = json.loads(resp.read(2_000_000))
        except HTTPError as exc:
            reason = str(exc.reason)
            with exc:
                if c.ollama_think is not None:
                    try:
                        data = json.loads(exc.read(4096))
                        detail = data.get("error") if isinstance(data, dict) else None
                        if isinstance(detail, str) and detail.strip():
                            key = os.getenv(c.key_env) if c.key_env else None
                            if key:
                                detail = detail.replace(key, "[redacted]")
                            reason += " | Ollama: " + " ".join(detail.split())[:400]
                    except (ValueError, OSError):
                        pass
            raise ValueError(f"Modellendpunkt HTTP {exc.code}: {reason}") from exc
        u = response.get("usage") or {}
        n, m = u.get("prompt_tokens"), u.get("completion_tokens")
        if c.ollama_think is not None:
            n, m = response.get("prompt_eval_count"), response.get("eval_count")
        if type(n) is int and type(m) is int and min(n, m) >= 0:
            self.charged_tokens += n + m - token_reserve
        else:
            n, m = None, None
        self.emit({"event": "usage", "call": self.call_number, "model": response.get("model"), "input_tokens": n,
                   "output_tokens": m})
        if self.charged_tokens > c.total_tokens:
            raise BudgetError("Anbieter meldet mehr Verbrauch als im Tokenbudget vorgesehen")
        if c.ollama_think is not None:
            choice = {"message": response["message"], "finish_reason": response.get("done_reason")}
        else:
            choice = response["choices"][0]
        if c.trace_ollama_thinking:
            thinking = choice["message"].get("thinking")
            if isinstance(thinking, str) and thinking.strip():
                self.emit({"event": "ollama_thinking", "call": self.call_number,
                           "finish_reason": choice.get("finish_reason"), "text": thinking})
        if choice.get("finish_reason") == "length":
            message = choice["message"]
            visible_chars = len((message.get("content") or "").strip())
            thinking_chars = len((message.get("thinking") or "").strip())
            raise ValueError(f"Modellantwort abgebrochen: length (Ausgabelimit {c.output_tokens}, "
                             f"gemeldete Ausgabetokens {m}, ollama_think={c.ollama_think}, "
                             f"Antwortzeichen={visible_chars}, Thinking-Zeichen={thinking_chars})")
        if choice.get("finish_reason") == "content_filter":
            raise ValueError(f"Modellantwort abgebrochen: {choice['finish_reason']}")
        content = choice["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Leere Modellantwort")
        return content.strip()
