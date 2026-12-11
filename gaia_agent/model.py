import json
import os
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.error import HTTPError


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class BudgetError(Exception):
    pass


def action_schema(first_turn, arithmetic_expression=None, available_tools=None):
    """Constrain local agent replies to the fields the solver understands."""
    text = {"type": "string"}
    def record(fields, required):
        return {"type": "object", "properties": fields, "required": required,
                "additionalProperties": False}

    plan = record(dict.fromkeys(("target", "given", "need"), text), ["target", "given", "need"])
    if arithmetic_expression is not None:
        args = record({"expression": {"enum": [arithmetic_expression]}}, ["expression"])
        fields = {"action": {"enum": ["tool"]}, "tool": {"enum": ["python"]}, "args": args,
                  "plan": plan}
        return record(fields, list(fields))
    integer = {"type": "integer"}
    checks = dict.fromkeys(("year", "entity", "unit", "rounding", "order", "separator", "language"), text)
    checks["count"] = integer
    citation = record({"id": integer, "quote": text}, ["id"])
    variants = []
    generic_args = {"type": "object", "additionalProperties": True}
    tool_actions = []
    if available_tools is None:
        tool_actions.append(("tool", {"tool": text, "args": generic_args}))
    else:
        typed_tools = {
            "python": record({"expression": text}, ["expression"]),
            "search": record({"query": text}, ["query"]),
            "open_source": record({"url": text, "needle": text, "offset": integer, "page": integer}, ["url"]),
        }
        for name, args in typed_tools.items():
            if name in available_tools:
                tool_actions.append(("tool", {"tool": {"enum": [name]}, "args": args}))
        others = [name for name in available_tools if name not in typed_tools]
        if others:
            tool_actions.append(("tool", {"tool": {"enum": others}, "args": generic_args}))
    for action, fields in tool_actions + [
        ("final", {"answer": text, "basis": {"enum": ["given", "attachment", "research", "calculation"]},
                   "evidence": {"type": "array", "items": citation}, "checks": record(checks, list(checks))}),
        ("unsolved", {"reason": text}),
    ]:
        properties = {"action": {"enum": [action]}}
        properties["plan"] = plan
        properties.update(fields)
        required = [key for key in properties if first_turn or key != "plan"]
        variants.append(record(properties, required))
    return {"oneOf": variants}


class ChatModel:
    """OpenAI-compatible chat completions. No tools or automatic retries at provider."""
    def __init__(self, config, remaining, emit):
        self.available_tools = None
        self.arithmetic_expression = None
        self.structured_actions = False
        self.structured_answer = False
        self.c = config
        self.remaining = remaining
        self.emit = emit
        self.charged_tokens = 0
        self.charged_usd = 0.0

    def complete(self, messages):
        if not self.c.model_ready():
            raise ValueError(f"Modellschlüssel fehlt: {self.c.key_env}")
        c = self.c
        # Reserve a conservative byte-based token upper estimate including chat framing.
        input_bound = len(json.dumps(messages, ensure_ascii=False).encode()) + 256 + 32*len(messages)
        token_reserve = input_bound + c.output_tokens
        price = (input_bound*c.input_usd_per_million + c.output_tokens*c.output_usd_per_million) / 1e6
        if self.charged_tokens + token_reserve > c.total_tokens or self.charged_usd + price > c.max_usd:
            raise BudgetError("Nächster Modellaufruf überschreitet das konfigurierte Budget")
        self.charged_tokens += token_reserve
        self.charged_usd += price
        self.emit({"event": "request", "reserved_usd": price, "reserved_tokens": token_reserve})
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
                                               self.arithmetic_expression, self.available_tools)
            elif self.structured_answer:
                body["format"] = {
                    "type": "object", "required": ["answer"], "additionalProperties": False,
                    "properties": {"answer": {"type": "string", "description": "Only the requested answer"}},
                }
            if self.structured_actions or self.structured_answer:
                body["options"]["temperature"] = 0
        req = Request(url, data=json.dumps(body).encode(), headers=headers)
        try:
            with build_opener(NoRedirect()).open(req, timeout=self.remaining()) as resp:
                response = json.loads(resp.read(2_000_000))
        except HTTPError as exc:
            raise ValueError(f"Modellendpunkt HTTP {exc.code}: {exc.reason}") from exc
        u = response.get("usage") or {}
        n, m = u.get("prompt_tokens"), u.get("completion_tokens")
        if c.ollama_think is not None:
            n, m = response.get("prompt_eval_count"), response.get("eval_count")
        cost = None
        if type(n) is int and type(m) is int and min(n, m) >= 0:
            cost = (n*c.input_usd_per_million + m*c.output_usd_per_million)/1e6
            self.charged_tokens += n + m - token_reserve
            self.charged_usd += cost - price
        self.emit({"event": "usage", "model": response.get("model"), "input_tokens": n,
                   "output_tokens": m, "estimated_usd": cost})
        if self.charged_tokens > c.total_tokens or self.charged_usd > c.max_usd:
            raise BudgetError("Anbieter meldet mehr Verbrauch als im Budget vorgesehen")
        if c.ollama_think is not None:
            choice = {"message": response["message"], "finish_reason": response.get("done_reason")}
        else:
            choice = response["choices"][0]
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
