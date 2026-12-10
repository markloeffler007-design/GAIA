import json
import os
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.error import HTTPError


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class BudgetError(Exception):
    pass


class ChatModel:
    """OpenAI-compatible chat completions. No tools or automatic retries at provider."""
    def __init__(self, config, remaining, emit):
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
        req = Request(c.endpoint.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
        try:
            with build_opener(NoRedirect()).open(req, timeout=min(60, self.remaining())) as resp:
                response = json.loads(resp.read(2_000_000))
        except HTTPError as exc:
            raise ValueError(f"Modellendpunkt HTTP {exc.code}: {exc.reason}") from exc
        u = response.get("usage") or {}
        n, m = u.get("prompt_tokens"), u.get("completion_tokens")
        cost = None
        if type(n) is int and type(m) is int and min(n, m) >= 0:
            cost = (n*c.input_usd_per_million + m*c.output_usd_per_million)/1e6
            self.charged_tokens += n + m - token_reserve
            self.charged_usd += cost - price
        self.emit({"event": "usage", "model": response.get("model"), "input_tokens": n,
                   "output_tokens": m, "estimated_usd": cost})
        if self.charged_tokens > c.total_tokens or self.charged_usd > c.max_usd:
            raise BudgetError("Anbieter meldet mehr Verbrauch als im Budget vorgesehen")
        choice = response["choices"][0]
        if choice.get("finish_reason") in {"length", "content_filter"}:
            raise ValueError(f"Modellantwort abgebrochen: {choice['finish_reason']}")
        content = choice["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Leere Modellantwort")
        return content.strip()
