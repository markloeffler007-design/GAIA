import http.client
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .verification import CALC_TOOLS


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class BudgetError(Exception):
    pass


def action_schema(plan_required, arithmetic_expression=None, available_tools=None, evidence_tools=None,
                  source_urls=None, require_open_source=False, allow_final=True, final_basis=None, allow_given=True,
                  attachment_type=None, table_columns=None):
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
        required = list(fields) if plan_required else ["action", "tool", "args"]
        return record({**fields, **summaries}, required)
    integer = {"type": "integer"}
    source = record({"url": text if source_urls is None else {"enum": source_urls},
                     "needle": text, "offset": integer, "page": integer}, ["url"])
    if require_open_source:
        fields = {"action": {"enum": ["tool"]}, "tool": {"enum": ["open_source"]}, "args": source,
                  "plan": plan}
        required = list(fields) if plan_required else ["action", "tool", "args"]
        return record({**fields, **summaries}, required)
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
        sheet = {"enum": ["", "CSV"]} if attachment_type in {".csv", ".tsv"} else text
        column_name = {"enum": list(dict.fromkeys(table_columns))} if table_columns else text
        columns = {"anyOf": [{"type": "array", "items": column_name}, {"type": "null"}]}
        where = generic_args
        if table_columns:
            filter_value = {"anyOf": [text, {"type": "number"}]}
            where = record(dict.fromkeys(table_columns, filter_value), [])
        row_limit = {"type": "integer", "minimum": 1, "maximum": 100}
        typed_tools = {
            "python": record({"expression": text}, ["expression"]),
            "search": record({"query": text}, ["query"]),
            "open_source": source,
            "table": record({"sheet": sheet, "start": {"type": "integer", "minimum": 0},
                             "limit": row_limit, "columns": columns, "where": where}, []),
            "rank_sums": record({"sheet": sheet, "group": column_name, "value": column_name, "where": where,
                                 "count": row_limit}, ["group", "value", "where", "count"]),
            "aggregate": record({"sheet": sheet, "operation": {"enum": ["count", "sum"]},
                                 "where": where, "column": {"anyOf": [column_name, {"type": "null"}]}},
                                ["operation", "where"]),
        }
        for name, args in typed_tools.items():
            if name in available_tools and (name != "open_source" or source_urls != []):
                tool_actions.append(("tool", {"tool": {"enum": [name]}, "args": args}))
        others = [name for name in available_tools if name not in typed_tools]
        if others:
            tool_actions.append(("tool", {"tool": {"enum": others}, "args": generic_args}))
    bases = ["attachment", "research", "calculation"]
    if evidence_tools is not None:
        observed_tools = set(evidence_tools.values())
        bases = []
        if observed_tools - {"search", "open_source", "python"}:
            bases.append("attachment")
        if "open_source" in observed_tools:
            bases.append("research")
        if observed_tools & CALC_TOOLS:
            bases.append("calculation")
    if allow_given and (evidence_tools is None or "search" not in evidence_tools.values()):
        bases.insert(0, "given")
    if final_basis is not None:
        bases = [final_basis]
    if allow_final and bases:
        checks_schema = record(checks, list(checks))
        if evidence_tools is not None and "given" in bases and len(bases) > 1:
            bases.remove("given")
            tool_actions.append(("final", {"answer": text, "basis": {"enum": ["given"]},
                                           "evidence": {**evidence, "maxItems": 0}, "checks": checks_schema}))
        if "given" not in bases:
            evidence = {**evidence, "minItems": 1}
        tool_actions.append(("final", {"answer": text, "basis": {"enum": bases},
                                       "evidence": evidence, "checks": checks_schema}))
    tool_actions.append(("unsolved", {"reason": text}))
    for action, fields in tool_actions:
        properties = {"action": {"enum": [action]}}
        properties["plan"] = plan
        properties.update(fields)
        required = [key for key in properties if plan_required or key != "plan"]
        variants.append(record({**properties, **summaries}, required))
    return {"oneOf": variants}


class ChatModel:
    """OpenAI-compatible and native Ollama chat, with a shared token budget."""
    def __init__(self, config, remaining, emit):
        self.available_tools = None
        self.evidence_tools = None
        self.source_urls = None
        self.require_open_source = False
        self.allow_final = True
        self.arithmetic_expression = None
        self.final_basis = None
        self.allow_given = True
        self.attachment_type = None
        self.table_columns = None
        self.structured_actions = False
        self.structured_answer = False
        self.plan_required = True
        self.c = config
        self.remaining = remaining
        self.emit = emit
        self.call_number = 0
        self.charged_tokens = 0

    def complete(self, messages):
        c = self.c
        key = os.getenv(c.key_env) if c.key_env else None
        if c.key_env and not key:
            raise ValueError(f"Modellschlüssel fehlt: Umgebungsvariable {c.key_env} setzen")
        if key and any(not 33 <= ord(char) <= 126 for char in key):
            raise ValueError(f"Modellschlüssel in {c.key_env} enthält ungültige Zeichen")

        def redacted(value):
            return value.replace(key, "[redacted]") if key and isinstance(value, str) else value

        native = c.api == "ollama"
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
        if key:
            headers["Authorization"] = "Bearer " + key
        body = {"model": c.model, "messages": messages, "stream": False}
        if native:
            body["options"] = {"num_predict": c.output_tokens}
            if c.ollama_think is not None:
                body["think"] = c.ollama_think
            if self.structured_actions:
                body["format"] = action_schema(self.plan_required,
                                               self.arithmetic_expression, self.available_tools, self.evidence_tools,
                                               self.source_urls, self.require_open_source, self.allow_final,
                                               self.final_basis, self.allow_given, self.attachment_type,
                                               self.table_columns)
            elif self.structured_answer:
                body["format"] = {
                    "type": "object", "required": ["answer"], "additionalProperties": False,
                    "properties": {"answer": {"type": "string", "description": "Only the requested answer"}},
                }
            if self.structured_actions or self.structured_answer:
                body["options"]["temperature"] = 0
                body["options"]["repeat_penalty"] = c.ollama_repeat_penalty
        else:
            body[c.token_parameter] = c.output_tokens
        req = Request(c.chat_url, data=json.dumps(body).encode(), headers=headers)
        try:
            with build_opener(NoRedirect()).open(req, timeout=self.remaining()) as resp:
                payload = resp.read(2_000_001)
        except HTTPError as exc:
            with exc:
                try:
                    error_payload = json.loads(exc.read(4096))
                except (ValueError, OSError, http.client.HTTPException):
                    error_payload = {}
            raise ValueError(redacted(self._http_error(exc.code, error_payload))[:600]) from exc
        except TimeoutError as exc:
            raise TimeoutError("Zeitlimit beim Modellendpunkt erreicht") from exc
        except URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise TimeoutError("Zeitlimit beim Modellendpunkt erreicht") from exc
            raise ValueError("Modellendpunkt nicht erreichbar. endpoint und Serverstatus prüfen") from exc
        except http.client.IncompleteRead as exc:
            raise ValueError("Abgeschnittene HTTP-Antwort vom Modellendpunkt") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise ValueError("Verbindung zum Modellendpunkt abgebrochen") from exc
        if not payload.strip():
            raise ValueError("Leere HTTP-Antwort vom Modellendpunkt")
        if len(payload) > 2_000_000:
            raise ValueError("HTTP-Antwort vom Modellendpunkt überschreitet das Größenlimit")
        try:
            response = json.loads(payload)
        except ValueError as exc:
            raise ValueError("Ungültiges oder abgeschnittenes HTTP-JSON vom Modellendpunkt") from exc
        if not isinstance(response, dict):
            raise ValueError("Modellendpunkt muss ein JSON-Objekt liefern")
        if response.get("error"):
            raise ValueError(redacted(self._http_error(None, response))[:600])
        if native:
            n, m = response.get("prompt_eval_count"), response.get("eval_count")
        else:
            usage = response.get("usage")
            n, m = (usage.get("prompt_tokens"), usage.get("completion_tokens")) if isinstance(usage, dict) else (None, None)
        if type(n) is int and type(m) is int and min(n, m) >= 0:
            self.charged_tokens += n + m - token_reserve
        else:
            n, m = None, None
        reported_model = response.get("model")
        self.emit({"event": "usage", "call": self.call_number,
                   "model": redacted(reported_model) if isinstance(reported_model, str) else None, "input_tokens": n,
                   "output_tokens": m})
        if self.charged_tokens > c.total_tokens:
            raise BudgetError("Anbieter meldet mehr Verbrauch als im Tokenbudget vorgesehen")
        if native:
            message, finish = response.get("message"), response.get("done_reason")
        else:
            choices = response.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise ValueError("Leere oder ungültige Chat-Completions-Antwort (choices); model_api prüfen")
            message, finish = choices[0].get("message"), choices[0].get("finish_reason")
        if not isinstance(message, dict):
            raise ValueError("Leere oder ungültige Modellnachricht (message); model_api prüfen")
        content = message.get("content")
        thinking = message.get("thinking")
        if c.trace_ollama_thinking:
            if isinstance(thinking, str) and thinking.strip():
                self.emit({"event": "ollama_thinking", "call": self.call_number,
                           "finish_reason": redacted(finish), "text": redacted(thinking)})
        if finish == "length":
            visible_chars = len(content.strip()) if isinstance(content, str) else 0
            thinking_chars = len(thinking.strip()) if isinstance(thinking, str) else 0
            raise ValueError(f"Modellantwort abgeschnitten: length (Ausgabelimit {c.output_tokens}, "
                             f"gemeldete Ausgabetokens {m}, "
                             f"Antwortzeichen={visible_chars}, Thinking-Zeichen={thinking_chars})")
        if finish == "content_filter":
            raise ValueError("Modellantwort durch Inhaltsfilter abgebrochen")
        if content is None or (isinstance(content, str) and not content.strip()):
            raise ValueError("Leere Modellantwort")
        if not isinstance(content, str):
            raise ValueError("Modellantwort muss Text in message.content liefern")
        if key and key in content:
            raise ValueError("Modellantwort enthält den konfigurierten Schlüssel")
        return content.strip()

    def _http_error(self, status, payload):
        error = payload.get("error") if isinstance(payload, dict) else None
        code = error.get("code") if isinstance(error, dict) else None
        detail = error.get("message") if isinstance(error, dict) else error
        detail = " ".join(detail.split()) if isinstance(detail, str) else ""
        prefix = f"Modellendpunkt HTTP {status}" if status is not None else "Modellendpunkt meldet einen Fehler"
        if status in (401, 403):
            return f"{prefix}: Zugang abgelehnt. Berechtigungen und key_env prüfen"
        if code == "model_not_found" or (status == 404 and "model" in detail.lower()):
            return f"{prefix}: Modell {self.c.model!r} unbekannt oder nicht verfügbar. model prüfen"
        if status == 404:
            return f"{prefix}: Chatroute oder Modell nicht verfügbar. endpoint, model_api und model prüfen"
        return prefix + (f": {detail}" if detail else "")
