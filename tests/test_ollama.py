import io
import json
import unittest
from unittest.mock import patch

from gaia_agent.config import Config
from gaia_agent.model import ChatModel


class NativeOllamaTest(unittest.TestCase):
    def test_request_and_response(self):
        config = Config(endpoint="http://localhost:11434/v1", model="qwen3:4b",
                        key_env="", ollama_think=False)
        events = []
        client = ChatModel(config, lambda: 95, events.append)
        messages = [{"role": "user", "content": "Calculate"}]
        reply = {"message": {"content": "208"}, "done_reason": "stop",
                 "prompt_eval_count": 60, "eval_count": 3}
        with patch("gaia_agent.model.build_opener") as opener:
            send = opener.return_value.open
            send.return_value = io.BytesIO(json.dumps(reply).encode())
            self.assertEqual(client.complete(messages), "208")
            self.assertEqual(send.call_args.kwargs['timeout'], 95)
            req = send.call_args.args[0]
            self.assertEqual(req.full_url, "http://localhost:11434/api/chat")
            self.assertEqual(json.loads(req.data), {"model": config.model, "think": False,
                             "stream": False, "messages": messages,
                             "options": {"num_predict": config.output_tokens}})
            self.assertEqual(events[-1]["output_tokens"], 3)
            reply["done_reason"] = "length"
            send.return_value = io.BytesIO(json.dumps(reply).encode())
            with self.assertRaisesRegex(ValueError, "length.*650.*3"):
                client.complete(messages)

    def test_native_agent_requests_typed_actions(self):
        client = ChatModel(Config(key_env="", ollama_think=False), lambda: 10, lambda e: None)
        client.structured_actions = True
        messages = [{"role": "user", "content": "Calculate"}]
        with patch("gaia_agent.model.build_opener") as opener:
            send = opener.return_value.open
            for first in (True, False):
                send.return_value = io.BytesIO(b'{"message":{"content":"{}"},"done_reason":"stop"}')
                client.complete(messages)
                body = json.loads(send.call_args.args[0].data)
                variants = body["format"]["oneOf"]
                self.assertEqual([v["properties"]["action"]["enum"][0] for v in variants],
                                 ["tool", "final", "unsolved"])
                self.assertTrue(all(("plan" in v["required"]) == first for v in variants))
                self.assertEqual(body["options"]["temperature"], 0)
                self.assertFalse(body["think"])
                messages.append({"role":"assistant","content":"{}"})

    def test_numeric_question_rejects_given_then_uses_measured_value(self):
        from gaia_agent.data import Task
        from gaia_agent.solver import solve
        from gaia_agent.model import action_schema
        expr = "(35 + 17) * 4"
        plan = {"target": "Zahl", "given": "Ausdruck", "need": "Berechnen"}
        class Script:
            def complete(self, messages):
                if len(messages) == 2:
                    return json.dumps({"plan": plan, "action": "final", "basis": "given", "answer": "208"})
                schema = action_schema(False, self.arithmetic_expression)
                props = schema["properties"]
                return json.dumps({"action": "tool", "plan": plan, "tool": props["tool"]["enum"][0],
                                   "args": {"expression": props["args"]["properties"]["expression"]["enum"][0]}})
        for expression, expected in [(expr, "208"), ("(35 - 17) * 3", "54")]:
            events = []
            task = Task(f"Berechne {expression}. Antworte nur mit der Zahl.")
            result = solve(task, Config(), {"web_search": False}, "agent", events.append, lambda *args: Script())
            self.assertEqual(result["model_answer"], expected)
            self.assertTrue(any(e["event"] == "calculation_error" for e in events))
            self.assertEqual(next(e for e in events if e["event"] == "tool")["result"]["value"], int(expected))
            self.assertEqual(events[-1]["basis"], "calculation")

    def test_calculator_arguments_and_actionable_error(self):
        from gaia_agent.calc import calculate
        from gaia_agent.model import action_schema
        schema = action_schema(True, available_tools=["python"])
        tool = schema["oneOf"][0]["properties"]
        self.assertEqual(tool["tool"]["enum"], ["python"])
        self.assertEqual(tool["args"]["required"], ["expression"])
        self.assertFalse(tool["args"]["additionalProperties"])
        with self.assertRaisesRegex(ValueError, "one numeric expression"):
            calculate("distance = 12\nprint(distance / 3)")
        self.assertEqual(calculate("12 / 3")["value"], 4)
