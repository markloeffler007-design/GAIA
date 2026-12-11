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
            from gaia_agent.runtime import usage
            totals = usage(events)
            self.assertEqual(totals["input_tokens_known"], 60)
            self.assertEqual(totals["output_tokens_known"], 3)
            self.assertEqual(totals["calls_without_usage"], 0)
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
                client.plan_required = first
                send.return_value = io.BytesIO(b'{"message":{"content":"{}"},"done_reason":"stop"}')
                client.complete(messages)
                body = json.loads(send.call_args.args[0].data)
                variants = body["format"]["oneOf"]
                self.assertEqual([v["properties"]["action"]["enum"][0] for v in variants],
                                 ["tool", "final", "unsolved"])
                self.assertTrue(all(("plan" in v["required"]) == first for v in variants))
                self.assertEqual(body["options"]["temperature"], 0)
                self.assertEqual(body["options"]["repeat_penalty"], 1.1)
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
                if self.arithmetic_expression is None:
                    return json.dumps({"action": "unsolved", "reason": "fixture"})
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

    def test_native_web_actions_have_distinct_arguments(self):
        from gaia_agent.model import action_schema
        from gaia_agent.data import Task
        from gaia_agent.tools import Toolbox
        tools = ["python", "search", "open_source", "table"]
        schema = action_schema(True, available_tools=tools)
        actions = {choice["properties"]["tool"]["enum"][0]: choice["properties"]["args"]
                   for choice in schema["oneOf"] if "tool" in choice["properties"]}
        self.assertEqual(list(actions["search"]["properties"]), ["query"])
        self.assertEqual(actions["search"]["required"], ["query"])
        self.assertFalse(actions["search"]["additionalProperties"])
        self.assertIn("page", actions["open_source"]["properties"])
        self.assertEqual(actions["open_source"]["required"], ["url"])
        box = Toolbox(Task("Find a fact"), Config(), {"web_search": True}, lambda: 10)
        with patch("gaia_agent.web.search", return_value={"results": []}) as search:
            with self.assertRaisesRegex(ValueError, "Call search with only"):
                box.call("search", {"query": "planet orbit", "page": 1})
            self.assertEqual(box.call("search", {"query": "planet orbit"}), {"results": []})
            search.assert_called_once()

    def test_native_baseline_uses_single_answer_field_without_tools(self):
        from gaia_agent.data import Task
        from gaia_agent.solver import solve
        config = Config(endpoint="http://localhost:11434/v1", model="qwen3:4b",
                        key_env="", ollama_think=False)
        with patch("gaia_agent.model.build_opener") as opener:
            send = opener.return_value.open
            for raw, status, expected in [
                ('{"answer":"42"}', "answered", "42"),
                ('{"answer":"UNSOLVED"}', "missing_facts", ""),
                ('{"answer":"42","reason":"extra"}', "answer_format", ""),
            ]:
                send.return_value = io.BytesIO(json.dumps(
                    {"message": {"content": raw}, "done_reason": "stop"}).encode())
                result = solve(Task("How many?"), config, {}, "direct", lambda e: None)
                self.assertEqual((result["status"], result["model_answer"]), (status, expected))
                body = json.loads(send.call_args.args[0].data)
                self.assertEqual(body["format"]["required"], ["answer"])
                self.assertFalse(body["format"]["additionalProperties"])
                self.assertNotIn("tools", body)
                self.assertEqual(body["options"]["repeat_penalty"], 1.1)
                self.assertIn('one field "answer"', body["messages"][0]["content"])

    def test_native_citation_schema_excludes_search_hits(self):
        from gaia_agent.model import action_schema
        listing = {1: "search", 2: "open_source", 3: "python", 4: "search"}
        schema = action_schema(False, available_tools=["search", "open_source", "python"], evidence_tools=listing)
        final_action = next(v for v in schema["oneOf"] if v["properties"]["action"]["enum"] == ["final"])
        passages, calculation = final_action["properties"]["evidence"]["items"]["oneOf"]
        self.assertEqual(passages["properties"]["id"], {"enum": [2]})
        self.assertEqual(passages["required"], ["id", "quote"])
        self.assertEqual(calculation["properties"]["id"], {"enum": [3]})
        self.assertEqual(calculation["required"], ["id"])

    def test_native_http_error_reports_redacted_ollama_detail(self):
        from urllib.error import HTTPError
        config = Config(endpoint="http://localhost:11434/v1", model="qwen3:4b",
                        key_env="TEST_OLLAMA_KEY", ollama_think=False)
        model = ChatModel(config, lambda: 10, lambda _: None)
        with patch.dict("os.environ", {"TEST_OLLAMA_KEY": "secret-key"}), patch("gaia_agent.model.build_opener") as opener:
            opener.return_value.open.side_effect = HTTPError(
                "http://localhost:11434/api/chat", 500, "Internal Server Error", {},
                io.BytesIO(b'{"error":"runner stopped (secret-key)"}'))
            with self.assertRaisesRegex(ValueError, r"HTTP 500.*runner stopped \(\[redacted\]\)"):
                model.complete([])

    def test_trace_ollama_thinking_even_on_truncation(self):
        config = Config(endpoint="http://localhost:11434/v1", key_env="", ollama_think=True,
                        trace_ollama_thinking=True)
        events = []
        client = ChatModel(config, lambda: 10, events.append)
        with patch("gaia_agent.model.build_opener") as opener:
            opener.return_value.open.return_value = io.BytesIO(
                b'{"message":{"content":"","thinking":"Working on it"},"done_reason":"length"}')
            with self.assertRaisesRegex(ValueError, "length"):
                client.complete([])
        self.assertIn({"event": "ollama_thinking", "call": 1, "finish_reason": "length",
                       "text": "Working on it"}, events)
        with self.assertRaisesRegex(ValueError, "lokalen Ollama"):
            Config(endpoint="https://example.com/v1", ollama_think=True, trace_ollama_thinking=True)

    def test_trace_tracks_rejected_and_revised_answers(self):
        from gaia_agent.data import Task
        from gaia_agent.solver import solve
        checks = dict.fromkeys(("year", "entity", "unit", "rounding", "order", "separator", "language"), "")
        checks["count"] = 1
        responses = iter([
            {"plan": {"target": "total", "given": "two values", "need": "add"},
             "action": "final", "answer": "8", "basis": "given", "checks": checks},
            {"action": "tool", "tool": "python", "args": {"expression": "2 + 3"},
             "decision_summary": "Use the calculator", "revision_summary": "Compute the requested sum"},
            {"action": "final", "answer": "5", "basis": "calculation", "evidence": [{"id": 2}], "checks": checks},
        ])

        class Script:
            def complete(self, messages):
                return json.dumps(next(responses))

        events = []
        result = solve(Task("Calculate 2 + 3"), Config(), {"web_search": False}, "agent",
                       events.append, lambda *args: Script())
        decisions = [e for e in events if e["event"] == "decision"]
        self.assertEqual(result["model_answer"], "5")
        self.assertEqual(decisions[0]["candidate_answer"], "8")
        self.assertEqual(decisions[1]["after_rejection_of_step"], 1)
        self.assertEqual(decisions[1]["revision_summary"], "Compute the requested sum")
        self.assertEqual(decisions[2]["candidate_answer"], "5")
        self.assertEqual(events[-1]["step"], 3)

    def test_research_recovers_from_duplicate_search_or_premature_unsolved(self):
        from gaia_agent.data import Task
        from gaia_agent.model import action_schema
        from gaia_agent.solver import solve

        url = "https://en.wikipedia.org/wiki/Test"
        quote = "The marker is indigo."
        query = {"query": "marker colour"}
        plan = {"target": "colour", "given": "source article", "need": "look up marker"}
        checks = dict.fromkeys(("year", "entity", "unit", "rounding", "order", "separator", "language"), "")
        caps = {"web_search": True, "ocr": False, "pdf": False}

        for stalled in ({"action": "tool", "tool": "search", "args": query},
                        {"action": "unsolved", "reason": "No facts in result"}):
            responses = iter([
                {"action": "tool", "tool": "search", "args": query, "plan": plan},
                stalled,
                {"action": "tool", "tool": "open_source", "args": {"url": url}},
                {"action": "final", "answer": "indigo", "basis": "research",
                 "checks": {**checks, "count": 1}, "evidence": [{"id": 3, "quote": quote}]},
            ])

            testcase = self
            class Script:
                def complete(self, messages):
                    if len(messages) == 6:
                        schema = action_schema(False, source_urls=self.source_urls,
                                               require_open_source=self.require_open_source)
                        testcase.assertEqual(schema["properties"]["tool"]["enum"], ["open_source"])
                        testcase.assertEqual(schema["properties"]["args"]["properties"]["url"]["enum"], [url])
                    return json.dumps(next(responses))

            events = []
            with (
                patch("gaia_agent.web.search", return_value={"results": [{"url": url, "title": "Test"}]}) as search,
                patch("gaia_agent.web.retrieve", return_value=(url, "text/plain", "utf-8", quote.encode())) as retrieve,
            ):
                result = solve(Task("What colour is the marker?"), Config(), caps,
                               "agent", events.append, lambda *args: Script())
                self.assertEqual(result["model_answer"], "indigo", result)
                search.assert_called_once()
                retrieve.assert_called_once()
                self.assertEqual([e["step"] for e in events if e["event"] == "verified"], [4])

    def test_named_wikipedia_article_and_duplicate_passage_recovery(self):
        from gaia_agent.data import Task
        from gaia_agent.solver import solve
        from gaia_agent.web import passage

        distractor = "https://en.wikipedia.org/wiki/Earth_observation"
        requested = "https://en.wikipedia.org/wiki/Earth"
        quote = "The marker is indigo."
        plan = {"target": "colour", "given": "named source", "need": "look up marker"}
        caps = {"web_search": True, "ocr": False, "pdf": False}
        checks = dict.fromkeys(("year", "entity", "unit", "rounding", "order", "separator", "language"), "")
        responses = iter([
            {"action": "tool", "tool": "search", "args": {"query": "marker colour"}, "plan": plan},
            {"action": "tool", "tool": "open_source", "args": {"url": requested}},
            {"action": "tool", "tool": "open_source",
             "args": {"url": requested, "needle": "", "offset": 0, "page": 1}},
            {"action": "final", "answer": "indigo", "basis": "research",
             "checks": {**checks, "count": 1}, "evidence": [{"id": 2, "quote": quote}]},
        ])

        testcase = self
        class Script:
            def complete(self, messages):
                if len(messages) == 4:
                    testcase.assertTrue(self.require_open_source)
                    testcase.assertEqual(self.source_urls, [requested])
                if len(messages) == 8:
                    testcase.assertEqual(self.source_urls, [distractor])
                    testcase.assertIn("evidence ID 2", messages[-1]["content"])
                    testcase.assertNotIn(quote, messages[-1]["content"])
                return json.dumps(next(responses))

        task = Task("What colour is the marker? Use the Wikipedia page for the Earth when checking.")
        hits = {"results": [{"url": distractor, "title": "Earth observation"},
                            {"url": requested, "title": "Earth"}]}
        events = []
        with (
            patch("gaia_agent.web.search", return_value=hits),
            patch("gaia_agent.web.retrieve", return_value=(requested, "text/plain", "utf-8", quote.encode())),
            patch("gaia_agent.web.passage", wraps=passage) as read,
        ):
            result = solve(task, Config(), caps, "agent", events.append, lambda *args: Script())
        self.assertEqual(result["model_answer"], "indigo", result)
        read.assert_called_once()
        duplicate = next(e for e in events if e["event"] == "repeated_passage")
        self.assertEqual(duplicate["original_id"], 2)

    def test_basis_and_named_article_citation_after_search(self):
        from gaia_agent.data import Task
        from gaia_agent.model import action_schema
        from gaia_agent.verification import EvidenceError, verify

        source = "The experimental duration is 3 seconds."
        other = "The nominal duration is 4 seconds."
        obs = {1: ("search", {}), 2: ("open_source", {"text": source}),
               3: ("open_source", {"text": other}), 4: ("python", {"value": 6})}
        schema = action_schema(False, evidence_tools={key: name for key, (name, _) in obs.items()})
        option = next(x for x in schema["oneOf"] if x["properties"]["action"]["enum"] == ["final"])
        self.assertNotIn("given", option["properties"]["basis"]["enum"])
        checks = dict.fromkeys(("year", "entity", "unit", "rounding", "order", "separator", "language"), "")
        checks["count"] = 1
        task = Task("Calculate double the experimental duration.")
        candidate = {"answer": "6", "basis": "given", "checks": checks,
                     "evidence": [{"id": 3, "quote": other}, {"id": 4}]}
        with self.assertRaisesRegex(EvidenceError, "Use research, or calculation"):
            verify(candidate, task, obs, required_passages={2})
        candidate["basis"] = "calculation"
        with self.assertRaisesRegex(EvidenceError, "article named in the question"):
            verify(candidate, task, obs, required_passages={2})
        candidate["evidence"][0] = {"id": 2, "quote": source}
        self.assertEqual(verify(candidate, task, obs, required_passages={2}), "6")

    def test_native_final_is_gated_on_a_successful_calculation(self):
        from gaia_agent.data import Task
        from gaia_agent.solver import solve

        cfg = Config(endpoint="http://localhost:11434/v1", model="qwen3:4b", key_env="", ollama_think=False)
        plan = {"target": "total", "given": "two numerical values", "need": "multiply"}
        checks = dict.fromkeys(("year", "entity", "unit", "rounding", "order", "separator", "language"), "")
        checks["count"] = 1
        scripted = [
            {"plan": plan, "action": "tool", "tool": "python", "args": {"expression": "2 * unknown"}},
            {"action": "tool", "tool": "python", "args": {"expression": "2 * 17"}},
            {"action": "final", "answer": "34", "basis": "calculation",
             "checks": checks, "evidence": [{"id": 2}]},
        ]

        def reply(action):
            return io.BytesIO(json.dumps(
                {"message": {"content": json.dumps(action)}, "done_reason": "stop"}).encode())

        with patch("gaia_agent.model.build_opener") as opener:
            send = opener.return_value.open
            send.side_effect = [reply(action) for action in scripted]
            result = solve(Task("Calculate 2 times 17."), cfg, {"web_search": False}, "agent", lambda e: None)
        self.assertEqual(result["model_answer"], "34")
        menus = [json.loads(call.args[0].data)["format"]["oneOf"] for call in send.call_args_list]
        actions = [{branch["properties"]["action"]["enum"][0] for branch in menu} for menu in menus]
        self.assertEqual(actions, [{"tool", "unsolved"}, {"tool", "unsolved"}, {"tool", "final", "unsolved"}])

    def test_last_calculation_has_one_tool_free_finalization_turn(self):
        from gaia_agent.data import Task
        from gaia_agent.solver import solve

        cfg = Config(endpoint="http://localhost:11434/v1", model="qwen3:4b", key_env="",
                     ollama_think=False, max_steps=1)
        plan = {"target": "total", "given": "two numerical values", "need": "multiply"}
        checks = dict.fromkeys(("year", "entity", "unit", "rounding", "order", "separator", "language"), "")
        checks["count"] = 1

        def reply(action):
            return io.BytesIO(json.dumps(
                {"message": {"content": json.dumps(action)}, "done_reason": "stop"}).encode())

        for candidate, status, expected in [("34", "answered", "34"), ("35", "calculation_error", "")]:
            events = []
            with patch("gaia_agent.model.build_opener") as opener:
                send = opener.return_value.open
                send.side_effect = [
                    reply({"plan": plan, "action": "tool", "tool": "python", "args": {"expression": "2 * 17"}}),
                    reply({"action": "final", "answer": candidate, "basis": "calculation",
                           "checks": checks, "evidence": [{"id": 1}]}),
                ]
                result = solve(Task("Calculate 2 times 17."), cfg, {"web_search": False}, "agent", events.append)
            self.assertEqual((result["status"], result["model_answer"]), (status, expected), result)
            self.assertEqual(send.call_count, 2)
            menu = json.loads(send.call_args.args[0].data)["format"]["oneOf"]
            self.assertEqual({branch["properties"]["action"]["enum"][0] for branch in menu}, {"final", "unsolved"})
            self.assertIn({"event": "finalization", "step": 2, "calculation_id": 1}, events)
