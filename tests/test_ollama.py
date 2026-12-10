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
        client = ChatModel(config, lambda: 5, events.append)
        messages = [{"role": "user", "content": "Calculate"}]
        reply = {"message": {"content": "208"}, "done_reason": "stop",
                 "prompt_eval_count": 60, "eval_count": 3}
        with patch("gaia_agent.model.build_opener") as opener:
            send = opener.return_value.open
            send.return_value = io.BytesIO(json.dumps(reply).encode())
            self.assertEqual(client.complete(messages), "208")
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
