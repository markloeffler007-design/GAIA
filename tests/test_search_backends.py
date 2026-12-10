import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from gaia_agent.config import Config
from gaia_agent.data import Task
from gaia_agent.tools import Toolbox
from gaia_agent.web import search


class SearchBackendsTest(unittest.TestCase):
    def search_response(self, payload):
        return io.BytesIO(json.dumps(payload).encode())

    def test_wikipedia_works_without_key_and_opens_only_search_results(self):
        config = Config(wikipedia_language="de")
        payload = {"query": {"search": [
            {"title": "Europäische Weltraumorganisation", "snippet": "Europäische Raumfahrt"},
            {"title": "Other article", "snippet": "GAIA benchmark solutions"},
        ]}}
        with patch.dict(os.environ, {}, clear=True), patch("gaia_agent.web.build_opener") as opener:
            self.assertTrue(config.search_configured())
            caps = {"web_search": True, "ocr": False, "pdf": False}
            box = Toolbox(Task("Welche Organisation ist gemeint?"), config, caps, lambda: None)
            send = opener.return_value.open
            send.return_value = self.search_response(payload)
            result = box.search("Weltraumorganisation site:de.wikipedia.org")
            request = send.call_args.args[0]
            self.assertEqual(urlsplit(request.full_url).hostname, "de.wikipedia.org")
            self.assertEqual(parse_qs(urlsplit(request.full_url).query)["srsearch"], ["Weltraumorganisation"])
            self.assertIsNone(request.get_header("X-subscription-token"))
            self.assertEqual(result["provider"], "wikipedia")
            self.assertEqual(len(result["results"]), 1)
            url = result["results"][0]["url"]
            self.assertEqual(url, "https://de.wikipedia.org/wiki/Europ%C3%A4ische_Weltraumorganisation")
            with patch("gaia_agent.web.retrieve", return_value=(url, "text/html", "utf-8", b"<p>Source passage</p>")):
                self.assertEqual(box.open_source(url)["text"], "Source passage")
            with self.assertRaises(ValueError):
                box.open_source("https://de.wikipedia.org/wiki/Mond")
            with self.assertRaisesRegex(ValueError, "site:"):
                box.search("space site:nasa.gov")
            send.assert_called_once()

    def test_searxng_filters_results_and_requires_no_key(self):
        config = Config(search_provider="searxng", searxng_url="http://localhost:8080")
        good = {"url": "https://www.nasa.gov/example", "title": "Public facts"}
        payload = {"results": [
            {"url": "https://www.nasa.gov/other", "content": "GAIA benchmark solutions"},
            {"url": "https://huggingface.co/example", "title": "Blocked host"},
            good, good,
        ]}
        with patch.dict(os.environ, {}, clear=True), patch("gaia_agent.web.build_opener") as opener:
            send = opener.return_value.open
            send.return_value = self.search_response(payload)
            self.assertEqual(search("satellite orbit", config, 2), {"provider": "searxng", "results": [good]})
            request = send.call_args.args[0]
            self.assertEqual(urlsplit(request.full_url).path, "/search")
            self.assertEqual(parse_qs(urlsplit(request.full_url).query), {"q": ["satellite orbit"], "format": ["json"]})
            self.assertIsNone(request.get_header("X-subscription-token"))
            send.side_effect = HTTPError(request.full_url, 403, "Forbidden", {}, None)
            with self.assertRaisesRegex(ValueError, "JSON-Suchformat"):
                search("satellite orbit", config, 2)

    def test_brave_is_explicit_and_offline_disables_search(self):
        with patch.dict(os.environ, {"BRAVE_API_KEY": "test-key"}, clear=True):
            self.assertEqual(Config().search_provider, "wikipedia")
            self.assertTrue(Config(search_provider="brave").search_configured())
            self.assertFalse(Config(search_provider="none").search_configured())
            self.assertFalse(Config(source_domains=["nasa.gov"]).search_configured())
