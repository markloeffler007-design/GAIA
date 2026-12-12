import io
import unittest
from unittest.mock import patch

from gaia_agent import media, web
from gaia_agent.calc import calculate, normalize_simple_expression, same_simple_expression
from gaia_agent.config import Config
from gaia_agent.data import Task
from gaia_agent.model import BudgetError, ChatModel
from gaia_agent.scoring import correct
from gaia_agent.solver import solve
from gaia_agent.tools import Toolbox
from tests.test_runner import final, output


class Scorer(unittest.TestCase):
    def test_gaia_vectors(self):
        cases = [
            ("$1,200.0","1200",True),("50%","50",True),("0.5","50",False),
            ("1.00001","1",False),("3 days","3",False),("NY-C!","n y c",True),
            ("Ä","ä",True),("ABC—DEF","abcdef",False),("1%;A-B","1, a-b",True),
            ("1;A B","1, a-b",False),("Bob;Alice","Alice, Bob",False),
            (" A \tB ; 3.00","ab,3",True),("a,b,c","a,b",False),
            ("$3","3.0",True),("The cat","cat",False),("1,000","1,000",True),
            ("1000","1,000",False),(None,"None",True)]
        for a,b,ok in cases:
            with self.subTest(a=a,b=b):
                self.assertEqual(correct(a,b),ok)


class Tools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = Config()
        cls.caps = media.inspect_capabilities(cls.cfg)

    def box(self, task):
        return Toolbox(task,self.cfg,self.caps,lambda:8)

    def test_numeric(self):
        self.assertEqual(calculate("round(sum([20, 7, 9]) / 5, 1)")["value"],7.2)
        for expr in ["open('metadata.jsonl')","(2).__class__","[1]*10000000","2**10000", "1/0"]:
            with self.assertRaises((ValueError,ZeroDivisionError)):
                calculate(expr)

    def test_simple_operator_words_keep_the_operands_and_precedence(self):
        expression = normalize_simple_expression("(19 mal 23) minus 2")
        self.assertTrue(same_simple_expression(expression, "(19 * 23) - 2"))
        self.assertFalse(same_simple_expression(expression, "19 * (23 - 2)"))
        self.assertFalse(same_simple_expression(expression, "19 * 24 - 2"))
        self.assertEqual(normalize_simple_expression("7 geteilt durch 2"), "7 / 2")
        self.assertIsNone(normalize_simple_expression("19 mal den Vorjahreswert"))

    def test_tools_have_no_file_path_or_shell(self):
        b = self.box(Task("read",".txt",b"own material"))
        self.assertEqual(b.call("text",{})["text"],"own material")
        with self.assertRaises(TypeError):
            b.call("text",{"path":"metadata.jsonl"})
        for tool in ["read_file","shell","list_files"]:
            with self.assertRaises(ValueError):
                b.call(tool,{})
        with self.assertRaises(ValueError):
            b.call("python",{"expression":"__import__('os')"})

    def test_budget_reservation(self):
        c = Config(key_env="", total_tokens=1)
        events = []
        with self.assertRaises(BudgetError):
            ChatModel(c,lambda:5,events.append).complete([{"role":"user","content":"Test"}])
        self.assertEqual(events,[])

    def test_base_tools_and_optional_setup_diagnostics(self):
        cfg = Config(search_provider="brave", search_key_env="GAIA_MISSING_BRAVE_TOKEN")
        with patch("gaia_agent.media.ready_modules", return_value=False), patch("gaia_agent.media.shutil.which",
                return_value=None), patch.dict("os.environ", {"GAIA_MISSING_BRAVE_TOKEN":""}):
            caps = media.inspect_capabilities(cfg)
        want = {"table_xlsx":"openpyxl", "pdf":"PyMuPDF", "image":"Pillow", "ocr":"tesseract",
                "vision":"vision_dir", "audio":"whisper_dir", "web_search":"GAIA_MISSING_BRAVE_TOKEN"}
        for name, requirement in want.items():
            self.assertFalse(caps[name])
            self.assertIn(requirement, caps["unavailable"][name])
        box = Toolbox(Task("Rank", ".csv", b"City,Amount\nA,2\nB,1\n"), cfg, caps, lambda: 5)
        self.assertEqual(set(box.catalog()), {"python", "table", "rank_sums", "aggregate", "text"})
        self.assertEqual(box.call("text", {})["text"], "City,Amount\nA,2\nB,1")
        self.assertEqual(box.call("rank_sums", {"group":"City","value":"Amount","where":{},"count":1})["ranking"],
                         [["A","2"]])
        self.assertEqual(box.call("python", {"expression":"35 + 17"})["value"], 52)

    def test_argument_types_checked_before_tool_execution(self):
        b = self.box(Task("Read", ".csv", b"City,Amount\nA,2\n"))
        with patch("gaia_agent.tools.csv_rows") as rows:
            for name, args in [
                ("table", {"start":True}),
                ("table", {"columns":"City"}),
                ("table", {"columns":[1]}),
                ("rank_sums", {"group":"City","value":"Amount","count":1,"where":[]}),
                ("rank_sums", {"group":"City","value":"Amount","count":1,"where":{"City":{}}}),
            ]:
                with self.subTest(tool=name, args=args), self.assertRaises(ValueError):
                    b.call(name, args)
            rows.assert_not_called()
        with patch("gaia_agent.web.retrieve") as retrieve:
            with self.assertRaisesRegex(ValueError, "open_source.page"):
                b.call("open_source", {"url":"https://en.wikipedia.org/wiki/Moon","page":True})
            retrieve.assert_not_called()

    def test_web_source_policy(self):
        for url in ["file:///etc/hosts","https://wikipedia.org.example.com/a",
                    "https://wikipedia.org@github.com/x","https://en.wikipedia.org/GAIA_benchmark",
                    "https://huggingface.co/foo","http://wikipedia.org/a"]:
            with self.assertRaises(ValueError):
                web.allowed(url,("wikipedia.org","huggingface.co"))
        self.assertEqual(web.allowed("https://en.wikipedia.org/wiki/Moon",("wikipedia.org",)),"en.wikipedia.org")
        with self.assertRaises(ValueError):
            web.passage("u",b"<p>GAIA benchmark solutions</p>","text/html","utf-8",1,0,"")
        out = web.passage("u",b"<script>bad()</script><p>A full moon</p>","text/html","utf-8",1,0,"moon")
        self.assertNotIn("bad",out["text"])
        self.assertIn("full moon",out["text"])

    def test_web_passage_uses_article_body_and_can_continue(self):
        html = (b"<nav>" + b"perigee menu " * 400 + b"</nav><main>"
                b"<h1>Article title</h1><p>First perigee mention.</p><nav>Inline controls</nav>"
                + b"<p>" + b"other text " * 550 + b"</p>"
                + b"<table><tr><td>Minimum perigee</td><td>123 units</td></tr></table></main>")
        first = web.passage("u", html, "text/html", "utf-8", 1, 0, "perigee")
        self.assertEqual(first["method"], "html-main")
        self.assertIn("Article title", first["text"])
        self.assertNotIn("menu", first["text"])
        self.assertNotIn("Inline controls", first["text"])
        self.assertNotIn("123 units", first["text"])
        later = web.passage("u", html, "text/html", "utf-8", 1, first["next_offset"], "perigee")
        self.assertIn("Minimum perigee 123 units", later["text"])
        self.assertGreater(later["match_offset"], first["match_offset"])
        self.assertIsNone(later["next_offset"])

    def test_web_passage_still_checks_text_outside_main(self):
        html = b"<nav>GAIA benchmark solutions</nav><main><p>Text</p></main>"
        with self.assertRaisesRegex(ValueError, "Benchmark"):
            web.passage("u", html, "text/html", "utf-8", 1, 0, "")

    def test_xlsx_sheet_location(self):
        if not self.caps["table_xlsx"]:
            self.skipTest("openpyxl fehlt")
        import openpyxl
        wb = openpyxl.Workbook()
        wb.active.title = "Hinweise"
        ws = wb.create_sheet("Daten")
        for r in [("Team","Points","Jahr"),("a",12,2020),("b",19,2020),("a",11,2020),("z",1234,2021)]:
            ws.append(r)
        buf = io.BytesIO()
        wb.save(buf)
        b = self.box(Task("?",".xlsx",buf.getvalue()))
        self.assertEqual(b.table(sheet="Daten")["sheets"],["Hinweise","Daten"])
        evidence = b.rank_sums("Team","Points",{"Jahr":2020},2,"Daten")
        self.assertEqual(evidence["sheet"],"Daten")
        self.assertEqual(evidence["ranking"],[["a","23"],["b","19"]])

    def test_image_pixel(self):
        if not self.caps["image"]:
            self.skipTest("Pillow fehlt")
        from PIL import Image
        f = io.BytesIO()
        Image.new("RGB",(4,3),(20,40,60)).save(f,format="PNG")
        self.assertEqual(self.box(Task("?",".png",f.getvalue())).image(xy=[1,1])["rgb"],(20,40,60))

    def test_pdf_text_and_scanned_page_fallback(self):
        if not self.caps["pdf"] or not self.caps["ocr"]:
            self.skipTest("PyMuPDF/Tesseract fehlen")
        import fitz
        with fitz.open() as origin:
            p = origin.new_page(width=400,height=120)
            p.insert_text((25,75),"ORANGE 742",fontsize=38)
            png = p.get_pixmap(matrix=fitz.Matrix(2,2)).tobytes("png")
        with fitz.open() as doc:
            p = doc.new_page()
            p.insert_text((50,50),"Page one")
            p = doc.new_page(width=400,height=120)
            p.insert_image(p.rect,stream=png)
            data = doc.tobytes()
        task = Task("Welche Zahl steht auf Seite zwei?",".pdf",data)
        self.assertIn("Page one",self.box(task).pdf()["text"])
        steps = [output("tool",tool="pdf",args={"page":2}),final("742","attachment",[{"id":1}])]
        result, events = self.agent(task,steps)
        self.assertEqual(result["status"],"answered")
        fallback = next(e for e in events if e["event"]=="tool" and e["tool"]=="ocr")
        self.assertEqual(fallback["result"]["page"],2)
        self.assertIn("742",fallback["result"]["text"])

    def agent(self, task, steps):
        it = iter(steps)
        class Script:
            def complete(self,messages):
                return next(it)
        events = []
        result = solve(task,self.cfg,{**self.caps,"web_search":True},"agent",events.append,
                       lambda *args: Script())
        return result,events

    def test_attached_text_goes_first(self):
        steps = [output("tool",tool="search",args={"query":"anything"}),
                 output("tool",tool="text",args={}),final("blue","attachment",[{"id":2}])]
        with patch("gaia_agent.web.search", side_effect=AssertionError("unexpected network")) as search:
            result, events = self.agent(Task("Which colour?",".txt",b"blue"),steps)
        self.assertEqual(result["model_answer"],"blue")
        search.assert_not_called()
        self.assertIn("Zuerst", next(e for e in events if e["event"] == "tool_error")["error"])

    def test_web_requires_verbatim_opened_passage(self):
        url = "https://www.nasa.gov/example"
        steps = [output("tool",tool="search",args={"query":"moon corpus"}),
                 final("Moon","research",[{"id":1,"quote":"Moon"}]),
                 output("tool",tool="open_source",args={"url":url,"needle":"target"}),
                 final("Moon","research",[{"id":3,"quote":"invented sentence"}]),
                 final("Moon","research",[{"id":3,"quote":"target is Moon"}])]
        with patch("gaia_agent.web.search",return_value={"results":[{"title":"Test","url":url}]}), (
             patch("gaia_agent.web.retrieve",return_value=(url,"text/html","utf-8",b"<p>target is Moon</p>"))):
            result, events = self.agent(Task("Name the target."),steps)
        self.assertEqual(result["model_answer"],"Moon")
        self.assertEqual(sum(e["event"]=="missing_facts" for e in events),2)

    def test_error_analysis(self):
        from gaia_agent.runner import diagnosis
        self.assertEqual(diagnosis({"status":"answered","model_answer":"b, a","events":[]},"a, b"),"answer_format")
        self.assertEqual(diagnosis({"status":"answered","model_answer":"7","events":[{"event":"tool","tool":"python"}]},"8"),"calculation_suspected")
        self.assertEqual(diagnosis({"status":"answered","model_answer":"Moon","events":[]},"Mars"),"facts_suspected")
