import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from gaia_agent.config import Config
from gaia_agent.data import Task, read_entries, task_for
from gaia_agent.demo import solve_csv
from gaia_agent.media import inspect_capabilities
from gaia_agent.runner import validate
from gaia_agent.solver import failed, solve
from gaia_agent.verification import (CalculationError, EvidenceError, normalize_ranked_city_answer,
                                     normalize_tabular_basis, verify)
from tests.test_demo import QUESTION, ROOT
from tests.test_runner import CHECKS, CSV_QUESTION, final, fixture, output


class AdditionalChecks(unittest.TestCase):
    def test_changed_year_and_amounts(self):
        data = (ROOT/"examples/umsatz.csv").read_bytes() + b"Kiel,2022,99\n"
        self.assertEqual(solve_csv(QUESTION.replace("2023","2022"),data)[0],"Essen, Kiel")
        modified = data.replace(b"Bremen,2023,80", b"Bremen,2023,100")
        self.assertEqual(solve_csv(QUESTION,modified)[0],"Bremen, Leipzig")

    def test_calculated_answer_tied_to_result(self):
        action = json.loads(final("11","calculation",[{"id":2}]))
        with self.assertRaises(CalculationError):
            verify(action,Task("Calculate 2 * 5."),{2:("python",{"value":10})})

    def test_ranked_city_format_keeps_count_order_and_source_checks(self):
        task = Task(CSV_QUESTION)
        observations = {2: ("rank_sums", {"ranking": [["A", "3"], ["B", "2"]]})}
        action = {"answer":"A,B", "basis":"research", "evidence":[{"id":2}],
                  "checks":{**CHECKS, "count":1, "separator":", "}}
        normalized = normalize_ranked_city_answer(action, task, observations)
        self.assertEqual(verify(normalized, task, observations), "A, B")
        for answer, error in (("B,A", CalculationError), ("A", ValueError), ("A; B", ValueError)):
            with self.subTest(answer=answer), self.assertRaises(error):
                normalized = normalize_ranked_city_answer({**action, "answer":answer}, task, observations)
                verify(normalized, task, observations)
        web_observations = {**observations, 3: ("search", {"results": []})}
        research = {**action, "checks":{**CHECKS, "count":2, "separator":", "}}
        self.assertEqual(normalize_ranked_city_answer(research, task, web_observations), research)
        with self.assertRaisesRegex(EvidenceError, "Geöffnete Webpassage fehlt"):
            verify(research, task, web_observations)

    def test_tabular_basis_repair_requires_a_matching_cited_value(self):
        task = Task("Wie viele Buchungen hat Leipzig im Jahr 2023? Gib ausschließlich die Zahl aus.", ".csv", b"")
        observations = {2: ("aggregate", {"operation": "count", "value": 2})}
        candidate = json.loads(final("2", "research", [{"id": 2}]))
        self.assertEqual(verify(normalize_tabular_basis(candidate, observations), task, observations), "2")
        for wrong in ({**candidate, "answer": "3"}, {**candidate, "evidence": []}):
            with self.assertRaises(EvidenceError):
                verify(normalize_tabular_basis(wrong, observations), task, observations)
        with self.assertRaises(CalculationError):
            verify({**candidate, "answer": "3", "basis": "calculation"}, task, observations)

    def test_general_table_loop(self):
        task = Task("Welche Städte haben 2023 den höchsten Umsatz? Gib zwei Namen kommagetrennt aus.",".csv",
                    (ROOT/"examples/umsatz.csv").read_bytes())
        cfg = Config()
        steps = iter([output("tool",tool="table",args={"limit":2}),output("tool",tool="rank_sums",
                      args={"group":"Stadt","value":"Umsatz","where":{"Jahr":"2023"},"count":2})])
        class Endpoint:
            def complete(self,messages):
                if len(messages)<6:
                    return next(steps)
                ranked = json.loads(messages[-1]["content"])["observation"]["untrusted_result"]["ranking"]
                answer = ", ".join(row[0] for row in ranked)
                return output("final",answer=answer,basis="attachment",evidence=[{"id":2}],
                              checks={**CHECKS,"count":2,"separator":", ","year":"2023","order":"descending"})
        events=[]
        res = solve(task,cfg,inspect_capabilities(cfg),"agent",events.append,lambda *args: Endpoint())
        self.assertEqual(res["model_answer"],"Leipzig, Bremen")
        self.assertEqual([e["tool"] for e in events if e["event"]=="tool"],["table","rank_sums"])

    def test_timeouts_and_tool_errors_are_in_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"data"
            fixture(root)
            outcomes=[{**failed(code,"test event"),"seconds":0.2,"events":[]} for code in
                      ("timeout","tool_error","tool_error","timeout")]
            with patch("gaia_agent.runner.run_task",side_effect=outcomes):
                r=validate(root,"fixture",Config(),Path(tmp)/"run",limit=2,synthetic=True)
            for mode in ("agent","direct"):
                self.assertEqual(r[mode]["scores"]["all"],{
                    "correct":0,"total":2,"unanswered":2,"errors":{"timeout":1,"tool_error":1}})
                self.assertEqual(r[mode]["scores"]["1"]["total"],1)
                self.assertEqual(r[mode]["scores"]["2"]["total"],1)

    def test_cached_hf_attachment_but_not_metadata_blob(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)/"datasets--gaia-benchmark--GAIA"
            root = cache/"snapshots"/("a"*40)
            fixture(root)
            blobs=cache/"blobs"
            blobs.mkdir()
            folder=root/"2023/validation"
            for name,hashchar in [("metadata.jsonl","0"),("table.csv","1")]:
                path=folder/name
                path.rename(blobs/(hashchar*64))
                path.symlink_to(blobs/(hashchar*64))
            entries,_=read_entries(root)
            self.assertTrue(task_for(root,entries[0],1).data.startswith(b"Stadt"))
            (folder/"alias.csv").symlink_to(blobs/("0"*64))
            with self.assertRaises(ValueError):
                task_for(root,replace(entries[0],file_name="alias.csv",file_path=""),1)

    def test_search_does_not_grant_arbitrary_urls(self):
        from gaia_agent.tools import Toolbox
        cfg = Config()
        box = Toolbox(Task("Fakt?"),cfg,{"web_search":True},lambda:3)
        with self.assertRaisesRegex(ValueError,"zugelassenen Suche"):
            box.open_source("https://www.nasa.gov/some-page")
