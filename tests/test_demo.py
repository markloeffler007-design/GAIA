import unittest
from pathlib import Path

from gaia_agent.demo import solve_csv
from gaia_agent.scoring import correct

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "Welche zwei Städte hatten im Jahr 2023 den höchsten Gesamtumsatz? Gib sie absteigend nach Umsatz als kommagetrennte Liste aus."


class CsvExample(unittest.TestCase):
    def test_complete(self):
        answer, evidence = solve_csv(QUESTION, (ROOT / "examples/umsatz.csv").read_bytes())
        expected = "Leipzig, Bremen"
        self.assertEqual(answer, expected)
        self.assertTrue(correct(answer, expected))
        self.assertEqual(evidence["ranking"], [["Leipzig", "151"], ["Bremen", "145"]])
        self.assertEqual(evidence["matched_rows"], 7)
