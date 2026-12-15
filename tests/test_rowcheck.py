import unittest
from webagent.rowcheck import check_rows

Q = "Who has the number before and after Taishō Tamai's number as of July 2023?"
PAGE = "13\nPitcher\nNabatame, Tsubasa\n18\nPitcher\nYoshida, Kosei\n19\nPitcher\nTamai, Taisho\n20\nPitcher\nUehara, Kenta"


class RowCheck(unittest.TestCase):
    def check(self, answer, header, page=PAGE):
        return check_rows(Q, answer, [{"url":"https://example.org", "text":page,
                                        "period_context":[header]}])

    def test_trace(self):
        self.assertTrue(self.check("Nabatame, Uehara","UPDATE:At the end of 2026 season",PAGE.replace("Yoshida","Yamasaki")))

    def test_right_year_wrong_row(self):
        self.assertTrue(self.check("Nabatame, Uehara","2023 roster"))

    def test_right_rows_wrong_year(self):
        self.assertTrue(self.check("Yoshida, Uehara","2026 roster"))

    def test_missing_period(self):
        self.assertTrue(self.check("Yoshida, Uehara",""))

    def test_supported(self):
        self.assertFalse(self.check("Yoshida, Uehara","2023 roster"))

    def test_same_relation_other_names(self):
        q = "Find the number before and after Lia Chen's number as of June 2017"
        source = {"url":"x","text":"2017 roster\n5 | Driver | May West\n6 | Driver | Lia Chen\n7 | Driver | Ann Rose"}
        self.assertFalse(check_rows(q,"West, Rose",[source]))
