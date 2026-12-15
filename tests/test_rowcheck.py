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


class HistoricalRetrieval(unittest.TestCase):
    def test_selection_widget_and_statistic_are_not_roster_dates(self):
        from webagent.rowcheck import scope_lines
        self.assertEqual(scope_lines("Fighters Select season 2026\nNPB statistics (through 2023 season)"), [])
        self.assertEqual(scope_lines("UPDATE:At the end of 2026 season"), ["UPDATE:At the end of 2026 season"])

    def test_archive_gets_a_read_slot(self):
        from webagent.rowcheck import historical_order
        candidates = [{"url":u} for u in ["https://a.org/player/test","https://b.org/player/test",
                                          "https://c.org/roster/t-nf13423/y-2023"]]
        self.assertEqual(historical_order([0,1,2], candidates, [], Q), [2,0,1])
        self.assertEqual(historical_order([0,1,2], candidates, [candidates[1]["url"]], Q), [1,2,0])

    def test_statscrew_challenge(self):
        from webagent.research import html_text
        with self.assertRaisesRegex(ValueError, "Browser challenge"):
            html_text("<main>Please wait while your request is being verified...</main>",
                      "https://example.org/roster/", {})

    def test_missing_jersey_column(self):
        from webagent.rowcheck import missing_number_query
        page = "2023 Example Fighters Roster\nJapan Pacific League\nPlayer | Bats | Birth Date"
        self.assertIn("背番号", missing_number_query(Q, page))
        self.assertFalse(missing_number_query(Q, page + " | Jersey"))
