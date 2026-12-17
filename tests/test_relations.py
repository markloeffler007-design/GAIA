"""Relations across table headers, two sources and abbreviations (after run 5).

Synthetic pages with invented names; each pattern has a valid and adversarial case.
"""

from gaia_agent.checks import code_checks
from gaia_agent.frame import frame_question
from gaia_agent.spans import units


def fact(i, text, url="https://example.org/page", source="open_source", **extra):
    return dict(id=i, source=source, text=text, url=url, arguments={"url": url}, **extra)


def first(q, answer, cited, facts=None):
    _, p = frame_question(q)
    return code_checks(q, p, answer, cited, facts or cited)[0]


# Role given by a column header -----------------------------------------------------

AGENT_Q = "Who nominated the only Featured Article on English Wikipedia about a lizard that was promoted in March 2011?"
LIST_URL = "https://en.wikipedia.org/wiki/Wikipedia:Featured_articles_promoted_in_2011"


def promoted(heading="Promoted in March 2011", extra_col=False):
    head = "| Article | Main page date | Nominator |" + (" Promoted by |" if extra_col else "")
    sep = "| --- | --- | --- |" + (" --- |" if extra_col else "")
    rows = ["| Velvet Harbor | May 1, 2013 | Quillon |" + (" Ardent Vale |" if extra_col else ""),
            "| Spinodrax | June 2, 2014 | Tarrow Fen |" + (" Ardent Vale |" if extra_col else "")]
    return fact(1, f"## {heading}\n{head}\n{sep}\n" + "\n".join(rows), LIST_URL)


LOG = fact(2, "### Velvet Harbor\nNominator(s): Quillon\nA novel about a port town.\n"
              "### Spinodrax\nNominator(s): Tarrow Fen\nSpinodrax is a genus of extinct lizard.",
           "https://en.wikipedia.org/wiki/Wikipedia:Featured_article_candidates/Featured_log/March_2011")


def test_column_header_gives_the_role_of_the_cell():
    check = first(AGENT_Q, "Tarrow Fen", [promoted(), LOG])
    assert check.status == "supported" and "Nominator" in check.condition and "Spinodrax" in check.quote


def test_neighbouring_article_row_is_contradicted():
    check = first(AGENT_Q, "Quillon", [promoted(), LOG])
    assert check.status == "contradicted" and "Spinodrax" in check.reason


def test_other_role_column_is_not_the_nominator():
    check = first(AGENT_Q, "Ardent Vale", [promoted(extra_col=True), LOG])
    assert check.status != "supported"


def test_misleading_main_page_date_does_not_give_the_period():
    table = promoted(heading="Promoted in February 2011")
    table["text"] = table["text"].replace("June 2, 2014", "March 9, 2011")
    table["url"] = table["arguments"]["url"] = "https://en.wikipedia.org/wiki/Featured_list"
    article = fact(3, "Spinodrax is a genus of extinct lizard.", "https://en.wikipedia.org/wiki/Spinodrax")
    check = first(AGENT_Q, "Tarrow Fen", [table, article])
    assert check.status == "open" and "another date" in check.reason


def test_topic_unknown_names_the_page_to_open():
    check = first(AGENT_Q, "Tarrow Fen", [promoted()])
    assert check.status == "open"
    assert check.action == {"tool": "open_source", "arguments": {"url": "https://en.wikipedia.org/wiki/Spinodrax"}}


# Two relations: actor in the source work, role in the target work -------------------

CHAIN_Q = ("Who did the actor who played Ray in the Danish-language version of Busy House play in "
           "Harbor Lights? Give only the first name.")
SOURCE = fact(1, "Travle Hjem (Busy Home) is a Danish sitcom adapted from Busy House.\n## Cast\n"
                 "Mikkelsen Brask as Rune (Ray)\nAstrid Lund as Dorte (Debra)",
              "https://en.wikipedia.org/wiki/Travle_Hjem")
TARGET = fact(2, "Harbor Lights is a Danish drama.\n## Cast\n| Actor | Character | Years |\n| --- | --- | --- |\n"
                 "| Mikke Brask | Søren Holt | 2005–2007 |\n| Nils Brask | Jonas Lind | 2005 |",
              "https://en.wikipedia.org/wiki/Harbor_Lights")
SHORT_FORM = fact(3, '{"hits": [{"title": "Travle Hjem (TV Series)", "excerpt": "Travle Hjem: With Mikke '
                     'Brask, Astrid Lund."}]}', source="web_search")


def test_short_form_with_the_same_work_links_both_relations():
    check = first(CHAIN_Q, "Søren", [SOURCE, TARGET], [SOURCE, TARGET, SHORT_FORM])
    assert check.status == "supported" and "[Mikke Brask = Mikkelsen Brask]" in check.quote


def test_shared_surname_alone_is_not_identity():
    # No source shows that the short form is the same person.
    check = first(CHAIN_Q, "Søren", [SOURCE, TARGET])
    assert check.status == "open" and "shared surname" in check.reason
    assert check.action["tool"] == "web_search"
    # Another actor with the same surname stays unlinked as well.
    other = first(CHAIN_Q, "Jonas", [SOURCE, TARGET], [SOURCE, TARGET, SHORT_FORM])
    assert other.status != "supported"


def test_both_evidence_ids_are_required():
    check = first(CHAIN_Q, "Søren", [TARGET], [SOURCE, TARGET, SHORT_FORM])
    assert check.status == "open" and "not cited" in check.reason


def test_wrong_series_and_actor_as_answer_stay_rejected():
    elsewhere = dict(TARGET, url="https://en.wikipedia.org/wiki/Night_Ferry",
                     text=TARGET["text"].replace("Harbor Lights", "Night Ferry"))
    assert first(CHAIN_Q, "Søren", [SOURCE, elsewhere], [SOURCE, elsewhere, SHORT_FORM]).status == "open"
    assert first(CHAIN_Q, "Mikkelsen", [SOURCE, TARGET], [SOURCE, TARGET, SHORT_FORM]).status == "contradicted"


# Sentence bounds and the asked place --------------------------------------------------

PLACE_Q = "Where were the specimens described by Orlov in the 2009 paper deposited? Just give the city name without abbreviations."


def test_place_abbreviation_does_not_split_the_sentence():
    text = "The specimens were deposited in the Zoological Institute, St. Petersburg (ZIN). Other text."
    assert units(text)[0].text.endswith("(ZIN).")
    check = first(PLACE_Q, "Saint Petersburg", [fact(1, text)])
    assert check.status == "supported"


def test_real_boundaries_still_split():
    assert len(units("He lived at 12 Baker St. The house was old.")) == 2
    assert len(units("The type was lost in 1998. Petersburg kept a copy.")) == 2
    assert len(units("Collected by A. B. Orlov. Deposited later.")) == 2


def test_author_address_is_not_the_deposit_place():
    text = ("The specimens were deposited in the museum collection.\n"
            "Author address: Department of Zoology, St. Louis, USA.")
    check = first(PLACE_Q, "Saint Louis", [fact(1, text)])
    assert check.status == "contradicted" and "address" in check.reason


def test_street_abbreviation_is_not_saint():
    text = "The specimens were deposited at the museum on Louis St. in Lyon."
    assert first(PLACE_Q, "Saint Louis", [fact(1, text)]).status != "supported"
