import pytest
from webagent.extract import extract
from webagent import specialists as sp


def test_speaker():
    q = 'What does Pat say in response to the question "Is it ready?"'
    assert extract(q, {"url": "A: Is it ready?\nPat: Yes."})[0] == "Yes"
    assert not extract(q, {"url": "A: Is it ready?\nOther: Yes."})


def test_topic():
    q = "Who nominated the only Featured Article on Wikipedia about a bird that was promoted in April 2019?"
    url = "https://en.wikipedia.org/wiki/Wikipedia:Featured_article_candidates/Featured_log/April_2019"
    page = "Finch [ edit ]\nNominator(s): Author ( talk ) 14:01\nThis bird is small."
    assert extract(q, {url: page})[0] == "Author"
    assert not extract(q, {url: page.replace("bird", "cat")})


def test_tie():
    q = "Least number of athletes at 1996 Summer Olympics alphabetical IOC"
    pages = {"https://en.wikipedia.org/wiki/1996_Summer_Olympics":
             "Country | Athletes\nItaly | 1\nCanada | 1\nTotal | 2"}
    assert not extract(q, pages)
    pages["https://www.olympedia.org/"] = "Athlete count for 1996 Summer Olympics\nTable totals (ascending): ITA = 1, CAN = 1"
    assert extract(q, pages)[0] == "CAN"


@pytest.mark.asyncio
async def test_batch_retry(monkeypatch):
    async def generate(model, prompt, data, schema):
        if schema is sp.Selection:
            raise ValueError("truncated")
        return schema(include=data["item"] == "pear")

    monkeypatch.setattr(sp, "generate", generate)
    assert await sp.select("fruit", ["pear", "rock"], "test", []) == "pear"


def test_replay_reads_only():
    from webagent.gaia import replay_sources
    t = {"question": 'What does Pat say in response to the question "Ready?"'}
    row = {"task": t, "answer": "wrong", "trace": []}
    assert replay_sources(t, row, []) is None
    row["trace"].append({"action": "read", "value": "https://example.org/dialog",
                         "result": "A: Ready?\nPat: Absolutely."})
    assert replay_sources(t, row, []) == "Absolutely"
    assert replay_sources({"question": "different"}, row, []) is None


def test_roster_search():
    from webagent.gaia import focused_query
    assert focused_query("pitchers before and after in 2018", "Example Team – No. 8") == (
        '"Example Team" 2018 roster pitchers 7 8 9')


def test_profession():
    from webagent.extract import profession
    url = "https://chem.libretexts.org/2.E%3A_Exercises"
    q = "surname of the equine veterinarian in 2.E Exercises"
    assert profession(q, url, "A horse doctor in France named Smith,")[0] == "Smith"
    assert not profession(q, url, "A doctor named Smith,")


def test_cast_credit():
    from webagent.extract import film_credit
    from webagent.evidence import Ledger
    ledger = Ledger("Who did the actor who played Miles in A play in B.? First name only.")
    ledger.role_search("Chris Park as Miles")
    assert film_credit(ledger, "https://en.wikipedia.org/wiki/Chris_Park",
                       "2007: B. − as Max King")[0] == "Max"


@pytest.mark.asyncio
async def test_botany(monkeypatch):
    async def identify(model, prompt, data, schema):
        return schema(part={"kale": "leaf", "apple": "fruit", "cheese": "animal"}[data["food"]])
    monkeypatch.setattr(sp, "generate", identify)
    assert await sp.select("Just the vegetables, exclude botanical fruits",
                           ["apple", "cheese", "kale"], "local", []) == "kale"
