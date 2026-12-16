"""Date-pinned roster questions: today's roster must never answer a 2023 question."""
import httpx
import pytest

from webagent.rowcheck import (check_rows, lookup_snapshot, numbered_rows, requested_month,
                               scope_lines, snapshot_date, snapshot_matches, snapshot_scope,
                               table_header)
from webagent.workflow import Choice, Draft, Strategy, Verdict, research

Q = ("Who are the pitchers with the number before and after Taishō Tamai's number as of "
     "July 2023? Give them to me in the form Pitcher Before, Pitcher After, use their last "
     "names only, in Roman characters.")
LIVE = "https://npb.jp/bis/eng/players/active/rst_f.html"
SNAP = "https://web.archive.org/web/20230712033120/" + LIVE
BODY = ("Player List\nHokkaido Nippon-Ham Fighters\nPitchers\n"
        "17 Pitcher\nItoh, Hiromi\nHokkaido Nippon-Ham Fighters\n"
        "18 Pitcher\n{p18}\nHokkaido Nippon-Ham Fighters\n"
        "19 Pitcher\nTamai, Taisho\nHokkaido Nippon-Ham Fighters\n"
        "20 Pitcher\nUehara, Kenta\nHokkaido Nippon-Ham Fighters\n")
PAGES = {
    LIVE: "Wednesday, July 15, 2026\n" + BODY.format(p18="Yamasaki, Sachiya"),
    SNAP: "Wednesday, July 12, 2023\n" + BODY.format(p18="Yoshida, Kosei"),
}


def test_snapshot_helpers():
    assert snapshot_date(SNAP) == "2023-07-12"
    assert snapshot_date(LIVE) == ""
    assert requested_month(Q) == 7
    assert snapshot_matches(snapshot_scope(SNAP), "2023", 7)
    assert not snapshot_matches("Archived snapshot 2024-01-03 roster", "2023", 7)
    assert snapshot_matches("Archived snapshot 2023-03-03 roster", "2023", 0)


def test_page_header_date_dates_the_roster():
    assert scope_lines(PAGES[LIVE])[0] == "Wednesday, July 15, 2026"


def test_npb_rows_and_header_aware_tables():
    rows = list(numbered_rows(PAGES[SNAP]))
    assert (18, "pitcher", {"yoshida", "kosei"}) in rows
    table = "No. | Name | Pos\n18 | Yoshida Kosei | P\n19 | Tamai Taisho | P\n20 | Uehara Kenta | P"
    assert (19, "p", {"tamai", "taisho"}) in list(numbered_rows(table))
    # A later chunk lacks the header row; the stored header restores the column meaning.
    chunk = "18 | Yoshida Kosei | P\n19 | Tamai Taisho | P\n20 | Uehara Kenta | P"
    source = {"url": "x", "text": chunk, "header": table_header(table),
              "period_context": ["Archived snapshot 2023-07-12 roster"]}
    assert check_rows(Q, "Yoshida, Uehara", [source]) == ""


def test_archived_capture_beats_current_roster():
    live = {"url": LIVE, "text": PAGES[LIVE], "period_context": scope_lines(PAGES[LIVE])}
    snap = {"url": SNAP, "text": PAGES[SNAP], "period_context": [snapshot_scope(SNAP)]}
    assert check_rows(Q, "Yamasaki, Uehara", [live])      # wrong period: rejected
    assert check_rows(Q, "Yamasaki, Uehara", [snap])      # wrong name for 2023: rejected
    assert check_rows(Q, "Yoshida, Uehara", [snap]) == ""


@pytest.mark.asyncio
async def test_lookup_snapshot():
    seen = {}

    def api(request):
        seen.update(request.url.params)
        return httpx.Response(200, json={"archived_snapshots": {"closest": {
            "available": True, "timestamp": "20230712033120",
            "url": "http://web.archive.org/web/20230712033120/" + LIVE}}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(api)) as http:
        assert await lookup_snapshot(LIVE, "2023", 7, http) == SNAP
        assert await lookup_snapshot(SNAP, "2023", 7, http) == ""
    assert seen["timestamp"] == "20230715" and seen["url"] == LIVE

    def empty(request):
        return httpx.Response(200, json={"archived_snapshots": {}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(empty)) as http:
        assert await lookup_snapshot(LIVE, "2023", 7, http) == ""


class Search:
    status = {}

    async def __call__(self, query):
        return [{"url": LIVE, "title": "Player List Hokkaido Nippon-Ham Fighters roster"}]


async def read(url, event):
    return PAGES[url]


async def llm(model, prompt, data, schema):
    if schema is Strategy:
        return Strategy(needs_web=True, subquestions=[], queries=["Fighters roster pitchers", "alternate roster query"])
    if schema is Draft:
        text = " ".join(e["text"] for e in data["evidence"])
        answer = "Yamasaki, Uehara" if "Yamasaki" in text else "Yoshida, Uehara"
        return Draft(answer=answer, sources=data["allowed_source_ids"][:1], missing="")
    if schema is Verdict:
        return Verdict(supported=True, complete=True, feedback="")
    return Choice(ids=[0])


@pytest.mark.asyncio
async def test_pipeline_uses_archived_capture(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBED_MODEL", "")
    trace = []

    async def archive(url, year, month):
        assert (url, year, month) == (LIVE, "2023", 7)
        return SNAP

    answer = await research(Q, Search(), read, trace, "local", 6, tmp_path / "db", llm, archive)
    assert answer == "Yoshida, Uehara"
    queued = next(i for i, e in enumerate(trace) if e.get("archive_queued") == SNAP)
    following = [e for e in trace[queued + 1:] if e["action"] in {"search", "read"}]
    assert following[0]["action"] == "read"
    assert following[0]["value"] == SNAP


@pytest.mark.asyncio
async def test_pipeline_refuses_current_roster_without_capture(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBED_MODEL", "")

    async def none(url, year, month):
        return ""

    with pytest.raises(ValueError, match="Keine bestätigte"):
        await research(Q, Search(), read, [], "local", 6, tmp_path / "db", llm, none)


def test_split_rows_with_distractors_and_conflicts():
    from webagent.rowcheck import adjacent_surnames

    text = "13\nPitcher\nNabatame, Tsubasa\n" + PAGES[SNAP].replace(" Pitcher", "\nPitcher")
    source = {"id": 7, "url": SNAP, "text": text, "period_context": [snapshot_scope(SNAP)]}
    assert adjacent_surnames(Q, [source]) == ("Yoshida, Uehara", 7)
    other = dict(source, id=8, text=text.replace("Yoshida", "Other"))
    assert adjacent_surnames(Q, [source, other]) is None
    assert adjacent_surnames(Q, [dict(source, text=text.replace("18\n", "24\n"))]) is None
    assert adjacent_surnames(Q, [dict(source, period_context=["2026 roster"])]) is None


@pytest.mark.asyncio
async def test_capture_replaces_profile_on_last_step(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBED_MODEL", "")
    profile = "https://example.org/player/42"
    trace = []

    class Results(Search):
        async def __call__(self, query):
            return [{"url": profile, "title": "Tamai pitcher"}, {"url": LIVE, "title": "Player List"}]

    async def archive(url, year, month):
        return SNAP

    async def fetch(url, event):
        return PAGES.get(url, "Individual profile")

    answer = await research(Q, Results(), fetch, trace, "local", 3, tmp_path / "db", llm, archive)
    assert [e["value"] for e in trace if e["action"] == "read"] == [LIVE, SNAP]
    assert answer == "Yoshida, Uehara"
    assert any(e.get("method") == "adjacent_rows" for e in trace)
