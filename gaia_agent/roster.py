"""Resolve a dated NPB registration through the player IDs, never today's uniform."""

import re
from datetime import date
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
from fastmcp.exceptions import ToolError

from webagent.rowcheck import adjacent_subject, normalized
from webagent.server import fetch_page

from .pages import cutoff


def is_pitchers(question):
    return bool(
        adjacent_subject(question)
        and "pitcher" in question.casefold()
        and cutoff(question)
    )


def profile_name(html):
    title = BeautifulSoup(html, "html.parser").title
    name = re.match(
        r"([A-Za-z'’-]+),\s*([A-Za-z'’-]+)", title.get_text(strip=True) if title else ""
    )
    if not name:
        raise ToolError("Missing NPB surname, given name")
    return name.groups()


def registration_rows(html, day):
    for tr in BeautifulSoup(html, "html.parser").select("tr"):
        cells = tr.find_all(["td", "th"], recursive=False)
        if len(cells) != 4:
            continue
        stamp, role, number, name = ["".join(c.stripped_strings) for c in cells]
        link = cells[3].find("a", href=True)
        player = link and re.search(r"/players/(\d+)\.html$", link["href"])
        if (
            not player
            or not number.isdigit()
            or not re.fullmatch(r"\d{1,2}/\d{1,2}", stamp)
        ):
            continue
        month, d = map(int, stamp.split("/"))
        # NPB registration years begin with December of the preceding year.
        since = date(day.year - (month == 12), month, d)
        if since <= day:
            yield int(number), player[1], "".join(role.split()), name, since.isoformat()


async def official_rows(profile, subject, day):
    player = re.fullmatch(r"/bis/eng/players/(\d+)\.html", urlsplit(profile).path)
    if not player or urlsplit(profile).hostname != "npb.jp":
        raise ToolError("Expected NPB player profile")
    html = await fetch_page(profile, detailed=True)
    family, given = profile_name(html)
    if sorted(normalized(subject).split()) != sorted(
        normalized(family + " " + given).split()
    ):
        raise ToolError("Different player")
    team = re.search(r"/players/active/rst_([a-z]+)\.html", html)
    if not team:
        raise ToolError("Missing club roster")
    registry = f"https://npb.jp/announcement/{day.year}/registered_{team[1]}.html"
    rows = list(registration_rows(await fetch_page(registry, detailed=True), day))
    numbers = [n for n, pid, *_ in rows if pid == player[1]]
    if len(numbers) != 1:
        raise ToolError("No unique historical club registration")
    number = numbers[0]
    lines = []
    profiles = []
    for n in range(number - 1, number + 2):
        matches = [r for r in rows if r[0] == n]
        if len(matches) != 1 or matches[0][2] != "投手":
            raise ToolError("Missing, ambiguous or non-pitcher registration")
        _, pid, _, name, since = matches[0]
        url = f"https://npb.jp/bis/eng/players/{pid}.html"
        last, first = profile_name(
            html if pid == player[1] else await fetch_page(url, detailed=True)
        )
        lines.append(f"{n} Pitcher\n{last}, {first}")
        profiles.append(
            dict(url=url, registered=since, name=name, number=n, role="投手")
        )
    return dict(
        url=registry,
        text="\n".join(lines),
        profiles=profiles,
        period_context=[f"{day.year} roster"],
        as_of_verified=day.isoformat(),
    )
