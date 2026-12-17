"""Resolve a dated NPB registration through the player IDs, never today's uniform."""

import re
import socket
from datetime import date
from urllib.parse import urlsplit

import httpx
from bs4 import BeautifulSoup
from fastmcp.exceptions import ToolError

from webagent.rowcheck import adjacent_subject, normalized
from webagent.server import RESEARCH_UA, fetch_page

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


async def linked_profiles(subject):
    """Use article links only for discovery. The NPB registry verifies every fact."""
    async with httpx.AsyncClient(
        timeout=15, headers={"User-Agent": RESEARCH_UA}
    ) as http:
        response = await http.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "parse",
                "page": subject,
                "prop": "externallinks",
                "format": "json",
                "formatversion": 2,
            },
        )
        links = (
            response.raise_for_status().json().get("parse", {}).get("externallinks", [])
        )
    return list(
        dict.fromkeys(
            "https://" + link.split("://", 1)[1]
            for link in links
            if re.fullmatch(r"https?://npb\.jp/bis/eng/players/[0-9]+\.html", link)
        )
    )


async def npb_page(url):
    # A configured HTTPS proxy may be the only host with working DNS.
    # Never proxy arbitrary URLs or follow redirects in this fallback.
    if not re.fullmatch(
        r"https://npb\.jp/(?:bis/eng/players/[0-9]+|announcement/[0-9]{4}/registered_[a-z]+)\.html",
        url,
    ):
        raise ToolError("Invalid NPB URL")
    try:
        return await fetch_page(url, detailed=True)
    except socket.gaierror:
        pass
    async with (
        httpx.AsyncClient(timeout=15, headers={"User-Agent": RESEARCH_UA}) as http,
        http.stream("GET", url, follow_redirects=False) as response,
    ):
        response.raise_for_status()
        if (
            response.headers.get("content-type", "").split(";")[0].strip().lower()
            != "text/html"
        ):
            raise ToolError("Expected NPB HTML")
        body = bytearray()
        async for chunk in response.aiter_bytes():
            if len(body) + len(chunk) > 5_000_000:
                raise ToolError("NPB page too large")
            body.extend(chunk)
        return body.decode(response.encoding or "utf-8", errors="replace")


async def official_rows(profile, subject, day):
    player = re.fullmatch(r"/bis/eng/players/(\d+)\.html", urlsplit(profile).path)
    if not player or urlsplit(profile).hostname != "npb.jp":
        raise ToolError("Expected NPB player profile")
    html = await npb_page(profile)
    family, given = profile_name(html)
    if sorted(normalized(subject).split()) != sorted(
        normalized(family + " " + given).split()
    ):
        raise ToolError("Different player")
    team = re.search(r"/players/active/rst_([a-z]+)\.html", html)
    if not team:
        raise ToolError("Missing club roster")
    registry = f"https://npb.jp/announcement/{day.year}/registered_{team[1]}.html"
    rows = list(registration_rows(await npb_page(registry), day))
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
        last, first = profile_name(html if pid == player[1] else await npb_page(url))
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
