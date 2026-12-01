"""The three domestic sources: Spain (ACB), Israel (Winner League), Lithuania (LKL).

Each provider discovers the season's games of its EuroLeague clubs and parses
a finished game's box score into ``PlayerLine`` rows (both teams). They fetch
through ``net.get(kind, key, url, ...)``, which paces, retries and caches the
response with its provenance (see ``collect.Net``). Parsers are pure functions
of the response text, tested on trimmed copies of real responses.

Season: END year (2027 = 2026-27). ACB's native edition id is END year - 1936
(91); Israel's ``cYear`` is the END year itself; LKL games are dated and must
fall between 1 August and 31 July of the season.
"""

from __future__ import annotations

import html as htmllib
import json
import re
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import requests

from elfantasy.domestic.records import (
    DNP,
    FINAL,
    IN_PROGRESS,
    PLAYED,
    POSTPONED,
    SCHEDULED,
    UNKNOWN,
    DomesticGame,
    PlayerLine,
    finish,
    made_attempted,
    num,
    parse_minutes,
)


class WrongSeason(ValueError):
    """A response that belongs to another season (or another edition)."""


class Unfinished(ValueError):
    """A box score requested for a game that is not final."""


def season_bounds(season: int) -> tuple[date, date]:
    return date(season - 1, 8, 1), date(season, 7, 31)


def _local(utc_iso: str | None, tz: str) -> str | None:
    if not utc_iso:
        return None
    t = datetime.fromisoformat(utc_iso.replace("Z", "+00:00"))
    return t.astimezone(ZoneInfo(tz)).date().isoformat()


# ============================================================================ ACB
ACB_API = "https://api2.acb.com/api"
ACB_COMPETITION = 1  # Liga Endesa
ACB_CLUBS = {"2": ("BAR", "Bar"), "3": ("BAS", "Baskonia"), "9": ("MAD", "Real Madrid"),
             "13": ("PAM", "Valencia")}  # fmt: skip
ACB_STATUS = {"FINALIZED": FINAL, "NOT_STARTED": SCHEDULED, "POSTPONED": POSTPONED,
              "SUSPENDED": POSTPONED}  # fmt: skip


def acb_edition(season: int) -> int:
    return season - 1936


def parse_acb_matches(body: str, season: int, club_id: str) -> list[DomesticGame]:
    d = json.loads(body)
    edition = acb_edition(season)
    out = []
    for m in d.get("matches", []):
        home, away = m.get("homeTeam") or {}, m.get("awayTeam") or {}
        if edition not in (home.get("editionId"), away.get("editionId")):
            raise WrongSeason(f"ACB club {club_id}: match {m.get('id')} is not edition {edition}")
        start = m.get("delayedStartDateTime") or m.get("startDateTime")
        out.append(DomesticGame(
            provider="acb", competition="Liga Endesa", season=season, game_id=str(m["id"]),
            local_date=_local(start, "Europe/Madrid"), tipoff_utc=start, timezone="Europe/Madrid",
            status=ACB_STATUS.get(m.get("matchStatus"), UNKNOWN),
            home_id=str(home.get("clubId")), away_id=str(away.get("clubId")),
            home_name=home.get("fullName", ""), away_name=away.get("fullName", ""),
            home_club=ACB_CLUBS.get(str(home.get("clubId")), (None,))[0],
            away_club=ACB_CLUBS.get(str(away.get("clubId")), (None,))[0],
            home_score=m.get("homeScore"), away_score=m.get("awayScore"),
        ))  # fmt: skip
    return out


def parse_acb_box(body: str, game: DomesticGame) -> list[PlayerLine]:
    d = json.loads(body)
    if not d.get("matchFinished"):
        raise Unfinished(f"ACB match {game.game_id} is not finished")
    edition = acb_edition(game.season)
    lines = []
    overtime = 0
    for t in d.get("teamBoxscores", []):
        team = t.get("team") or {}
        if team.get("editionId") != edition:
            raise WrongSeason(f"ACB match {game.game_id}: team edition {team.get('editionId')}")
        club_id = str(team.get("clubId"))
        quarters = [q for q in t.get("statsByPeriods", []) if q.get("quarter") is not None]
        overtime = max(overtime, sum(1 for q in quarters if q["quarter"] > 4))
        whole = next((q for q in quarters if q["quarter"] == 0), None)
        if whole is None:
            continue  # quarter rows only: never summed into a whole game
        for r in whole.get("stats", {}).get("players", []):
            p = r.get("player") or {}
            mins = parse_minutes(r.get("playTime"))
            name = p.get("nickname") or f"{p.get('firstName', '')} {p.get('lastName', '')}".strip()
            lines.append(finish(PlayerLine(
                provider="acb", competition=game.competition, season=game.season, game_id=game.game_id,
                team_id=club_id, team_name=team.get("fullName", ""), club=ACB_CLUBS.get(club_id, (None,))[0],
                player_ns="acb:licence", player_id=str(p.get("id")), name=name,
                minutes=mins, minutes_precision="seconds", starter=r.get("isStarted"),
                participation=PLAYED if (mins or 0) > 0 else DNP,
                pts=num(r.get("points")), fgm2=num(r.get("twoPointersMade")),
                fga2=num(r.get("twoPointersAttempted")), fgm3=num(r.get("threePointersMade")),
                fga3=num(r.get("threePointersAttempted")), ftm=num(r.get("freeThrowsMade")),
                fta=num(r.get("freeThrowsAttempted")), oreb=num(r.get("offRebounds")),
                dreb=num(r.get("defRebounds")), reb=num(r.get("totalRebounds")),
                ast=num(r.get("assists")), stl=num(r.get("steals")), tov=num(r.get("turnovers")),
                blk=num(r.get("blocks")), blk_against=num(r.get("receivedBlocks")),
                pf=num(r.get("personalFouls")), fd=num(r.get("foulsDrawn")),
                source_eff=num(r.get("rating")),
                extra={"first_name": p.get("firstName"), "last_name": p.get("lastName"),
                       "edition": p.get("editionId")},
            )))  # fmt: skip
    game.overtime = overtime
    return lines


class ACB:
    name = "acb"

    def __init__(self, net, key: str, season: int = 2027) -> None:
        self.net, self.key, self.season = net, key, season

    def _headers(self) -> dict[str, str]:
        return {"X-APIKEY": self.key}

    def discover(self) -> list[DomesticGame]:
        games: dict[str, DomesticGame] = {}
        for club_id in ACB_CLUBS:
            url = (f"{ACB_API}/seasondata/TeamProfile/team-matches?clubId={club_id}"
                   f"&competitionId={ACB_COMPETITION}&season={acb_edition(self.season)}")  # fmt: skip
            body = self.net.get(
                self.name, "schedule", f"club_{club_id}", url, headers=self._headers()
            )
            for g in parse_acb_matches(body, self.season, club_id):
                games[g.game_id] = g
        return list(games.values())

    def box(self, game: DomesticGame) -> list[PlayerLine]:
        url = f"{ACB_API}/matchdata/Result/boxscores?matchId={game.game_id}"
        body = self.net.get(self.name, "box", game.game_id, url, headers=self._headers(),
                            game_id=game.game_id)  # fmt: skip
        return parse_acb_box(body, game)


# ========================================================================= Israel
IBBA_WS = "https://basket.co.il/ws/ws.asmx"
IBBA_CLUBS = {"10": "TEL", "9": "HTA"}  # TeamUID (stable club id) -> EuroLeague code


def parse_ibba_teams(body: str, season: int) -> dict[str, dict]:
    """team_year_id (a registration, new every season) -> {uid, name}."""
    rows = next(v for v in json.loads(body).values() if isinstance(v, list))
    out = {}
    for t in rows:
        if str(t.get("year_id")) != str(season):
            raise WrongSeason(f"Israel teams list is for {t.get('year_id')}, not {season}")
        out[str(t["team_year_id"])] = {
            "uid": str(t["TeamUID"]),
            "name": htmllib.unescape(t.get("teamEng") or ""),
        }
    return out


# The Israeli schedule has no status field: a score there may be a live one. A game
# counts as final once this long has passed since its tip-off (or, without a
# tip-off time, from the next day); the box score must then pass the checks too.
IBBA_FINAL_AFTER = timedelta(hours=3)


def moment(now: date | datetime) -> datetime:
    """A point in time (UTC); a bare date is the start of that day."""
    if isinstance(now, datetime):
        return now if now.tzinfo else now.replace(tzinfo=timezone.utc)
    return datetime(now.year, now.month, now.day, tzinfo=timezone.utc)


def parse_ibba_games(
    body: str, season: int, teams: dict[str, dict], today: date | datetime
) -> list[DomesticGame]:
    """``today``: now (a datetime), or a date read as its first moment."""
    now = moment(today)
    rows = json.loads(body).get("games", [])
    out = []
    for g in rows:
        if str(g.get("year_id")) != str(season):
            raise WrongSeason(
                f"Israel game {g.get('game_id')} is for {g.get('year_id')}, not {season}"
            )
        day = datetime.strptime(g["game_date_txt"], "%d/%m/%Y").date()
        tip = None
        clock = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", g.get("TimeOfGame") or "")
        if clock:  # otherwise e.g. Hebrew 'not set yet'
            hh, mm = int(clock.group(1)), int(clock.group(2))
            tip = (datetime(day.year, day.month, day.day, hh, mm, tzinfo=ZoneInfo("Asia/Jerusalem"))
                   .astimezone(timezone.utc).isoformat())  # fmt: skip
        h, a = int(num(g.get("score_team1")) or 0), int(num(g.get("score_team2")) or 0)
        if h or a:
            over = (
                (now >= datetime.fromisoformat(tip) + IBBA_FINAL_AFTER) if tip else day < now.date()
            )
            status = FINAL if over else IN_PROGRESS
        else:
            status = SCHEDULED if day >= now.date() else UNKNOWN
        t1, t2 = str(g["team1"]), str(g["team2"])
        uid1, uid2 = teams.get(t1, {}).get("uid"), teams.get(t2, {}).get("uid")
        out.append(DomesticGame(
            provider="ibba", competition="Winner League", season=season, game_id=str(g["game_id"]),
            local_date=day.isoformat(), tipoff_utc=tip, timezone="Asia/Jerusalem", status=status,
            home_id=t1, away_id=t2,
            home_name=htmllib.unescape(g.get("team1_name_eng") or ""),
            away_name=htmllib.unescape(g.get("team2_name_eng") or ""),
            home_club=IBBA_CLUBS.get(uid1 or ""), away_club=IBBA_CLUBS.get(uid2 or ""),
            home_score=h if status == FINAL else None, away_score=a if status == FINAL else None,
            overtime=int(num(g.get("total_ot")) or 0) if status == FINAL else None,
        ))  # fmt: skip
    return out


def parse_ibba_roster(body: str) -> dict[str, str]:
    """registration id -> English name."""
    rows = next((v for v in json.loads(body).values() if isinstance(v, list)), [])
    return {
        str(r["player_id"]): htmllib.unescape(r.get("name_eng") or r.get("name") or "")
        for r in rows
    }


def parse_ibba_box(body: str, game: DomesticGame, names: dict[str, str],
                   teams: dict[str, dict]) -> list[PlayerLine]:  # fmt: skip
    rows = json.loads(body).get("boxscore", [])
    if not rows:
        raise Unfinished(f"Israel game {game.game_id}: empty box score")
    lines = []
    for r in rows:
        if r.get("jersy") in ("_TEAM", "TOTAL"):
            continue
        if str(r.get("year_id")) != str(game.season):
            raise WrongSeason(f"Israel game {game.game_id}: row for {r.get('year_id')}")
        team_id = str(r["team_id"])
        uid = teams.get(team_id, {}).get("uid", "")
        mins = num(r.get("minutes"))
        pid = str(r["player_year_id"])
        lines.append(finish(PlayerLine(
            provider="ibba", competition=game.competition, season=game.season, game_id=game.game_id,
            team_id=team_id, team_name=teams.get(team_id, {}).get("name", ""), club=IBBA_CLUBS.get(uid),
            player_ns="ibba:registration", player_id=pid, name=names.get(pid, ""),
            minutes=mins, minutes_precision="whole", starter=str(r.get("starter")) == "1",
            participation=PLAYED if (mins or 0) > 0 else DNP,
            pts=num(r.get("pts")), fgm2=num(r.get("p21")), fga2=num(r.get("p22")),
            fgm3=num(r.get("p31")), fga3=num(r.get("p32")), ftm=num(r.get("p11")), fta=num(r.get("p12")),
            oreb=num(r.get("offensive_reb")), dreb=num(r.get("defensive_reb")), reb=num(r.get("total_reb")),
            ast=num(r.get("assists")), stl=num(r.get("steals")), tov=num(r.get("tournovers")),
            blk=num(r.get("blocks_for")), blk_against=num(r.get("block_against")),
            pf=num(r.get("fouls_for")), fd=num(r.get("fouls_against")), source_eff=num(r.get("VAL")),
            extra={"team_uid": uid, "jersey": r.get("jersy")},
        )))  # fmt: skip
    return lines


class Israel:
    name = "ibba"

    def __init__(self, net, season: int = 2027, today: date | datetime | None = None) -> None:
        self.net, self.season = net, season
        self.now = moment(today) if today else datetime.now(timezone.utc)
        self.teams: dict[str, dict] = {}
        self.names: dict[str, str] = {}

    def discover(self) -> list[DomesticGame]:
        s = self.season
        body = self.net.get(
            self.name, "teams", f"teams_{s}", f"{IBBA_WS}/Teams?cYear={s}&board_id=5"
        )
        self.teams = parse_ibba_teams(body, s)
        for team_id, t in self.teams.items():
            if t["uid"] in IBBA_CLUBS:
                url = f"{IBBA_WS}/Players?team_id={team_id}&team_uid={t['uid']}&cYear={s}"
                self.names.update(
                    parse_ibba_roster(self.net.get(self.name, "roster", f"team_{team_id}", url))
                )
        url = f"{IBBA_WS}/Games?cYear={s}&board_id=5&board_round=0&team_id=0&team_uid=0&game_id=0"
        body = self.net.get(self.name, "schedule", f"games_{s}", url)
        return parse_ibba_games(body, s, self.teams, self.now)

    def box(self, game: DomesticGame) -> list[PlayerLine]:
        url = f"{IBBA_WS}/Boxscore?game_id={game.game_id}&cYear={self.season}"
        body = self.net.get(self.name, "box", game.game_id, url, game_id=game.game_id)
        return parse_ibba_box(body, game, self.names, self.teams)


# ======================================================================= Lithuania
LKL_SITE = "https://lkl.lt"
LKL_CLUBS = {"3": "ZAL"}
LKL_MONTHS = {"sausio": 1, "vasario": 2, "kovo": 3, "balandžio": 4, "gegužės": 5, "birželio": 6,
              "liepos": 7, "rugpjūčio": 8, "rugsėjo": 9, "spalio": 10, "lapkričio": 11, "gruodžio": 12}  # fmt: skip


def parse_lkl_results(body: str) -> dict[str, list[str]]:
    """championship ('lkl' / 'kmt') -> game ids listed on the results page."""
    out: dict[str, list[str]] = {}
    parts = re.split(r'data-championship="([a-z]+)"', body)
    for i in range(1, len(parts) - 1, 2):
        out.setdefault(parts[i], []).extend(
            dict.fromkeys(re.findall(r"/rungtynes/(\d+)", parts[i + 1]))
        )
    if not out:
        out["lkl"] = list(dict.fromkeys(re.findall(r"/rungtynes/(\d+)", body)))
    return out


def parse_lkl_teams(body: str) -> dict[str, str]:
    """Team name -> LKL team id, from the results page's team filter."""
    out = {}
    for sel in re.finditer(r'<select[^>]*name="team"[^>]*>(.*?)</select>', body, re.S):
        for value, label in re.findall(r'<option value="(\d+)"[^>]*>\s*([^<]+?)\s*<', sel.group(1)):
            out[htmllib.unescape(label)] = value
    return out


def parse_lkl_page(body: str, game_id: str, season: int, team_ids: dict[str, str]) -> DomesticGame:
    m = re.search(r"(\d{4})\s*m\.\s*([^\s\d<]+)\s+(\d{1,2})\s*d\.\s*,?\s*(\d{1,2}:\d{2})?", body)
    if not m:
        raise ValueError(f"LKL game {game_id}: no date on the page")
    month = LKL_MONTHS.get(m.group(2).lower())
    if month is None:
        raise ValueError(f"LKL game {game_id}: unknown month {m.group(2)!r}")
    day = date(int(m.group(1)), month, int(m.group(3)))
    lo, hi = season_bounds(season)
    if not lo <= day <= hi:
        raise WrongSeason(f"LKL game {game_id} is dated {day}, outside {season - 1}-{season}")
    tip = None
    if m.group(4):
        hh, mm = (int(x) for x in m.group(4).split(":"))
        tip = (datetime(day.year, day.month, day.day, hh, mm, tzinfo=ZoneInfo("Europe/Vilnius"))
               .astimezone(timezone.utc).isoformat())  # fmt: skip
    status = re.search(r'game-status="([^"]*)"', body)
    info = re.search(r':teams-info="([^"]+)"', body)
    if info:
        teams = json.loads(htmllib.unescape(info.group(1)))
        home, away = teams.get("home", {}), teams.get("away", {})
        hid, aid, hname, aname = (
            str(home.get("id")),
            str(away.get("id")),
            home.get("name", ""),
            away.get("name", ""),
        )
    else:  # a scheduled game: the teams are in the title
        title = re.search(r"<title>\s*(.*?)\s*-\s*(.*?)\s*-\s*LKL\.LT\s*</title>", body, re.S)
        if not title:
            raise ValueError(f"LKL game {game_id}: no teams on the page")
        hname, aname = (htmllib.unescape(x) for x in title.groups())
        hid, aid = team_ids.get(hname, f"name:{hname}"), team_ids.get(aname, f"name:{aname}")
    finished = status is not None and status.group(1) == "Pasibaigė"
    return DomesticGame(
        provider="lkl", competition="LKL", season=season, game_id=str(game_id),
        local_date=day.isoformat(), tipoff_utc=tip, timezone="Europe/Vilnius",
        status=FINAL if finished else (SCHEDULED if not status else UNKNOWN),
        home_id=hid, away_id=aid, home_name=hname, away_name=aname,
        home_club=LKL_CLUBS.get(hid), away_club=LKL_CLUBS.get(aid),
    )  # fmt: skip


def _value(cell):
    return cell.get("value") if isinstance(cell, dict) else cell


def parse_lkl_box(body: str, game: DomesticGame) -> list[PlayerLine]:
    d = json.loads(body)
    stats = d.get("gameStatistics") or {}
    if not stats or not d.get("boxscore"):
        raise Unfinished(f"LKL game {game.game_id}: no box score")
    lines = []
    for side, team_id, team_name in (("home", game.home_id, game.home_name),
                                     ("away", game.away_id, game.away_name)):  # fmt: skip
        team_stats = stats.get(team_id) or {}
        if side == "home":
            game.home_score = team_stats.get("points", game.home_score)
            game.overtime = max(0, (team_stats.get("seconds_played", 12000) - 12000) // 1500)
        else:
            game.away_score = team_stats.get("points", game.away_score)
        for r in (d["boxscore"].get(side) or {}).get("players", []):
            mins = parse_minutes(_value(r.get("time")))
            fgm2, fga2 = made_attempted(_value(r.get("fg2")))
            fgm3, fga3 = made_attempted(_value(r.get("fg3")))
            ftm, fta = made_attempted(_value(r.get("ft")))
            slug = r.get("slug") or ""
            lines.append(finish(PlayerLine(
                provider="lkl", competition=game.competition, season=game.season, game_id=game.game_id,
                team_id=team_id, team_name=team_name, club=LKL_CLUBS.get(team_id),
                player_ns="lkl:slug", player_id=slug, name=slug.replace("-", " ").title() or _value(r.get("name")),
                minutes=mins, minutes_precision="seconds", starter=r.get("is_starter"),
                participation=PLAYED if (mins or 0) > 0 else DNP,
                pts=num(_value(r.get("points"))), fgm2=fgm2, fga2=fga2, fgm3=fgm3, fga3=fga3, ftm=ftm, fta=fta,
                oreb=num(_value(r.get("offensive_rebounds"))), dreb=num(_value(r.get("defensive_rebounds"))),
                reb=num(_value(r.get("total_rebounds"))), ast=num(_value(r.get("assists"))),
                stl=num(_value(r.get("steals"))), tov=num(_value(r.get("turnovers"))),
                blk=num(_value(r.get("blocks"))), blk_against=num(_value(r.get("blocks_received"))),
                pf=num(_value(r.get("fouls"))), fd=num(_value(r.get("fouls_on"))),
                source_eff=num(_value(r.get("efficiency"))),
                extra={"display_name": _value(r.get("name")), "jersey": _value(r.get("jersey"))},
            )))  # fmt: skip
    return lines


class Lithuania:
    """Games are discovered from the results page and the season's block of
    game ids (sequential within a season since 2018-19): each id's page gives
    its date, status and teams, and is kept, so only new ids, and finished-
    but-not-yet-final games of the EuroLeague club, are read again."""

    name = "lkl"
    WALK_LIMIT = 260  # ids read at most per run
    STOP_AFTER = 3  # consecutive ids outside the season / unreadable end a walk

    def __init__(self, net, store, season: int = 2027, today: date | None = None) -> None:
        self.net, self.store, self.season = net, store, season
        self.today = moment(today).date() if today else datetime.now(timezone.utc).date()

    def _page(self, gid: str, team_ids: dict[str, str], refresh: bool) -> DomesticGame:
        cached = None if refresh else self.store.latest(self.name, "page", gid)
        body = cached[1] if cached else self.net.get(self.name, "page", gid, f"{LKL_SITE}/rungtynes/{gid}",
                                                     game_id=gid, ext="html")  # fmt: skip
        return parse_lkl_page(body, gid, self.season, team_ids)

    def discover(self) -> list[DomesticGame]:
        body = self.net.get(self.name, "results", "latest", f"{LKL_SITE}/rezultatai", ext="html")
        listed = parse_lkl_results(body)
        team_ids = parse_lkl_teams(body)
        cup = set(listed.get("kmt", []))
        ids = sorted({int(i) for ids in listed.values() for i in ids})
        known = {
            int(r["key"])
            for r in self.store.records()
            if r["provider"] == self.name and r["kind"] == "page"
        }
        lo, hi = min(ids + list(known)), max(ids + list(known))
        games: dict[str, DomesticGame] = {}
        budget = [self.WALK_LIMIT]

        def visit(gid: int) -> bool:
            """True when the id is a game of this season."""
            key = str(gid)
            cached = self.store.latest(self.name, "page", key)
            stale = False
            if cached:
                try:
                    g = parse_lkl_page(cached[1], key, self.season, team_ids)
                    # a club game that should be over by now is read again
                    stale = (
                        g.status != FINAL
                        and bool(g.clubs())
                        and (g.local_date or "") <= self.today.isoformat()
                    )
                except ValueError:  # another season (WrongSeason) or no game
                    return False
            if (not cached or stale) and budget[0] <= 0:
                return True
            try:
                if not cached or stale:
                    budget[0] -= 1
                g = self._page(key, team_ids, refresh=stale)
            except (
                ValueError,
                LookupError,
                requests.RequestException,
            ):  # another season, no page, not cached
                return False
            if key in cup:
                g.competition = "KMT"
            games[key] = g
            return True

        # down from the lowest id until the previous season, then up to the highest known
        misses, gid = 0, lo
        while misses < self.STOP_AFTER and gid > 0:
            misses = 0 if visit(gid) else misses + 1
            gid -= 1
        for gid in range(lo + 1, hi + 1):
            visit(gid)
        misses, gid = 0, hi + 1
        while misses < self.STOP_AFTER and budget[0] > 0:
            misses = 0 if visit(gid) else misses + 1
            gid += 1
        return list(games.values())

    def box(self, game: DomesticGame) -> list[PlayerLine]:
        url = f"{LKL_SITE}/api/livestream/boxscore/{game.game_id}"
        body = self.net.get(self.name, "box", game.game_id, url, game_id=game.game_id)
        return parse_lkl_box(body, game)
