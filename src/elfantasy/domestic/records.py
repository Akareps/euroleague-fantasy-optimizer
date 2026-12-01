"""Normalised domestic records, parsing helpers and checks.

A player line keeps the provider's own ids and names. Its efficiency stays the
provider's (``source_eff``); ``pir`` is reconstructed with the EuroLeague
formula only when every component is present, else it is None and
``pir_complete`` False: a missing component is never taken as zero.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field

PARSER_VERSION = "domestic-1"

# Game status (IN_PROGRESS: a score, but not yet known to be the final one)
FINAL, SCHEDULED, POSTPONED, UNKNOWN = "final", "scheduled", "postponed", "unknown"
IN_PROGRESS = "in_progress"
# Player participation in a game whose box score is known
PLAYED, DNP = "played", "dnp"  # listed: minutes > 0, or listed with no minutes
# Collection outcomes (source status). INVALID: a box score that fails the checks
# (``validate``) is quarantined -- its raw response kept, its rows never used.
OK, EMPTY, UNFINISHED, UNSUPPORTED, FAILED, WRONG_SEASON, INVALID = (
    "ok", "empty", "unfinished", "unsupported", "failed", "wrong_season", "invalid",
)  # fmt: skip

COMPONENTS = ("pts", "reb", "ast", "stl", "blk", "fd", "fgm2", "fga2", "fgm3", "fga3",
              "ftm", "fta", "tov", "blk_against", "pf")  # fmt: skip


@dataclass
class DomesticGame:
    provider: str
    competition: str
    season: int  # END year: 2027 = 2026-27
    game_id: str
    local_date: str | None  # YYYY-MM-DD in the venue's time zone
    tipoff_utc: str | None  # ISO, when the source gives it
    timezone: str
    status: str
    home_id: str
    away_id: str
    home_name: str
    away_name: str
    home_club: str | None = None  # EuroLeague club code, where the team is one
    away_club: str | None = None
    home_score: int | None = None
    away_score: int | None = None
    overtime: int | None = None
    source_url: str = ""

    def clubs(self) -> list[str]:
        return [c for c in (self.home_club, self.away_club) if c]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PlayerLine:
    provider: str
    competition: str
    season: int
    game_id: str
    team_id: str
    team_name: str
    club: str | None  # EuroLeague club code of the team, if it is one
    player_ns: str  # namespace of player_id: "acb:licence", "ibba:registration", "lkl:slug"
    player_id: str
    name: str
    minutes: float | None
    minutes_precision: str  # "seconds" or "whole"
    starter: bool | None
    participation: str
    pts: float | None = None
    fgm2: float | None = None
    fga2: float | None = None
    fgm3: float | None = None
    fga3: float | None = None
    ftm: float | None = None
    fta: float | None = None
    oreb: float | None = None
    dreb: float | None = None
    reb: float | None = None
    ast: float | None = None
    stl: float | None = None
    tov: float | None = None
    blk: float | None = None
    blk_against: float | None = None
    pf: float | None = None
    fd: float | None = None
    source_eff: float | None = None
    pir: float | None = None
    pir_complete: bool = False
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def parse_minutes(value) -> float | None:
    """'12:30' -> 12.5 (minutes:seconds), '23' or 23 -> 23.0, '' or None -> None."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    s = str(value).strip()
    if not s:
        return None
    m = re.fullmatch(r"(\d+):(\d{1,2})", s)
    if m:
        return int(m.group(1)) + int(m.group(2)) / 60
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return None


def num(value) -> float | None:
    """A number from the feed's int, float or string; None when absent or unreadable."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip().replace(",", "."))
    except ValueError:
        return None


def made_attempted(value) -> tuple[float | None, float | None]:
    """'2/5' -> (2, 5)."""
    m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", str(value or ""))
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


def reconstruct_pir(line: PlayerLine) -> tuple[float | None, bool]:
    """EuroLeague PIR from the line's components: (pir, complete). Only a line
    with every component gets a value."""
    vals = {k: getattr(line, k) for k in COMPONENTS}
    if any(v is None for v in vals.values()):
        return None, False
    v = vals
    pir = (v["pts"] + v["reb"] + v["ast"] + v["stl"] + v["blk"] + v["fd"]
           - (v["fga2"] - v["fgm2"]) - (v["fga3"] - v["fgm3"]) - (v["fta"] - v["ftm"])
           - v["tov"] - v["blk_against"] - v["pf"])  # fmt: skip
    return pir, True


def finish(line: PlayerLine) -> PlayerLine:
    line.pir, line.pir_complete = reconstruct_pir(line)
    return line


def validate(game: DomesticGame, lines: list[PlayerLine]) -> list[str]:
    """Problems with a finished game's player lines (an empty list when none)."""
    issues = []
    keys = [(ln.team_id, ln.player_id) for ln in lines]
    if len(keys) != len(set(keys)):
        issues.append("duplicate player rows")
    by_team: dict[str, list[PlayerLine]] = {}
    for ln in lines:
        by_team.setdefault(ln.team_id, []).append(ln)
    for team_id, score in ((game.home_id, game.home_score), (game.away_id, game.away_score)):
        rows = by_team.get(team_id, [])
        if not rows:
            issues.append(f"no player rows for team {team_id}")
            continue
        pts = [ln.pts for ln in rows if ln.pts is not None]
        if score is not None and len(pts) == len(rows) and abs(sum(pts) - score) > 0.5:
            issues.append(f"team {team_id}: player points {sum(pts):.0f} != final score {score}")
        mins = [ln.minutes for ln in rows if ln.minutes is not None]
        if mins:
            expected = 200 + 25 * (game.overtime or 0)
            slack = 3 + (len(rows) if rows[0].minutes_precision == "whole" else 0)
            if abs(sum(mins) - expected) > slack:
                issues.append(
                    f"team {team_id}: player minutes {sum(mins):.1f}, expected about {expected}"
                )
        for ln in rows:
            f2, f3, ft, pts_ = ln.fgm2, ln.fgm3, ln.ftm, ln.pts
            if (f2 is not None and f3 is not None and ft is not None and pts_ is not None
                    and abs(2 * f2 + 3 * f3 + ft - pts_) > 0.5):  # fmt: skip
                issues.append(f"{ln.name}: shooting does not add up to {ln.pts:.0f} points")
            for made, att in ((ln.fgm2, ln.fga2), (ln.fgm3, ln.fga3), (ln.ftm, ln.fta)):
                if made is not None and att is not None and made > att:
                    issues.append(f"{ln.name}: more makes than attempts")
    return issues
