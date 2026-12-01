"""domestic-v1: domestic participation, minutes and workload as evidence (opt-in).

Everything here is experimental and provisional. The production model never
reads it.

Evidence snapshot (``build_evidence``): the domestic games of the covered clubs
that tipped off before the cutoff (the round's first tip-off, or an earlier
``as_of``) within ``lookback_days``, each player row matched to a EuroLeague
player through the crosswalk and counted only if he was registered with that
club on that date, and everything that was set aside (unmatched rows, rows
outside a registration, failed, missing or quarantined box scores, games after
the cutoff). Each row keeps when it was retrieved: rows fetched after the
cutoff make the snapshot *retrospective* (a historical download, not something
archived in time). The snapshot also keeps the players' registrations and the
EuroLeague games' official UTC tip-offs, so the signals need nothing else.

Signals per EuroLeague player of a covered club (``signals``):
  participation  doubt_played   listed doubtful (OUT_MAX < P < doubt_threshold)
                                in the round file, yet played domestically
                                within return_window_days
                 doubt_absent   listed doubtful, and absent from (not listed in)
                                the club's latest domestic game
                 healthy_dnp    not listed doubtful, listed but did not play in
                                the club's latest domestic game
                 healthy_absent not listed doubtful, not in the latest domestic
                                game at all
                 healthy_played played in it
  A club's latest domestic game counts only if its box score is known and it
  was played within absence_window_days; a failed or missing box score is never
  read as a zero-minute appearance, and absence means nothing for a player not
  registered on that date or whom an unresolved domestic name could be.
  A player listed out (P <= OUT_MAX) gets no class: the round file's decision
  stands, and a recent domestic game is only reported (``conflicts``).
  role           his minutes in the latest domestic game he played, against
                 the model's EuroLeague minutes
  workload       his domestic minutes within workload_hours before his
                 EuroLeague game's UTC tip-off (None when that is unknown)

Adjustments are fitted only on earlier rounds (``fit``): for each
participation class, the rate at which such players then played in the
EuroLeague (was dressed: in the box score), shrunk towards the reference
P(plays) with prior_n pseudo-players, moves P(plays) by the difference --
separately for deep-bench (< 8 minutes if he plays), fringe (8-15) and rotation
players (15+), because an absence means rest for the one and no place in the
twelve for the other; the role and workload
slopes are ridge regressions of the EuroLeague minutes error. Players without
domestic coverage keep the baseline forecast, and a player with a stated
minutes role (``minutes_expert``) keeps his minutes.

The calibration control (``fit_calibration``) uses no domestic data: the same
shrunk shift per injury category (doubtful, healthy) and role tier. With it as
the reference (``fit(..., calibration=...)``), a class's shift is what domestic
evidence adds beyond category and role.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone

from elfantasy.domestic.collect import COVERED
from elfantasy.domestic.identity import on_roster
from elfantasy.season.inputs import key
from elfantasy.season.model import HEALTHY

EXPERIMENT = "domestic-v1"
CLASSES = ("doubt_played", "doubt_absent", "healthy_played", "healthy_dnp", "healthy_absent")
# Role tiers by the baseline's minutes if he plays: a domestic absence means very
# different things for a rotation player (often rest) and a deep-bench one.
ROTATION_MIN, FRINGE_MIN = 15.0, 8.0
MIN_SCALED_MINUTES = 5.0  # minutes changes only for players expected to play this much
MAX_MINUTES_SCALE = 0.3  # and by at most this share of their minutes
OUT_MAX = 0.02  # listed P(plays) at or below this: ruled out, never moved
MAX_PLAY = 0.99


@dataclass
class DomesticSettings:
    lookback_days: int = 10
    return_window_days: int = 7
    absence_window_days: int = 6
    doubt_threshold: float = 0.9
    prior_n: float = 8.0  # pseudo-players at the baseline rate behind each class rate
    min_class_n: int = 3  # fewer earlier players in a class: no adjustment
    workload_hours: float = 72.0
    ridge: float = 400.0  # minutes^2 of pseudo-variance behind each slope
    max_minutes_shift: float = 6.0
    provisional: bool = True


def _utc(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def game_time(g: dict) -> datetime:
    """A domestic game's tip-off (UTC); without one, the end of its local date."""
    if g.get("tipoff_utc"):
        return _utc(g["tipoff_utc"])
    return datetime.fromisoformat(f"{g['local_date']}T23:59:00+00:00")


def covered_clubs() -> set[str]:
    return {c for clubs in COVERED.values() for c in clubs}


# ------------------------------------------------------------------ evidence
EVIDENCE_SCHEMA = 2  # 2: dated registrations, EuroLeague UTC tip-offs, unsettled identities


def _stints(p: dict) -> list[dict]:
    return p.get("registrations") or [
        {
            "club": p.get("club"),
            "from": p.get("registered_from"),
            "until": p.get("registered_until"),
        }
    ]


def build_evidence(round_no: int, cutoff: datetime, games: list[dict], lines: list[dict],
                   crosswalk: dict, settings: DomesticSettings, *, pool: list[dict],
                   el_tipoffs: dict[str, str]) -> dict:  # fmt: skip
    """Everything the domestic sources said about the covered clubs before the cutoff.

    ``pool``: the EuroLeague players with their registrations (dated stints);
    each matched row counts only if he was registered with that club on that
    date. ``el_tipoffs``: club -> UTC tip-off of its EuroLeague game this round."""
    clubs = covered_clubs()
    start = cutoff - timedelta(days=settings.lookback_days)
    xw = crosswalk.get("players", {})
    by_code = {p["code"]: p for p in pool if p.get("code") and p.get("pos") != "HC"}
    used_games, later, unknown = [], 0, []
    for g in games:
        if not set(c for c in (g.get("home_club"), g.get("away_club")) if c) & clubs:
            continue
        if not g.get("local_date"):
            continue
        t = game_time(g)
        if t >= cutoff:
            later += 1
            continue
        if t < start:
            continue
        if g.get("status") != "final" or g.get("box") != "ok":
            unknown.append({k: g.get(k) for k in ("provider", "game_id", "local_date", "status", "box",
                                                  "home_club", "away_club")})  # fmt: skip
            continue
        used_games.append(g)
    ids = {(g["provider"], g["game_id"]) for g in used_games}
    obs: list[dict] = []
    unmatched: list[dict] = []
    outside: list[dict] = []
    unsettled: set[str] = set()
    for ln in lines:
        if (ln["provider"], ln["game_id"]) not in ids or ln.get("club") not in clubs:
            continue
        entry = xw.get(f"{ln['provider']}:{ln['player_id']}", {})
        row = {k: ln.get(k) for k in ("provider", "game_id", "club", "player_id", "name", "minutes",
                                      "starter", "participation", "local_date", "tipoff_utc", "box_retrieved_at")}  # fmt: skip
        code = entry.get("el_code")
        if not code:
            unmatched.append({**row, "match": entry.get("method", "none")})
            # An ambiguous name may be one of these players: their absence is not known.
            unsettled.update(entry.get("candidate_codes") or [])
            continue
        row.update(el_code=code, el_name=entry.get("el_name"), match=entry.get("method"))
        player = by_code.get(code)
        if player is None or not on_roster(player, ln["club"], ln.get("local_date")):
            outside.append(row)  # not (yet, or no longer) his club's player on that date
            continue
        obs.append(row)
    retro = len(
        [o for o in obs if o.get("box_retrieved_at") and _utc(str(o["box_retrieved_at"])) > cutoff]
    )
    registrations = {
        code: _stints(p) for code, p in sorted(by_code.items())
        if any(s.get("club") in clubs for s in _stints(p))
    }  # fmt: skip
    return {
        "experiment": EXPERIMENT, "schema": EVIDENCE_SCHEMA, "round": round_no, "cutoff": cutoff.isoformat(),
        "built_at": datetime.now(timezone.utc).isoformat(), "settings": asdict(settings),
        "label": "retrospective" if retro else "archived before the cutoff",
        "retrospective_rows": retro, "rows": len(obs),
        "games": [{k: g.get(k) for k in ("provider", "game_id", "local_date", "tipoff_utc", "home_club",
                                          "away_club", "home_name", "away_name", "box_retrieved_at")} for g in used_games],
        "observations": obs,
        "registrations": registrations,
        "el_tipoffs": {c: t for c, t in sorted(el_tipoffs.items()) if c in clubs},
        "unsettled": sorted(unsettled),
        "set_aside": {"games_after_cutoff": later, "games_without_box": unknown, "unmatched_rows": unmatched,
                      "outside_registration": outside},
    }  # fmt: skip


# ------------------------------------------------------------------- signals
def category_of(listed: float | None, settings: DomesticSettings) -> str:
    """The round file's word on him: out (P <= OUT_MAX: a decision the experiment
    never overrides), doubtful (P below doubt_threshold) or healthy (unlisted)."""
    if listed is None:
        return "healthy"
    if listed <= OUT_MAX:
        return "out"
    return "doubtful" if listed < settings.doubt_threshold else "healthy"


def tier_of(base_min: float) -> str:
    return (
        "rotation" if base_min >= ROTATION_MIN else ("fringe" if base_min >= FRINGE_MIN else "deep")
    )


def group_of(listed: float | None, base_min: float, settings: DomesticSettings) -> str:
    """The calibration group: injury category x role tier (no domestic data)."""
    return f"{category_of(listed, settings)}|{tier_of(base_min)}"


def signals(evidence: dict, availability: dict, projection: dict, round_no: int,
            settings: DomesticSettings) -> dict[str, dict]:  # fmt: skip
    """EuroLeague player code -> his domestic signals (covered clubs only)."""
    if evidence.get("schema") != EVIDENCE_SCHEMA:
        raise ValueError(
            f"evidence schema {evidence.get('schema')}, expected {EVIDENCE_SCHEMA}: "
            "rebuild the snapshot (elfantasy experiment domestic snapshot)"
        )
    cutoff = _utc(evidence["cutoff"])
    registrations = evidence["registrations"]
    unsettled = set(evidence.get("unsettled") or [])
    by_club: dict[str, list[dict]] = {}
    for g in evidence["games"]:
        for c in (g.get("home_club"), g.get("away_club")):
            if c:
                by_club.setdefault(c, []).append(g)
    rows: dict[tuple[str, str], list[dict]] = {}
    for o in evidence["observations"]:
        rows.setdefault((o["el_code"], o["club"]), []).append(o)
    out = {}
    r = str(round_no)
    for p in projection["players"]:
        if not p.get("code") or p["club"] not in covered_clubs() or r not in p["proj"]:
            continue
        club_games = sorted(by_club.get(p["club"], []), key=game_time)
        mine = {o["game_id"]: o for o in rows.get((p["code"], p["club"]), [])}
        avail = availability.get(key(p["club"], p["name"]))
        listed = avail[0] if avail is not None else None
        category = category_of(listed, settings)
        latest = club_games[-1] if club_games else None
        recent_latest = latest is not None and cutoff - game_time(latest) <= timedelta(
            days=settings.absence_window_days
        )
        # Absent from a game only means something if he was the club's player that day
        # and no unresolved domestic name could be him.
        stints = registrations.get(p["code"])
        eligible = (
            latest is not None
            and stints is not None
            and on_roster({"registrations": stints}, p["club"], latest["local_date"])
        )
        settled = p["code"] not in unsettled
        played = [
            mine[g["game_id"]]
            for g in club_games
            if mine.get(g["game_id"], {}).get("participation") == "played"
        ]
        recent_play = [o for o in played if cutoff - game_time({"tipoff_utc": o["tipoff_utc"], "local_date": o["local_date"]})
                       <= timedelta(days=settings.return_window_days)]  # fmt: skip
        cls, conflict = None, None
        if category == "out":
            # Listed out: kept out. A recent domestic game is reported, never acted on.
            if recent_play:
                conflict = {"listed": listed, "played_on": recent_play[-1]["local_date"],
                            "minutes": recent_play[-1]["minutes"]}  # fmt: skip
        elif category == "doubtful":
            if recent_play:
                cls = "doubt_played"
            elif (
                latest is not None
                and recent_latest
                and eligible
                and settled
                and latest["game_id"] not in mine
            ):
                cls = "doubt_absent"
        elif latest is not None and recent_latest:
            o = mine.get(latest["game_id"])
            if o is not None:
                cls = "healthy_dnp" if o["participation"] != "played" else "healthy_played"
            elif eligible and settled:
                cls = "healthy_absent"
        el_stamp = evidence["el_tipoffs"].get(p["club"])
        workload = None  # unknown without the EuroLeague game's UTC tip-off
        if el_stamp:
            el_time = _utc(el_stamp)
            workload = sum(o["minutes"] or 0 for o in played
                           if timedelta(0) <= el_time - game_time({"tipoff_utc": o["tipoff_utc"], "local_date": o["local_date"]})
                           <= timedelta(hours=settings.workload_hours))  # fmt: skip
        base_min = p["proj"][r]["min"]
        tier = tier_of(base_min)
        out[p["code"]] = {
            "name": p["name"], "club": p["club"], "class": cls, "tier": tier,
            "key": f"{cls}|{tier}" if cls else None, "listed": listed, "category": category,
            "group": f"{category}|{tier}", "doubtful": category == "doubtful", "conflict": conflict,
            "eligible_latest": eligible, "settled": settled,
            "latest_game": latest["game_id"] if latest else None, "latest_date": latest["local_date"] if latest else None,
            "last_minutes": played[-1]["minutes"] if played else None,
            "last_started": played[-1]["starter"] if played else None,
            "workload_minutes": workload,
            "observations": [mine[g["game_id"]] for g in club_games if g["game_id"] in mine],
            "club_games": [g["game_id"] for g in club_games],
        }  # fmt: skip
    return out


def conflicts(sig: dict) -> list[dict]:
    """Players listed out who played domestically within the return window."""
    return [{"code": c, "name": s["name"], "club": s["club"], **s["conflict"]}
            for c, s in sorted(sig.items()) if s.get("conflict")]  # fmt: skip


# ----------------------------------------------------------------------- fit
@dataclass
class Fit:
    classes: dict[str, dict] = field(default_factory=dict)  # class -> n, rate, base, shift
    role_slope: float = 0.0
    role_n: int = 0
    workload_slope: float = 0.0
    workload_n: int = 0
    relative_to: str = "baseline"  # or "calibration": class shifts on top of it


def _clamp(p: float) -> float:
    return min(max(p, 0.0), MAX_PLAY)


def _shrunk_shift(rows: list[dict], ref, settings: DomesticSettings) -> dict:
    """The class's rate of being dressed against the reference P(plays), shrunk
    towards it with prior_n pseudo-players: sum(dressed - ref) / (n + prior_n)."""
    n = len(rows)
    if n < settings.min_class_n:
        return {"n": n, "shift": 0.0}
    rate = sum(h["dressed"] for h in rows) / n
    base = sum(ref(h) for h in rows) / n
    return {"n": n, "rate": rate, "base": base, "shift": n * (rate - base) / (n + settings.prior_n)}


def fit_calibration(rows: list[dict], settings: DomesticSettings) -> dict[str, dict]:
    """The control without domestic data: per injury category x role tier, how
    often earlier rounds' players were dressed against the baseline's P(plays),
    shrunk the same way. Listed-out players are never moved."""
    out = {}
    for g in sorted({h["group"] for h in rows}):
        grp = [h for h in rows if h["group"] == g]
        if g.startswith("out|"):
            out[g] = {"n": len(grp), "shift": 0.0}
            continue
        out[g] = _shrunk_shift(grp, lambda h: h["base_play"], settings)
    return out


def calibrated(h: dict, calibration: dict[str, dict] | None) -> float:
    if not calibration:
        return h["base_play"]
    return _clamp(h["base_play"] + calibration.get(h["group"], {}).get("shift", 0.0))


def fit(history: list[dict], settings: DomesticSettings,
        calibration: dict[str, dict] | None = None) -> Fit:  # fmt: skip
    """From earlier rounds' rows: {class, group, base_play, dressed, played, base_min,
    actual_min, last_minutes, workload_minutes, locked}. With ``calibration``, each
    class's shift is measured against the calibrated P(plays): what domestic
    evidence adds on top of injury category and role."""
    out = Fit(relative_to="calibration" if calibration else "baseline")
    for cls in sorted({h["class"] for h in history if h["class"]}):
        rows = [h for h in history if h["class"] == cls]
        out.classes[cls] = _shrunk_shift(rows, lambda h: calibrated(h, calibration), settings)
    played = [h for h in history if h["played"] and not h["locked"] and h["base_min"] > 0]
    role = [(h["last_minutes"] - h["base_min"], h["actual_min"] - h["base_min"]) for h in played
            if h["last_minutes"] is not None]  # fmt: skip
    if role:
        out.role_slope = sum(x * y for x, y in role) / (
            sum(x * x for x, _ in role) + settings.ridge
        )
        out.role_n = len(role)
    work = [
        (h["workload_minutes"], h["actual_min"] - h["base_min"])
        for h in played
        if h["workload_minutes"]
    ]
    if work:
        out.workload_slope = sum(x * y for x, y in work) / (
            sum(x * x for x, _ in work) + settings.ridge
        )
        out.workload_n = len(work)
    return out


# --------------------------------------------------------------------- apply
def shifted_availability(availability: dict, projection: dict, round_no: int, *,
                         settings: DomesticSettings | None = None, calibration: dict[str, dict] | None = None,
                         the_fit: Fit | None = None, sig: dict | None = None,
                         clubs: set[str] | None = None) -> tuple[dict, list[dict]]:  # fmt: skip
    """The round's availability with P(plays) moved by the calibration group's
    shift and/or the domestic class's (players of ``clubs``); and the
    explanation of every change. A player listed out (P <= OUT_MAX), or whom the
    model already gives no chance, is never moved."""
    settings = settings or DomesticSettings()
    sig = sig or {}
    out, changes = dict(availability), []
    r = str(round_no)
    for p in projection["players"]:
        code, q = p.get("code"), p["proj"].get(r)
        if not code or not q or (clubs is not None and p["club"] not in clubs):
            continue
        k = key(p["club"], p["name"])
        listed_row = availability.get(k)
        listed = listed_row[0] if listed_row is not None else None
        if (listed is not None and listed <= OUT_MAX) or q["play"] <= OUT_MAX:
            continue
        s = sig.get(code, {})
        group = group_of(listed, q["min"], settings)
        s_cal = calibration.get(group, {}).get("shift", 0.0) if calibration else 0.0
        s_dom = (
            the_fit.classes.get(s["key"], {}).get("shift", 0.0) if the_fit and s.get("key") else 0.0
        )
        if abs(s_cal + s_dom) < 1e-9:
            continue
        row = list(listed_row if listed_row is not None else (HEALTHY, HEALTHY, HEALTHY))
        row[0] = _clamp(row[0] + s_cal + s_dom)
        out[k] = tuple(row)
        changes.append({"player": p["name"], "code": code, "club": p["club"], "class": s.get("class"),
                        "group": group, "p_before": q["play"], "listed_before": listed, "p_input": row[0],
                        "shift_calibration": s_cal, "shift_domestic": s_dom, "shift": s_cal + s_dom,
                        "evidence": s.get("observations", [])[-3:]})  # fmt: skip
    return out, changes


def patched_availability(availability: dict, projection: dict, sig: dict, the_fit: Fit,
                         round_no: int) -> tuple[dict, list[dict]]:  # fmt: skip
    """The domestic classes' shifts alone (relative to the baseline)."""
    return shifted_availability(availability, projection, round_no, the_fit=the_fit, sig=sig,
                                clubs=covered_clubs())  # fmt: skip


def adjust_minutes(projection: dict, sig: dict, the_fit: Fit, round_no: int, *, role: bool, workload: bool,
                   settings: DomesticSettings, locked: set[str]) -> list[dict]:  # fmt: skip
    """Scale covered players' minutes (and with them the expected score) by the
    fitted role and workload slopes; returns the explanation."""
    changes = []
    r = str(round_no)
    for p in projection["players"]:
        s = sig.get(p.get("code"))
        q = p["proj"].get(r)
        # A player with almost no minutes has no score to scale: 2 minutes -> 6 would triple it.
        if not s or not q or q["min"] < MIN_SCALED_MINUTES or p["code"] in locked:
            continue
        delta = 0.0
        if role and s["last_minutes"] is not None:
            delta += the_fit.role_slope * (s["last_minutes"] - q["min"])
        if workload and s["workload_minutes"]:
            delta += the_fit.workload_slope * s["workload_minutes"]
        cap = min(settings.max_minutes_shift, MAX_MINUTES_SCALE * q["min"])
        delta = max(-cap, min(cap, delta))
        if abs(delta) < 0.05:
            continue
        new_min = max(q["min"] + delta, 0.0)
        scale = new_min / q["min"]
        changes.append({"player": p["name"], "code": p["code"], "minutes_before": q["min"], "minutes_after": new_min,
                        "ev_before": q["ev"], "ev_after": q["ev"] * scale, "last_minutes": s["last_minutes"],
                        "workload_minutes": s["workload_minutes"]})  # fmt: skip
        p["proj"][r] = {
            **q,
            "min": new_min,
            "ev": q["ev"] * scale,
            "if_plays": q["if_plays"] * scale,
        }
    return changes


def history_rows(sig: dict, projection: dict, round_no: int, actual_min: dict[str, float],
                 dressed: set[str], locked: set[str]) -> list[dict]:  # fmt: skip
    """This round's rows for later fits: signals with what happened. ``dressed``:
    in the EuroLeague box score at all (0 minutes = a coach's decision), the
    event the model's P(plays) stands for."""
    r = str(round_no)
    by = {p.get("code"): p for p in projection["players"]}
    out = []
    for code, s in sig.items():
        q = by.get(code, {}).get("proj", {}).get(r)
        if not q:
            continue
        m = actual_min.get(code, 0.0)
        out.append({"code": code, "round": round_no, "club": s["club"], "class": s.get("key"),
                    "group": s["group"], "base_play": q["play"], "played": m > 0, "dressed": code in dressed,
                    "base_min": q["min"], "actual_min": m, "last_minutes": s["last_minutes"],
                    "workload_minutes": s["workload_minutes"], "locked": code in locked})  # fmt: skip
    return out


def calibration_rows(projection: dict, availability: dict, round_no: int, dressed: set[str],
                     settings: DomesticSettings) -> list[dict]:  # fmt: skip
    """Every player's calibration group and outcome (all clubs, no domestic data)."""
    r = str(round_no)
    out = []
    for p in projection["players"]:
        q = p["proj"].get(r)
        if not p.get("code") or not q:
            continue
        row = availability.get(key(p["club"], p["name"]))
        out.append({"code": p["code"], "round": round_no, "club": p["club"],
                    "group": group_of(row[0] if row is not None else None, q["min"], settings),
                    "base_play": q["play"], "dressed": p["code"] in dressed})  # fmt: skip
    return out


def with_availability(round_inputs, availability: dict):
    return replace(round_inputs, availability=availability)


def score_rows(
    projection: dict,
    round_no: int,
    actual_fp: dict[str, float],
    actual_min: dict[str, float],
    dressed: set[str],
) -> list[dict]:
    r = str(round_no)
    out = []
    for p in projection["players"]:
        q = p["proj"].get(r)
        if not p.get("code") or not q:
            continue
        out.append({"code": p["code"], "club": p["club"], "play": q["play"], "min": q["min"], "ev": q["ev"],
                    "actual": actual_fp.get(p["code"], 0.0), "actual_min": actual_min.get(p["code"], 0.0),
                    "dressed": p["code"] in dressed})  # fmt: skip
    return out


def metrics(rows: list[dict], keep=None, top_k: int = 40) -> dict:
    """Brier score of P(plays) against being dressed (in the box score) -- and,
    for reference, against getting minutes --, RMSE of expected minutes and of
    fantasy points, rank correlation and top-k on the rows (``keep``: a filter)."""
    from scipy.stats import spearmanr

    rows = [x for x in rows if keep is None or keep(x)]
    if not rows:
        return {"n": 0}
    brier = sum((x["play"] - x["dressed"]) ** 2 for x in rows) / len(rows)
    brier_minutes = sum((x["play"] - (x["actual_min"] > 0)) ** 2 for x in rows) / len(rows)
    mins = math.sqrt(sum((x["play"] * x["min"] - x["actual_min"]) ** 2 for x in rows) / len(rows))
    fp = math.sqrt(sum((x["ev"] - x["actual"]) ** 2 for x in rows) / len(rows))
    rho = (
        float(spearmanr([x["ev"] for x in rows], [x["actual"] for x in rows])[0])
        if len(rows) > 2
        else float("nan")
    )
    top = sorted(rows, key=lambda x: -x["ev"])[:top_k]
    return {"n": len(rows), "brier": brier, "brier_minutes": brier_minutes, "minutes_rmse": mins,
            "fp_rmse": fp, "rho": rho,
            "top": sum(x["actual"] for x in top) / len(top)}  # fmt: skip
