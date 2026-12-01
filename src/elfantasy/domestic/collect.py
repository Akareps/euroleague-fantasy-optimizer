"""Incremental, idempotent collection and the normalised tables.

``collect`` asks each provider for its season schedule (EuroLeague clubs'
games), then fetches the box score of every finished game it has not kept
yet, plus those finished within ``refresh_days`` (corrections), and records
an outcome for every attempt. A provider that fails does not stop the others.

``build_tables`` rebuilds the normalised tables from the cache alone, so a
rerun with nothing new produces identical tables:

    domestic/tables/games.jsonl          one row per game of a covered club
    domestic/tables/player_lines.jsonl   one row per player and game (both teams)
    domestic/tables/coverage.json        per provider and EuroLeague club
    domestic/tables/quarantined_lines.jsonl  rows of box scores that failed the checks

A box score that fails the checks (``records.validate``: points not adding up to
the score, minutes far from the game's length, a team without rows, duplicate
rows...) is quarantined: its outcome is ``invalid``, its game's ``box`` is
``invalid`` and its rows stay out of ``player_lines``, so nothing downstream
reads them; the raw response is kept, and a later corrected one is fetched
again on the next run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

from elfantasy.domestic.providers import ACB, Israel, Lithuania, Unfinished, WrongSeason, moment
from elfantasy.domestic.records import (
    EMPTY,
    FAILED,
    FINAL,
    INVALID,
    OK,
    UNFINISHED,
    UNSUPPORTED,
    WRONG_SEASON,
    DomesticGame,
    validate,
)
from elfantasy.domestic.store import Missing, ResponseStore, now

HOSTS = {"api2.acb.com": 2.0, "basket.co.il": 2.0, "lkl.lt": 2.0}
COVERED = {"acb": ("BAR", "BAS", "MAD", "PAM"), "ibba": ("TEL", "HTA"), "lkl": ("ZAL",)}


class Net:
    """Fetch (paced, retried) and cache with provenance; offline, read the cache."""

    def __init__(
        self, store: ResponseStore, season: int, fetch=None, offline: bool = False
    ) -> None:
        self.store, self.season, self.fetch, self.offline = store, season, fetch, offline

    def get(self, provider: str, kind: str, key: str, url: str, headers=None,
            game_id: str | None = None, ext: str = "json") -> str:  # fmt: skip
        if self.offline:
            cached = self.store.latest(provider, kind, key)
            if cached is None:
                raise Missing(f"{provider} {kind} {key} not in the cache")
            return cached[1]
        body = self.fetch.get(url, **(headers or {}))
        self.store.save(
            provider, kind, key, url, body, season=self.season, game_id=game_id, ext=ext
        )
        return body


@dataclass
class ProviderReport:
    provider: str
    games: int = 0
    finals: int = 0
    fetched: int = 0
    outcomes: dict[str, int] = field(default_factory=dict)
    error: str | None = None


def _providers(
    net: Net, store: ResponseStore, season: int, acb_key: str | None, today: datetime
) -> list:
    out = [Israel(net, season, today), Lithuania(net, store, season, today)]
    if acb_key:
        out.insert(0, ACB(net, acb_key, season))
    return out


def collect(store: ResponseStore, season: int, acb_key: str | None, *, fetch, only=None,
            refresh_days: int = 3, today: date | None = None, log=print) -> list[ProviderReport]:  # fmt: skip
    at = moment(today) if today else datetime.now(timezone.utc)
    today = at.date()
    net = Net(store, season, fetch=fetch)
    reports = []
    if acb_key is None and (not only or "acb" in only):
        store.status(
            "acb", "schedule", "all", UNSUPPORTED, "no ACB website key in the private folder"
        )
        reports.append(ProviderReport("acb", error="no ACB key: Spain skipped"))
    last = store.last_status()
    for prov in _providers(net, store, season, acb_key, at):
        if only and prov.name not in only:
            continue
        rep = ProviderReport(prov.name)
        reports.append(rep)
        try:
            games = [g for g in prov.discover() if g.clubs()]
        except (requests.RequestException, ValueError, KeyError, StopIteration) as exc:
            rep.error = f"{type(exc).__name__}: {str(exc)[:160]}"
            store.status(prov.name, "schedule", "all", WRONG_SEASON if isinstance(exc, WrongSeason) else FAILED,
                         rep.error)  # fmt: skip
            log(f"{prov.name}: schedule failed ({rep.error})")
            continue
        store.status(prov.name, "schedule", "all", OK, f"{len(games)} games of EuroLeague clubs")
        rep.games = len(games)
        recent = (today - timedelta(days=refresh_days)).isoformat()
        for g in sorted(games, key=lambda g: g.local_date or ""):
            if g.status != FINAL:
                if (g.local_date or "9999") < today.isoformat():
                    store.status(
                        prov.name,
                        "box",
                        g.game_id,
                        UNFINISHED,
                        f"status {g.status} on {g.local_date}",
                    )
                continue
            rep.finals += 1
            kept = store.latest(prov.name, "box", g.game_id) is not None
            ok_before = last.get((prov.name, "box", g.game_id), {}).get("outcome") == OK
            if kept and ok_before and (g.local_date or "") < recent:
                continue  # settled: not downloaded again
            outcome, detail = _fetch_box(prov, g)
            rep.fetched += 1
            rep.outcomes[outcome] = rep.outcomes.get(outcome, 0) + 1
            store.status(prov.name, "box", g.game_id, outcome, detail)
        log(
            f"{prov.name}: {rep.games} club games, {rep.finals} final, {rep.fetched} box scores fetched {rep.outcomes}"
        )
    return reports


def _fetch_box(prov, g: DomesticGame) -> tuple[str, str]:
    try:
        lines = prov.box(g)
    except Unfinished as exc:
        return UNFINISHED, str(exc)
    except WrongSeason as exc:
        return WRONG_SEASON, str(exc)
    except requests.HTTPError as exc:
        code = exc.response.status_code if exc.response is not None else None
        return FAILED, f"HTTP {code}"
    except (requests.RequestException, ValueError, KeyError) as exc:
        return FAILED, f"{type(exc).__name__}: {str(exc)[:160]}"
    if not lines:
        return EMPTY, "no player rows"
    issues = validate(g, lines)
    if issues:
        return INVALID, f"{len(lines)} player rows, quarantined: {'; '.join(issues)[:200]}"
    return OK, f"{len(lines)} player rows"


def build_tables(
    store: ResponseStore, season: int, acb_key: str | None, today: date | None = None
) -> dict:
    """Rebuild the normalised tables from the cache only (no requests)."""
    at = moment(today) if today else datetime.now(timezone.utc)
    net = Net(store, season, offline=True)
    games_out, lines_out, quarantined = [], [], []
    index = {(r["provider"], r["kind"], r["key"]): r for r in store.records() if r.get("path")}
    coverage: dict = {"built_at": now(), "providers": {}, "clubs": {}}
    for prov in _providers(net, store, season, acb_key or "offline", at):
        try:
            games = [g for g in prov.discover() if g.clubs()]
        except (Missing, ValueError, KeyError, StopIteration) as exc:
            coverage["providers"][prov.name] = {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}
            continue
        n_box = n_lines = n_invalid = 0
        for g in sorted(games, key=lambda g: (g.local_date or "", g.game_id)):
            row = g.to_dict()
            rec = index.get((prov.name, "box", g.game_id))
            row["box"] = "missing"
            if g.status == FINAL and rec:
                try:
                    lines = prov.box(g)
                except (Unfinished, WrongSeason, Missing, ValueError, KeyError) as exc:
                    row["box"], row["box_error"] = (
                        "unusable",
                        f"{type(exc).__name__}: {str(exc)[:160]}",
                    )
                    lines = []
                if lines:
                    issues = validate(g, lines)
                    row.update(box="invalid" if issues else "ok", issues=issues,
                               box_retrieved_at=rec["retrieved_at"], box_sha256=rec["sha256"],
                               box_revision=rec.get("revision", 1), home_score=g.home_score,
                               away_score=g.away_score, overtime=g.overtime)  # fmt: skip
                    n_box += not issues
                    n_invalid += bool(issues)
                    for ln in lines:
                        d = ln.to_dict()
                        d.update(local_date=g.local_date, tipoff_utc=g.tipoff_utc,
                                 box_retrieved_at=rec["retrieved_at"], box_sha256=rec["sha256"])  # fmt: skip
                        if issues:
                            quarantined.append(d)
                        else:
                            lines_out.append(d)
                            n_lines += 1
            games_out.append(row)
            for club in g.clubs():
                c = coverage["clubs"].setdefault(
                    club, {"provider": prov.name, "games": 0, "final": 0, "boxes": 0}
                )
                c["games"] += 1
                c["final"] += g.status == FINAL
                c["boxes"] += row["box"] == "ok"
        coverage["providers"][prov.name] = {
            "games": len(games),
            "boxes": n_box,
            "quarantined_boxes": n_invalid,
            "player_rows": n_lines,
        }
    out = store.root / "tables"
    out.mkdir(parents=True, exist_ok=True)
    _write_lines(out / "games.jsonl", games_out)
    _write_lines(out / "player_lines.jsonl", lines_out)
    _write_lines(out / "quarantined_lines.jsonl", quarantined)
    (out / "coverage.json").write_text(
        json.dumps(coverage, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return coverage


def _write_lines(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


def read_table(root: Path, name: str) -> list[dict]:
    path = Path(root) / "tables" / f"{name}.jsonl"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
