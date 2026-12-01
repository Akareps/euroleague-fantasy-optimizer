"""`elfantasy domestic ...`: collect, refresh, status and match domestic player data."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import typer
from rich.table import Table

from elfantasy import report
from elfantasy.domestic.collect import COVERED, HOSTS, build_tables, collect, read_table
from elfantasy.domestic.identity import (
    build_crosswalk,
    load_overrides,
    read_crosswalk,
    write_crosswalk,
)
from elfantasy.domestic.store import ResponseStore
from elfantasy.season.cli import ConfigOpt, SeasonDirOpt, _context

app = typer.Typer(
    no_args_is_help=True, help="Domestic-league player data (Spain, Israel, Lithuania)."
)
OnlyOpt = typer.Option(None, "--only", help="Providers to run: acb, ibba, lkl (repeatable).")


def plain(text: str) -> str:
    """Console-safe text: accents dropped, other scripts replaced (a log line must
    never stop a collection on a console that cannot show Hebrew or Lithuanian)."""
    import unicodedata

    s = "".join(c for c in unicodedata.normalize("NFKD", str(text)) if not unicodedata.combining(c))
    return s.encode("ascii", "replace").decode("ascii")


def _say(message: str) -> None:
    report.console.print(plain(message), markup=False, highlight=False)


def season_end(code: str) -> int:
    """'E2026' -> 2027 (seasons are named by their END year here)."""
    return int(code[-4:]) + 1


def _setup(season_dir, config):
    _, season, data = _context(season_dir, config)
    key_path = season.root / "private" / "acb.key"
    key = key_path.read_text(encoding="utf-8").strip() if key_path.is_file() else None
    return season, data, ResponseStore(data.root / "domestic"), key


def _match(season, data, store) -> dict:
    pool = json.loads((data.prior_dir / "joined.json").read_text(encoding="utf-8"))
    overrides = load_overrides(season.root / "domestic_crosswalk.yaml")
    cw = build_crosswalk(read_table(store.root, "player_lines"), pool, overrides)
    write_crosswalk(store.root, cw)
    return cw


def _run(only, refresh_days, season_dir, config) -> None:
    from elfantasy.season.archive import Fetcher

    season, data, store, key = _setup(season_dir, config)
    end = season_end(season.code)
    collect(store, end, key, fetch=Fetcher(interval=2.0, slow=HOSTS), only=only,
            refresh_days=refresh_days, log=_say)  # fmt: skip
    coverage = build_tables(store, end, key)
    cw = _match(season, data, store)
    _show(store, coverage, cw)


@app.command("collect")
def collect_cmd(
    only: list[str] = OnlyOpt,
    refresh_days: int = typer.Option(
        3, "--refresh-days", help="Re-read finals of the last N days."
    ),
    season_dir: Path = SeasonDirOpt,
    config: Path = ConfigOpt,
) -> None:
    """Schedules, then the box scores of finished games of EuroLeague clubs not kept yet."""
    _run(only, refresh_days, season_dir, config)


@app.command()
def refresh(
    days: int = typer.Option(10, "--days", help="Re-read every final of the last N days."),
    only: list[str] = OnlyOpt,
    season_dir: Path = SeasonDirOpt,
    config: Path = ConfigOpt,
) -> None:
    """Recheck recent finals for corrections (a changed box score keeps both revisions)."""
    _run(only, days, season_dir, config)


@app.command()
def match(season_dir: Path = SeasonDirOpt, config: Path = ConfigOpt) -> None:
    """Rebuild the crosswalk from the tables and the reviewed overrides (no requests)."""
    season, data, store, key = _setup(season_dir, config)
    coverage = build_tables(store, season_end(season.code), key)
    _show(store, coverage, _match(season, data, store))


@app.command()
def status(season_dir: Path = SeasonDirOpt, config: Path = ConfigOpt) -> None:
    """What is covered, collected, failed or unresolved (no requests)."""
    _, _, store, _ = _setup(season_dir, config)
    path = store.root / "tables" / "coverage.json"
    coverage = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.is_file()
        else {"providers": {}, "clubs": {}}
    )
    _show(store, coverage, read_crosswalk(store.root))


def _show(store: ResponseStore, coverage: dict, cw: dict) -> None:
    last = store.last_status()
    table = Table(title="Domestic coverage", header_style="bold")
    for col in (
        "Provider",
        "Club",
        "Games",
        "Final",
        "Box scores",
        "Last box outcomes",
        "Players matched / unresolved",
    ):
        table.add_column(col)
    for provider, clubs in COVERED.items():
        outcomes = Counter(
            v["outcome"] for (p, k, _), v in last.items() if p == provider and k == "box"
        )
        sched = last.get((provider, "schedule", "all"), {}).get("outcome", "never run")
        prov = coverage.get("providers", {}).get(provider, {})
        for club in clubs:
            c = coverage.get("clubs", {}).get(club, {})
            players = [
                e
                for e in cw.get("players", {}).values()
                if e["provider"] == provider and e["club"] == club
            ]
            matched = sum(1 for e in players if e.get("el_code"))
            table.add_row(provider, club, str(c.get("games", 0)), str(c.get("final", 0)), str(c.get("boxes", 0)),
                          f"schedule {sched}; " + ", ".join(f"{k} {v}" for k, v in sorted(outcomes.items()))
                          + (f"; {plain(prov['error'])}" if prov.get("error") else ""),
                          f"{matched} / {len(players) - matched}")  # fmt: skip
    report.console.print(table)
    issues = [r for r in read_table(store.root, "games") if r.get("issues")]
    if issues:
        report.console.print(f"[yellow]{len(issues)} box scores quarantined (failed the checks; rows unused)[/]: "
                             + plain("; ".join(f"{r['provider']} {r['game_id']}: {r['issues'][0]}" for r in issues[:5])))  # fmt: skip
    unresolved = [e for e in cw.get("unresolved", []) if e.get("method") == "ambiguous"]
    if unresolved:
        report.console.print("[yellow]Ambiguous (add to domestic_crosswalk.yaml)[/]: " + "; ".join(
            plain(f"{e['provider']}:{e['player_id']} {e['names'][:1]} ({e['club']}) -> {e.get('candidates')}")
            for e in unresolved[:10]))  # fmt: skip
    report.console.print(
        "[dim]Not covered: every other EuroLeague club (no verified free source yet).[/]"
    )
