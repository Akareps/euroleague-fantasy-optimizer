"""`elfantasy experiment domestic ...`: the domestic-v1 experiment (separate outputs).

snapshot   the domestic evidence for a round, as of a cutoff (saved)
project    a round's forecast with the evidence (an explicit snapshot is required)
backtest   every finished round in order, fitted on earlier rounds only, against
           the baseline, the no-domestic calibration control, OddsPapi and
           OddsPapi + domestic on identical rows (retrospective)
forecast   the forward test's forecasts for a round, saved before its first
           tip-off with their fits, versions and input hashes
forward    the saved forecasts scored unchanged, and the spec's decision rule
           (``experiments/domestic-v1/forward_spec.yaml``)
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import typer
import yaml
from rich.table import Table

from elfantasy import report
from elfantasy.config import REPO_ROOT
from elfantasy.domestic.collect import read_table
from elfantasy.domestic.identity import read_crosswalk
from elfantasy.experiments.domestic import (
    EXPERIMENT,
    DomesticSettings,
    Fit,
    adjust_minutes,
    build_evidence,
    calibration_rows,
    conflicts,
    covered_clubs,
    fit,
    fit_calibration,
    history_rows,
    metrics,
    score_rows,
    shifted_availability,
    signals,
    with_availability,
)
from elfantasy.experiments.domestic_forward import (
    FORECAST_VARIANTS,
    candidate_changes,
    code_version,
    compact,
    decide,
    decision_rounds,
    flat_rows,
    input_hashes,
    load_spec,
    paired_difference,
    pick_forecast,
    round_metrics,
    save_forecast,
    score_forecast,
    sha256_file,
)
from elfantasy.season.cli import ConfigOpt, RoundOpt, SeasonDirOpt, _context, _fail
from elfantasy.season.data import SeasonDataError
from elfantasy.season.inputs import key
from elfantasy.season.model import SeasonModel, save_projection

app = typer.Typer(
    no_args_is_help=True, help="domestic-v1: domestic participation, minutes and workload."
)
SettingsOpt = typer.Option(
    None, "--settings", help="Experiment YAML (default experiments/domestic-v1/)."
)
AsOfOpt = typer.Option(
    None, "--as-of", help="UTC cutoff (ISO); capped at the round's first tip-off."
)
MINUTES_VARIANTS = (
    "participation+role",
    "participation+workload",
    "participation+role+workload",
)
VARIANTS = ("participation", *MINUTES_VARIANTS, "calibration", "calibration+participation")
EvidenceOpt = typer.Option(None, "--evidence", help="Snapshot from `snapshot` (required).")
VariantOpt = typer.Option("participation", "--variant", help=f"One of: {', '.join(VARIANTS)}.")
# Paired comparisons on the covered clubs' rows: (reference, candidate).
PAIRS = (
    ("baseline", "participation"),
    ("baseline", "calibration"),
    ("calibration", "calibration+participation"),
)


def _settings(path) -> DomesticSettings:
    default = REPO_ROOT / "experiments" / EXPERIMENT / "experiment.yaml"
    p = path or (default if default.is_file() else None)
    doc = yaml.safe_load(Path(p).read_text(encoding="utf-8")) if p else {}
    from dataclasses import fields

    known = {f.name for f in fields(DomesticSettings)}
    return DomesticSettings(**{k: v for k, v in (doc or {}).items() if k in known})


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _write(path: Path, doc) -> None:
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


def _deadline(model: SeasonModel, r: int) -> datetime:
    from elfantasy.experiments.oddspapi import game_time

    return min(game_time(g) for g in model.games.values() if g["round"] == r)


def _el_tipoffs(model: SeasonModel, r: int) -> dict[str, str]:
    """Club -> UTC tip-off of its EuroLeague game in the round (the official utcDate)."""
    from elfantasy.experiments.oddspapi import game_time

    out = {}
    for g in model.games.values():
        if g["round"] == r:
            t = game_time(g).astimezone(timezone.utc).isoformat()
            for side in ("local", "road"):
                out[g[side]["club"]["code"]] = t
    return out


def _cutoff(model: SeasonModel, r: int, as_of: str | None) -> datetime:
    deadline = _deadline(model, r)
    if not as_of:
        return min(datetime.now(timezone.utc), deadline)
    t = datetime.fromisoformat(as_of.replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    if t > deadline:
        raise ValueError("as-of is after the round's first tip-off")
    return t


class Replay:
    """The season model replayed round by round: re-projections cached, a round's
    availability replaced only for the duration of one projection."""

    def __init__(self, season, data, rules) -> None:
        self.model = SeasonModel(season, data, rules)
        self._past: dict[int, list[dict]] = {}
        original = self.model.reproject

        def cached(r: int) -> list[dict]:
            if r not in self._past:
                self._past[r] = original(r)
            return self._past[r]

        setattr(self.model, "reproject", cached)  # noqa: B010 (an instance-level cache)

    def project(self, r: int, availability: dict | None = None, private=None) -> dict:
        m = self.model
        base = m.round_inputs(r)
        if availability is not None:
            m._rounds[r] = with_availability(base, availability)
        try:
            return m.project(r, private)
        finally:
            m._rounds[r] = base

    def dressed(self, r: int) -> set[str]:
        """In the box score at all, 0 minutes included."""
        return set(self.model.data.boxes([r])[r])

    def actual_minutes(self, r: int) -> dict[str, float]:
        return {
            k: v["minutes"] for k, v in self.model.data.boxes([r])[r].items() if v["minutes"] > 0
        }

    def locked(self, r: int, projection: dict) -> set[str]:
        keys = set(self.model.round_inputs(r).minutes_expert)
        return {
            p["code"]
            for p in projection["players"]
            if p.get("code") and key(p["club"], p["name"]) in keys
        }


class Sources:
    """The domestic tables, the crosswalk and the EuroLeague pool (registrations)."""

    def __init__(self, data) -> None:
        root = data.root / "domestic"
        self.games, self.lines = read_table(root, "games"), read_table(root, "player_lines")
        if not self.games:
            raise ValueError("no domestic tables: run `elfantasy domestic collect` first")
        self.crosswalk = read_crosswalk(root)
        self.pool = json.loads((data.prior_dir / "joined.json").read_text(encoding="utf-8"))

    def evidence(self, model: SeasonModel, r: int, cutoff: datetime, cfg: DomesticSettings) -> dict:
        return build_evidence(r, cutoff, self.games, self.lines, self.crosswalk, cfg,
                              pool=self.pool, el_tipoffs=_el_tipoffs(model, r))  # fmt: skip


def _out(data, *parts) -> Path:
    out = data.root / "experiments" / EXPERIMENT / Path(*parts) / _stamp()
    out.mkdir(parents=True, exist_ok=False)
    return out


def _histories(replay: Replay, rounds, src: Sources, cfg) -> tuple[list[dict], list[dict]]:
    """Earlier rounds' rows (each with its own evidence as of its own deadline):
    the covered clubs' signals with outcomes, and every player's calibration group."""
    dom: list[dict] = []
    every: list[dict] = []
    for r in rounds:
        base = replay.project(r)
        avail = replay.model.round_inputs(r).availability
        ev = src.evidence(replay.model, r, _deadline(replay.model, r), cfg)
        sig = signals(ev, avail, base, r, cfg)
        dressed = replay.dressed(r)
        dom += history_rows(sig, base, r, replay.actual_minutes(r), dressed, replay.locked(r, base))
        every += calibration_rows(base, avail, r, dressed, cfg)
    return dom, every


def _history(replay: Replay, rounds, src: Sources, cfg) -> list[dict]:
    return _histories(replay, rounds, src, cfg)[0]


@app.command()
def snapshot(round_no: int = RoundOpt, as_of: str = AsOfOpt, settings: Path = SettingsOpt,
             season_dir: Path = SeasonDirOpt, config: Path = ConfigOpt) -> None:  # fmt: skip
    """The domestic evidence for a round as of a cutoff, saved for `project`."""
    rules, season, data = _context(season_dir, config)
    try:
        model = SeasonModel(season, data, rules)
        cutoff = _cutoff(model, round_no, as_of)
        ev = Sources(data).evidence(model, round_no, cutoff, _settings(settings))
    except (ValueError, OSError, SeasonDataError) as exc:
        _fail(exc)
    out = _out(data, f"round_{round_no:02d}")
    _write(out / "evidence.json", ev)
    sa = ev["set_aside"]
    report.console.print(f"Round {round_no} evidence as of {cutoff:%Y-%m-%d %H:%M} UTC: {len(ev['games'])} games, "
                         f"{ev['rows']} matched rows ({ev['label']}); set aside "
                         f"{len(sa['unmatched_rows'])} unmatched rows, {len(sa['outside_registration'])} rows "
                         f"outside a EuroLeague registration, {len(sa['games_without_box'])} games without a usable "
                         f"box score")  # fmt: skip
    report.console.print(f"[dim]saved {out / 'evidence.json'}[/]")


@app.command()
def project(round_no: int = RoundOpt,
            evidence: Path = EvidenceOpt,
            variant: str = VariantOpt,
            settings: Path = SettingsOpt, season_dir: Path = SeasonDirOpt, config: Path = ConfigOpt) -> None:  # fmt: skip
    """A round's forecast with the domestic evidence; fitted on every earlier finished round."""
    from elfantasy.season.inputs import load_private

    if evidence is None or not Path(evidence).is_file():
        _fail(
            ValueError(
                "an explicit --evidence snapshot is required (elfantasy experiment domestic snapshot)"
            )
        )
    if variant not in VARIANTS:
        _fail(ValueError(f"--variant must be one of {', '.join(VARIANTS)}"))
    rules, season, data = _context(season_dir, config)
    cfg = _settings(settings)
    ev = json.loads(Path(evidence).read_text(encoding="utf-8"))
    if ev.get("round") != round_no:
        _fail(ValueError(f"the snapshot is for round {ev.get('round')}, not {round_no}"))
    try:
        replay = Replay(season, data, rules)
        src = Sources(data)
        earlier = [r for r in data.played_rounds() if r < round_no]
        history = _history(replay, earlier, src, cfg)
        cal = fit_calibration(history, cfg) if variant.startswith("calibration") else None
        the_fit = fit(history, cfg, calibration=cal) if "participation" in variant else Fit()
        private = load_private(season.root, round_no)
        base = replay.project(round_no, private=private)
        avail = replay.model.round_inputs(round_no).availability
        sig = signals(ev, avail, base, round_no, cfg)
        patched, p_changes = shifted_availability(avail, base, round_no, settings=cfg, calibration=cal,
                                                  the_fit=the_fit, sig=sig, clubs=covered_clubs())  # fmt: skip
        exp = replay.project(round_no, availability=patched, private=private)
        m_changes = adjust_minutes(exp, sig, the_fit, round_no, role="role" in variant, workload="workload" in variant,
                                   settings=cfg, locked=replay.locked(round_no, base))  # fmt: skip
    except (ValueError, OSError, SeasonDataError) as exc:
        _fail(exc)
    out = _out(data, f"round_{round_no:02d}")
    exp["experiment"] = {"name": EXPERIMENT, "status": "experimental", "variant": variant, "evidence": str(evidence),
                         "evidence_label": ev["label"], "cutoff": ev["cutoff"], "settings": asdict(cfg)}  # fmt: skip
    save_projection(base, out / "baseline.json")
    save_projection(exp, out / "projection.json")
    explanation = _explain(
        base, exp, round_no, sig, the_fit, p_changes, m_changes, ev, calibration=cal
    )
    _write(out / "explanation.json", explanation)
    _show_changes(explanation, round_no)
    report.console.print(f"[dim]Baseline, experiment and explanation saved in {out}[/]")


def _explain(
    base, exp, r, sig, the_fit: Fit, p_changes, m_changes, ev, calibration=None, extra=None
) -> dict:
    rs = str(r)
    # Players without a code (not on a EuroLeague roster) cannot be paired up: left out.
    eb = {p["code"]: p["proj"].get(rs) for p in base["players"] if p.get("code")}
    changes = []
    for p in exp["players"]:
        q, b = p["proj"].get(rs), eb.get(p.get("code") or "")
        if q and b and (abs(q["play"] - b["play"]) > 1e-6 or abs(q["ev"] - b["ev"]) > 0.05):
            s = sig.get(p["code"], {})
            changes.append({"player": p["name"], "club": p["club"], "class": s.get("class"), "group": s.get("group"),
                            "play": [b["play"], q["play"]], "minutes": [b["min"], q["min"]], "ev": [b["ev"], q["ev"]],
                            "domestic": s.get("observations", [])[-3:]})  # fmt: skip
    sa = ev["set_aside"]
    return {"round": r, "cutoff": ev["cutoff"], "evidence_label": ev["label"], "fit": asdict(the_fit),
            "calibration": calibration,
            "changes": sorted(changes, key=lambda c: -abs(c["ev"][1] - c["ev"][0])),
            "participation_inputs": p_changes, "minutes_changes": m_changes,
            "listed_out_but_played_domestically": conflicts(sig),
            "set_aside": {"unmatched_rows": len(sa["unmatched_rows"]),
                          "outside_registration": [{k: o.get(k) for k in ("el_name", "club", "local_date", "game_id")}
                                                   for o in sa["outside_registration"]],
                          "games_without_box": sa["games_without_box"],
                          "games_after_cutoff": sa["games_after_cutoff"]},
            **(extra or {})}  # fmt: skip


def _show_changes(explanation: dict, r: int) -> None:
    table = Table(title=f"domestic-v1, Round {r}: forecasts that changed", header_style="bold")
    for col in ("Player", "Club", "Signal", "P(plays)", "Minutes", "Expected", "Domestic evidence"):
        table.add_column(col)
    for c in explanation["changes"][:25]:
        dom = ", ".join(
            f"{o['local_date'][5:]} {o['participation']} {o['minutes'] or 0:.0f}m"
            for o in c["domestic"]
        )
        table.add_row(c["player"], c["club"], c["class"] or c.get("group") or "-",
                      f"{c['play'][0]:.2f} -> {c['play'][1]:.2f}",
                      f"{c['minutes'][0]:.1f} -> {c['minutes'][1]:.1f}", f"{c['ev'][0]:.1f} -> {c['ev'][1]:.1f}",
                      dom or "-")  # fmt: skip
    report.console.print(table)
    f = explanation["fit"]
    if f["classes"]:
        report.console.print(f"Fitted on earlier rounds (relative to the {f['relative_to']}): " + "; ".join(
            f"{k} n={v['n']} shift {v.get('shift', 0):+.2f}" for k, v in f["classes"].items())
            + f"; role slope {f['role_slope']:+.3f} (n={f['role_n']}), workload slope {f['workload_slope']:+.4f}"
            f" per minute (n={f['workload_n']})")  # fmt: skip
    if explanation.get("calibration"):
        report.console.print("Calibration (no domestic data): " + "; ".join(
            f"{k} n={v['n']} shift {v.get('shift', 0):+.2f}" for k, v in explanation["calibration"].items()))  # fmt: skip
    for c in explanation.get("listed_out_but_played_domestically", []):
        report.console.print(f"[yellow]Listed out (P {c['listed']:.2f}) but played {c['minutes'] or 0:.0f} domestic "
                             f"minutes on {c['played_on']}: {c['name']} ({c['club']}). Kept out; check the news.[/]")  # fmt: skip


@app.command()
def backtest(first: int = typer.Option(2, "--first"), holdout: int = typer.Option(10, "--holdout",
             help="Rounds from this one on are the held-out period."),
             settings: Path = SettingsOpt, season_dir: Path = SeasonDirOpt, config: Path = ConfigOpt) -> None:  # fmt: skip
    """Every finished round in order: baseline, domestic variants, the calibration
    control, OddsPapi and OddsPapi + domestic, on identical rows."""
    from elfantasy.experiments.oddspapi import read_snapshot
    from elfantasy.experiments.prop_blend import ExperimentSettings, apply_snapshot

    rules, season, data = _context(season_dir, config)
    cfg = _settings(settings)
    try:
        replay = Replay(season, data, rules)
        src = Sources(data)
    except (ValueError, OSError, SeasonDataError) as exc:
        _fail(exc)
    out = _out(data, "backtest")
    odds_default = REPO_ROOT / "experiments" / "oddspapi-v1" / "experiment.yaml"
    odds_cfg = ExperimentSettings.load(odds_default if odds_default.is_file() else None)
    played = [r for r in data.played_rounds() if r >= 1]
    covered = covered_clubs()
    history: list[dict] = []
    cal_history_all: list[dict] = []
    results, all_rows = [], []
    for r in played:
        model = replay.model
        cutoff = _deadline(model, r)
        base = replay.project(r)
        ev = src.evidence(model, r, cutoff, cfg)
        avail = model.round_inputs(r).availability
        sig = signals(ev, avail, base, r, cfg)
        locked = replay.locked(r, base)
        dressed = replay.dressed(r)
        act_min, act_fp = replay.actual_minutes(r), model.actuals(r)
        scored_ev, scored_sig, evidence_source = ev, sig, "rebuilt (retrospective downloads)"
        if r >= first:
            cal = fit_calibration(history, cfg)
            cal_all = fit_calibration(cal_history_all, cfg)
            the_fit = fit(history, cfg)
            the_fit_cal = fit(history, cfg, calibration=cal)

            def shifted(r=r, base=base, avail=avail, sig=scored_sig, **kw):
                patched, ch = shifted_availability(avail, base, r, settings=cfg, sig=sig, **kw)
                return (replay.project(r, availability=patched) if ch else copy.deepcopy(base)), ch

            part, p_changes = shifted(the_fit=the_fit, clubs=covered)
            calib, c_changes = shifted(calibration=cal, clubs=covered)
            calpart, cp_changes = shifted(calibration=cal, the_fit=the_fit_cal, clubs=covered)
            calall, ca_changes = shifted(calibration=cal_all)
            variants = {"baseline": base, "participation": part}
            for name in MINUTES_VARIANTS:
                v = copy.deepcopy(part)
                adjust_minutes(v, scored_sig, the_fit, r, role="role" in name, workload="workload" in name,
                               settings=cfg, locked=locked)  # fmt: skip
                variants[name] = v
            variants.update(
                {
                    "calibration": calib,
                    "calibration+participation": calpart,
                    "calibration-all": calall,
                }
            )
            snaps = sorted(
                (data.root / "experiments" / "oddspapi-v1" / f"round_{r:02d}").glob(
                    "*/snapshot.json.gz"
                )
            )
            if snaps:
                snap_odds = read_snapshot(snaps[-1])
                variants["oddspapi"] = apply_snapshot(base, snap_odds, model, odds_cfg, cutoff)[0]
                variants["oddspapi+participation"] = apply_snapshot(
                    part, snap_odds, model, odds_cfg, cutoff
                )[0]
            rows = {
                name: {x["code"]: x for x in score_rows(v, r, act_fp, act_min, dressed)}
                for name, v in variants.items()
            }
            universe = {c for v in rows.values() for c, x in v.items() if x["play"] >= 0.5}
            common = set.intersection(*(set(v) for v in rows.values()))
            evidence_codes = {c for c, s in scored_sig.items() if s["class"] is not None}
            res = {"round": r, "heldout": r >= holdout, "evidence_label": scored_ev["label"],
                   "evidence_source": evidence_source, "fit": asdict(the_fit),
                   "fit_on_calibration": asdict(the_fit_cal), "calibration": cal, "calibration_all": cal_all,
                   "changes": {"participation": len(p_changes), "calibration": len(c_changes),
                               "calibration+participation": len(cp_changes), "calibration-all": len(ca_changes)},
                   "listed_out_but_played_domestically": conflicts(scored_sig),
                   "variants": {}}  # fmt: skip
            for name, v in rows.items():
                xs = [v[c] for c in common]
                res["variants"][name] = {
                    "all": metrics(xs), "covered": metrics(xs, lambda x, cov=covered: x["club"] in cov),
                    "with_evidence": metrics(xs, lambda x, e=evidence_codes: x["code"] in e),
                    "fantasy": metrics([v[c] for c in common & universe]),
                }  # fmt: skip
            results.append(res)
            for c in common:
                b = rows["baseline"][c]
                all_rows.append({"round": r, "code": c, "club": b["club"], "class": scored_sig.get(c, {}).get("class"),
                                 "group": scored_sig.get(c, {}).get("group"),
                                 **{f"{n}_{k}": rows[n][c][k] for n in rows for k in ("play", "min", "ev")},
                                 "dressed": b["dressed"], "actual": b["actual"], "actual_min": b["actual_min"]})  # fmt: skip
            _write(out / f"explanation_round_{r:02d}.json",
                   _explain(base, variants["calibration+participation"], r, scored_sig, the_fit_cal, cp_changes, [],
                            scored_ev, calibration=cal,
                            extra={"participation_only_inputs": p_changes, "fit_relative_to_baseline": asdict(the_fit)}))  # fmt: skip
            _write(out / f"evidence_round_{r:02d}.json", scored_ev)
        history += history_rows(sig, base, r, act_min, dressed, locked)
        cal_history_all += calibration_rows(base, avail, r, dressed, cfg)
        report.console.print(
            f"[dim]round {r}: {ev['rows']} domestic rows, {len(sig)} covered players[/]"
        )
    periods = _periods(results, holdout)
    paired = {label: {f"{a} -> {b}": paired_difference(all_rows, a, b, rounds, covered) for a, b in PAIRS}
              for label, rounds in periods.items()}  # fmt: skip
    _write(out / "evaluation.json", {"experiment": EXPERIMENT, "settings": asdict(cfg), "rounds": results,
                                     "paired_covered": paired,
                                     "note": "The domestic boxes were downloaded after these rounds (retrospective): "
                                             "the games happened before each cutoff, the downloads did not, and every "
                                             "forecast is rebuilt now. Rounds 10+ were looked at while the experiment "
                                             "was being developed: no clean held-out claim. The forward test is "
                                             "`forecast` + `forward`."})  # fmt: skip
    with (out / "rows.jsonl").open("w", encoding="utf-8") as fh:
        for x in all_rows:
            fh.write(json.dumps(x, default=float) + "\n")
    _summary(results, periods, paired)
    report.console.print(f"[dim]saved {out}[/]")


def _periods(results: list[dict], holdout: int) -> dict[str, set[int]]:
    out = {
        "development": {r["round"] for r in results if not r["heldout"]},
        "held-out": {r["round"] for r in results if r["heldout"]},
    }
    return {k: v for k, v in out.items() if v}


def _table(title: str, rs: list[dict], names: list[str]) -> Table:
    import numpy as np

    table = Table(title=title, header_style="bold")
    for col in (
        "Variant",
        "Brier all",
        "Brier covered",
        "Brier w/ evidence",
        "Brier minutes, covered",
        "Min RMSE covered",
        "FP RMSE",
        "rho",
        "top-40",
    ):
        table.add_column(col)
    for n in names:

        def avg(group, metric, n=n):
            vals = [r["variants"][n][group].get(metric) for r in rs]
            vals = [v for v in vals if v is not None and v == v]
            return float(np.mean(vals)) if vals else float("nan")

        table.add_row(n, f"{avg('all', 'brier'):.4f}", f"{avg('covered', 'brier'):.4f}",
                      f"{avg('with_evidence', 'brier'):.4f}", f"{avg('covered', 'brier_minutes'):.4f}", f"{avg('covered', 'minutes_rmse'):.2f}",
                      f"{avg('fantasy', 'fp_rmse'):.3f}", f"{avg('fantasy', 'rho'):.3f}",
                      f"{avg('fantasy', 'top'):.2f}")  # fmt: skip
    return table


def _paired_table(paired: dict) -> Table:
    table = Table(title="Paired, covered clubs: Brier of the second minus the first (negative = better)",
                  header_style="bold")  # fmt: skip
    for col in (
        "Period",
        "Comparison",
        "Rows",
        "Changed",
        "Mean diff",
        "90% (rounds bootstrap)",
        "Rounds better/worse",
    ):
        table.add_column(col)
    for label, comps in paired.items():
        for name, p in comps.items():
            if p.get("n"):
                table.add_row(label, name, str(p["n"]), str(p["changed"]), f"{p['mean_diff']:+.4f}",
                              f"{p['ci90_rounds'][0]:+.4f} .. {p['ci90_rounds'][1]:+.4f}",
                              f"{p['rounds_better']}/{p['rounds_worse']} of {len(p['per_round'])}")  # fmt: skip
    return table


def _summary(results: list[dict], periods: dict[str, set[int]], paired: dict) -> None:
    domestic = ["baseline", "participation", *MINUTES_VARIANTS]
    control = [
        "baseline",
        "calibration",
        "participation",
        "calibration+participation",
        "calibration-all",
    ]
    for label, rounds in periods.items():
        rs = [r for r in results if r["round"] in rounds]
        span = f"rounds {min(rounds)}-{max(rounds)}"
        report.console.print(_table(f"domestic-v1, {label} {span} (mean per round)", rs, domestic))
        report.console.print(
            _table(f"Calibration control, {label} {span} (mean per round)", rs, control)
        )
    report.console.print(_paired_table(paired))
    odds = [r for r in results if "oddspapi" in r["variants"]]
    if odds:
        names = ["baseline", "participation", "oddspapi", "oddspapi+participation"]
        listed = ", ".join(str(r["round"]) for r in odds)
        report.console.print(
            _table(f"Rounds with an OddsPapi snapshot ({listed}), same rows", odds, names)
        )
    flagged = [(r["round"], c) for r in results for c in r["listed_out_but_played_domestically"]]
    for rnd, c in flagged:
        report.console.print(f"[yellow]Round {rnd}: {c['name']} ({c['club']}) listed out, played "
                             f"{c['minutes'] or 0:.0f} domestic minutes on {c['played_on']} (kept out)[/]")  # fmt: skip


# ------------------------------------------------------------------ forward test
SpecOpt = typer.Option(
    None, "--spec", help="Forward-test spec (default experiments/domestic-v1/forward_spec.yaml)."
)


def _spec_path(path) -> Path:
    return Path(path) if path else REPO_ROOT / "experiments" / EXPERIMENT / "forward_spec.yaml"


def _forecast_inputs(season, data, r: int, settings_path: Path, spec_path: Path) -> list[Path]:
    """The files a forecast reads: round files, box scores and price lists so far,
    the schedule, the player pool, the domestic tables and crosswalk, settings, spec."""
    from elfantasy.season.inputs import round_file

    dom = data.root / "domestic"
    paths = [round_file(season.root, n) for n in range(1, r + 1)]
    paths += [data.box_file(n) for n in range(1, r)] + [
        data.price_list_file(n) for n in range(1, r + 1)
    ]
    paths += [data.games_file, data.prior_dir / "joined.json", dom / "tables" / "games.jsonl",
              dom / "tables" / "player_lines.jsonl", dom / "identity" / "crosswalk.json",
              season.root / "domestic_crosswalk.yaml", settings_path, spec_path]  # fmt: skip
    return [x for x in paths if x.is_file() or x == round_file(season.root, r)]


@app.command()
def forecast(round_no: int = RoundOpt, spec: Path = SpecOpt,
             allow_uncommitted: bool = typer.Option(False, "--allow-uncommitted",
                                                    help="Save even with uncommitted code (it will not count)."),
             season_dir: Path = SeasonDirOpt, config: Path = ConfigOpt) -> None:  # fmt: skip
    """Save the forward test's forecasts for a round, before its first tip-off:
    every variant's predictions, the evidence, the fits, the code commit and the
    SHA-256 of every input. `forward` later scores them unchanged."""
    from elfantasy.season.inputs import round_file

    rules, season, data = _context(season_dir, config)
    spec_path = _spec_path(spec)
    settings_path = REPO_ROOT / "experiments" / EXPERIMENT / "experiment.yaml"
    try:
        doc = load_spec(spec_path)
        settings_sha = sha256_file(settings_path)
        if settings_sha != doc["settings"]["sha256"]:
            raise ValueError("experiment.yaml differs from the settings frozen in the spec")
        code = code_version(REPO_ROOT)
        if not code["clean"] and not allow_uncommitted:
            changed = ", ".join(code["changed"][:5] or ["git unavailable"])
            raise ValueError(
                f"uncommitted code or settings ({changed}): commit first, or it would not count"
            )
        if not round_file(season.root, round_no).is_file():
            raise ValueError(
                f"no {round_file(season.root, round_no).name}: write the round's availability first"
            )
        cfg = _settings(None)
        replay = Replay(season, data, rules)
        model = replay.model
        deadline = _deadline(model, round_no)
        now = datetime.now(timezone.utc)
        if now >= deadline:
            raise ValueError(
                f"Round {round_no} started at {deadline:%Y-%m-%d %H:%M} UTC: too late to forecast it"
            )
        src = Sources(data)
        ev = src.evidence(model, round_no, now, cfg)
        earlier = [r for r in data.played_rounds() if r < round_no]
        history, history_all = _histories(replay, earlier, src, cfg)
        cal, cal_all = fit_calibration(history, cfg), fit_calibration(history_all, cfg)
        fit_base, fit_cal = fit(history, cfg), fit(history, cfg, calibration=cal)
        base = replay.project(round_no)
        avail = model.round_inputs(round_no).availability
        sig = signals(ev, avail, base, round_no, cfg)
        covered = covered_clubs()
        how: dict[str, dict[str, Any]] = {"participation": {"the_fit": fit_base, "clubs": covered},
               "calibration": {"calibration": cal, "clubs": covered},
               "calibration+participation": {"calibration": cal, "the_fit": fit_cal, "clubs": covered},
               "calibration-all": {"calibration": cal_all}}  # fmt: skip
        projections, changes = {"baseline": base}, {}
        for name, kw in how.items():
            patched, changes[name] = shifted_availability(
                avail, base, round_no, settings=cfg, sig=sig, **kw
            )
            projections[name] = (
                replay.project(round_no, availability=patched)
                if changes[name]
                else copy.deepcopy(base)
            )
        built = datetime.now(timezone.utc)
        if built >= deadline:
            raise ValueError("the round started while the forecast was being made: not saved")
    except (ValueError, OSError, SeasonDataError) as exc:
        _fail(exc)
    ref, cand = doc["variants"]["reference"], doc["variants"]["candidate"]
    out = _out(data, "forward", f"round_{round_no:02d}")
    explanation = _explain(base, projections[cand], round_no, sig, fit_cal, changes[cand], [], ev,
                           calibration=cal, extra={"changes_per_variant": {n: len(c) for n, c in changes.items()}})  # fmt: skip
    manifest = save_forecast(
        out,
        forecasts={n: compact(projections[n], round_no, sig) for n in FORECAST_VARIANTS},
        evidence=ev,
        fits={
            "history_rounds": earlier,
            "calibration": cal,
            "calibration_all": cal_all,
            "fit": asdict(fit_base),
            "fit_on_calibration": asdict(fit_cal),
        },  # fmt: skip
        explanation=explanation,
        manifest={
            "experiment": EXPERIMENT,
            "round": round_no,
            "built_at": built.isoformat(),
            "cutoff": ev["cutoff"],
            "deadline": deadline.isoformat(),
            "reference": ref,
            "candidate": cand,
            "evidence_label": ev["label"],
            "settings": asdict(cfg),
            "settings_sha256": settings_sha,
            "spec_sha256": sha256_file(spec_path),
            "code": code,
            "inputs": input_hashes(
                _forecast_inputs(season, data, round_no, settings_path, spec_path), REPO_ROOT
            ),
        },  # fmt: skip
    )
    _show_changes(explanation, round_no)
    commit = (code["commit"] or "unknown")[:10] + (
        "" if code["clean"] else " (uncommitted: will not count)"
    )
    report.console.print(f"Round {round_no} forecasts saved {built:%Y-%m-%d %H:%M} UTC, before the first tip-off at "
                         f"{deadline:%Y-%m-%d %H:%M} UTC; code {commit}; {len(manifest['inputs'])} inputs hashed")  # fmt: skip
    report.console.print(f"[dim]{out}[/]")


@app.command()
def forward(
    spec: Path = SpecOpt, season_dir: Path = SeasonDirOpt, config: Path = ConfigOpt
) -> None:
    """Score the forecasts `forecast` saved before each round, unchanged, and apply
    the spec's decision rule; rounds without a valid saved forecast are skipped."""
    rules, season, data = _context(season_dir, config)
    try:
        doc = load_spec(_spec_path(spec))
        model = SeasonModel(season, data, rules)
        played = [r for r in data.played_rounds() if r >= int(doc["protocol"]["first_round"])]
    except (ValueError, OSError, SeasonDataError, KeyError) as exc:
        _fail(exc)
    ref, cand = doc["variants"]["reference"], doc["variants"]["candidate"]
    covered = covered_clubs()
    root = data.root / "experiments" / EXPERIMENT / "forward"
    results, rows, skipped = [], [], []
    for r in played:
        folder, rejected = pick_forecast(
            root / f"round_{r:02d}", _deadline(model, r), doc["settings"]["sha256"]
        )
        if folder is None:
            skipped.append({"round": r, "rejected": rejected})
            continue
        saved = json.loads((folder / "forecasts.json").read_text(encoding="utf-8"))
        boxes = data.boxes([r])[r]
        minutes = {k: v["minutes"] for k, v in boxes.items() if v["minutes"] > 0}
        scored = score_forecast(saved, r, model.actuals(r), minutes, set(boxes))
        results.append({"round": r, "forecast": folder.name, "variants": round_metrics(scored, covered),
                        "candidate_changes": candidate_changes(scored, ref, cand, covered)})  # fmt: skip
        rows += flat_rows(scored)
    need = int(doc["decision"]["rounds_required"])
    decided = decision_rounds(results, need)
    rounds = {x["round"] for x in decided}
    paired = {f"{a} -> {b}": paired_difference(rows, a, b, rounds, covered) for a, b in PAIRS}
    key_pair = paired_difference(rows, ref, cand, rounds, covered)
    decision = decide(decided, key_pair, {**doc["decision"], "reference": ref, "candidate": cand})
    out = _out(data, "forward", "evaluation")
    _write(out / "evaluation.json", {"experiment": EXPERIMENT, "spec": doc, "rounds": results, "skipped": skipped,
                                     "decision_rounds": sorted(rounds), "paired_covered": paired,
                                     "decision": decision})  # fmt: skip
    with (out / "rows.jsonl").open("w", encoding="utf-8") as fh:
        for x in rows:
            fh.write(json.dumps(x, default=float) + "\n")
    for s in skipped:
        why = (
            "; ".join(f"{x['folder']}: {x['reason']}" for x in s["rejected"]) or "no forecast saved"
        )
        report.console.print(f"[yellow]Round {s['round']} skipped: {why}[/]")
    for x in results:
        if not x["candidate_changes"]:
            report.console.print(f"[dim]Round {x['round']}: the candidate equals the reference (no domestic "
                                 "signal): scored, not one of the decision rounds[/]")  # fmt: skip
    if results:
        names = [
            "baseline",
            "calibration",
            "participation",
            "calibration+participation",
            "calibration-all",
        ]
        span = ", ".join(str(x["round"]) for x in results)
        report.console.print(
            _table(f"Forward test, saved forecasts (rounds {span}), mean per round", results, names)
        )
        report.console.print(_paired_table({"forward": paired}))
    report.console.print(f"Decision ({ref} -> {cand}): {decision['status']}, {decision['rounds_scored']} of "
                         f"{decision['rounds_required']} rounds scored")  # fmt: skip
    for name, ok in decision.get("checks", {}).items():
        report.console.print(f"  {'yes' if ok else 'no'}: {name}")
    report.console.print(f"[dim]saved {out}[/]")
