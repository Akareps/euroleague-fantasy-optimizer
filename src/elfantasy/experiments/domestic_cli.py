"""`elfantasy experiment domestic ...`: the domestic-v1 experiment (separate outputs).

snapshot   the domestic evidence for a round, as of a cutoff (saved)
project    a round's forecast with the evidence (an explicit snapshot is required)
backtest   every finished round in order, fitted on earlier rounds only, against
           the baseline, the no-domestic calibration control, OddsPapi and
           OddsPapi + domestic on identical rows; ``--archived`` scores only
           rounds with a snapshot archived before their first tip-off (the
           forward test, ``experiments/domestic-v1/forward_spec.yaml``)
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import typer
import yaml
from rich.table import Table

from elfantasy import report
from elfantasy.config import REPO_ROOT
from elfantasy.domestic.collect import read_table
from elfantasy.domestic.identity import read_crosswalk
from elfantasy.experiments.domestic import (
    EVIDENCE_SCHEMA,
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
from elfantasy.season.cli import ConfigOpt, RoundOpt, SeasonDirOpt, _context, _fail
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


def _history(replay: Replay, rounds, src: Sources, cfg) -> list[dict]:
    """Rows of earlier rounds (their own evidence as of their own deadline)."""
    rows = []
    for r in rounds:
        base = replay.project(r)
        ev = src.evidence(replay.model, r, _deadline(replay.model, r), cfg)
        sig = signals(ev, replay.model.round_inputs(r).availability, base, r, cfg)
        rows += history_rows(
            sig, base, r, replay.actual_minutes(r), replay.dressed(r), replay.locked(r, base)
        )
    return rows


def archived_snapshot(
    data, r: int, deadline: datetime, cfg: DomesticSettings
) -> tuple[Path, dict] | None:
    """The latest snapshot for round ``r`` built before its first tip-off from boxes
    all downloaded before its cutoff, with these settings; None without one."""
    found = []
    for path in sorted(
        (data.root / "experiments" / EXPERIMENT / f"round_{r:02d}").glob("*/evidence.json")
    ):
        ev = json.loads(path.read_text(encoding="utf-8"))
        built = datetime.fromisoformat(ev["built_at"].replace("Z", "+00:00"))
        if (ev.get("schema") == EVIDENCE_SCHEMA and ev.get("round") == r and built <= deadline
                and ev.get("label") == "archived before the cutoff" and ev.get("settings") == asdict(cfg)):  # fmt: skip
            found.append((built, path, ev))
    if not found:
        return None
    _, path, ev = max(found, key=lambda x: x[0])
    return path, ev


@app.command()
def snapshot(round_no: int = RoundOpt, as_of: str = AsOfOpt, settings: Path = SettingsOpt,
             season_dir: Path = SeasonDirOpt, config: Path = ConfigOpt) -> None:  # fmt: skip
    """The domestic evidence for a round as of a cutoff, saved for `project`."""
    rules, season, data = _context(season_dir, config)
    try:
        model = SeasonModel(season, data, rules)
        cutoff = _cutoff(model, round_no, as_of)
        ev = Sources(data).evidence(model, round_no, cutoff, _settings(settings))
    except (ValueError, OSError) as exc:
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
    except (ValueError, OSError) as exc:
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
    eb = {p.get("code"): p["proj"].get(rs) for p in base["players"]}
    changes = []
    for p in exp["players"]:
        q, b = p["proj"].get(rs), eb.get(p.get("code"))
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
             archived: bool = typer.Option(False, "--archived", help="Score only rounds with a snapshot archived "
                                           "before their first tip-off, using that snapshot (the forward test)."),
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
    except (ValueError, OSError) as exc:
        _fail(exc)
    out = _out(data, "forward" if archived else "backtest")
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
        if archived and r >= first:
            snap = archived_snapshot(data, r, cutoff, cfg)
            if snap is not None:
                scored_ev, evidence_source = snap[1], str(snap[0])
                scored_sig = signals(scored_ev, avail, base, r, cfg)
        if r >= first and (not archived or scored_ev is not ev):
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
    periods = _periods(results, holdout, archived)
    paired = {label: {f"{a} -> {b}": _paired(all_rows, a, b, rounds, covered) for a, b in PAIRS}
              for label, rounds in periods.items()}  # fmt: skip
    _write(out / "evaluation.json", {"experiment": EXPERIMENT, "settings": asdict(cfg), "archived": archived,
                                     "rounds": results, "paired_covered": paired,
                                     "note": "Without --archived the domestic boxes were downloaded after these rounds "
                                             "(retrospective): the games happened before each cutoff, the downloads "
                                             "did not. Rounds 10+ were looked at while the experiment was being "
                                             "developed: no clean held-out claim."})  # fmt: skip
    with (out / "rows.jsonl").open("w", encoding="utf-8") as fh:
        for x in all_rows:
            fh.write(json.dumps(x, default=float) + "\n")
    _summary(results, periods, paired)
    report.console.print(f"[dim]saved {out}[/]")


def _periods(results: list[dict], holdout: int, archived: bool) -> dict[str, set[int]]:
    if archived:
        return {"forward": {r["round"] for r in results}} if results else {}
    out = {
        "development": {r["round"] for r in results if not r["heldout"]},
        "held-out": {r["round"] for r in results if r["heldout"]},
    }
    return {k: v for k, v in out.items() if v}


def _paired(rows: list[dict], a: str, b: str, rounds: set[int], clubs: set[str],
            n_boot: int = 2000) -> dict:  # fmt: skip
    """Brier difference (b minus a; negative: b is better) on the covered clubs'
    rows of these rounds: pooled per row, per round, and a 90% interval from a
    bootstrap over rounds (rows of one round are not independent)."""
    import numpy as np

    xs = [x for x in rows if x["round"] in rounds and x["club"] in clubs and f"{b}_play" in x]
    if not xs:
        return {"n": 0}
    d = np.array(
        [(x[f"{b}_play"] - x["dressed"]) ** 2 - (x[f"{a}_play"] - x["dressed"]) ** 2 for x in xs]
    )
    rnd = np.array([x["round"] for x in xs])
    per_round = {int(r): float(d[rnd == r].mean()) for r in sorted(set(rnd.tolist()))}
    rng = np.random.default_rng(0)
    keys = list(per_round)
    sums = {r: float(d[rnd == r].sum()) for r in keys}
    counts = {r: int((rnd == r).sum()) for r in keys}
    boot = []
    for _ in range(n_boot):
        pick = rng.choice(keys, len(keys))
        boot.append(sum(sums[r] for r in pick) / sum(counts[r] for r in pick))
    lo, hi = np.percentile(boot, [5, 95])
    return {"n": len(xs), "changed": int(sum(abs(x[f"{b}_play"] - x[f"{a}_play"]) > 1e-9 for x in xs)),
            "mean_diff": float(d.mean()), "ci90_rounds": [float(lo), float(hi)],
            "rounds_better": sum(v < -1e-12 for v in per_round.values()),
            "rounds_worse": sum(v > 1e-12 for v in per_round.values()), "per_round": per_round}  # fmt: skip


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
    report.console.print(table)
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
