"""domestic-v1 forward test: forecasts saved before the deadline, scored unchanged.

``elfantasy experiment domestic forecast`` (before a round's first tip-off)
saves, in ``experiments/domestic-v1/forward/round_NN/<stamp>/``:

    forecasts.json    every variant's P(plays), minutes and expected score of
                      every player, with his domestic class and calibration group
    evidence.json     the domestic evidence they were made from
    fit.json          the fitted calibration and class shifts
    explanation.json  what changed, and players listed out who played domestically
    manifest.json     when, the deadline, the code commit (and whether the checkout
                      was clean), the settings' and spec's SHA-256, the SHA-256 of
                      every input file read and of the four files above

``elfantasy experiment domestic forward`` scores those saved predictions
against the round's box scores without recomputing anything. A forecast counts
only if it was built before the round's first tip-off, its files still match
the manifest, its settings are the spec's and its code was committed; the
latest such forecast of a round is the one scored. A round without one is
skipped, never reconstructed.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

import yaml

from elfantasy.experiments.domestic import metrics

FORECAST_VARIANTS = (
    "baseline",
    "participation",
    "calibration",
    "calibration+participation",
    "calibration-all",
)
SAVED = ("forecasts.json", "evidence.json", "fit.json", "explanation.json")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_spec(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def code_version(repo: Path, paths=("src", "experiments/domestic-v1")) -> dict:
    """The checkout's commit and whether ``paths`` match it (None: unknown)."""

    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", *args], cwd=repo, capture_output=True, text=True, timeout=30
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout if done.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--", *paths)
    changed = [ln[3:] for ln in (status or "").splitlines() if ln.strip()]
    return {
        "commit": commit.strip() if commit else None,
        "clean": None if commit is None or status is None else not changed,
        "changed": changed,
    }


def input_hashes(paths: list[Path], base: Path) -> dict[str, str | None]:
    """Relative path -> SHA-256 of each input file (None: absent)."""
    out = {}
    for p in sorted(set(paths)):
        try:
            name = Path(p).resolve().relative_to(Path(base).resolve()).as_posix()
        except ValueError:
            name = Path(p).name
        out[name] = sha256_file(p) if Path(p).is_file() else None
    return out


def compact(projection: dict, round_no: int, sig: dict) -> list[dict]:
    """The round's prediction for every player with a code."""
    r = str(round_no)
    out = []
    for p in projection["players"]:
        q = p["proj"].get(r)
        if not p.get("code") or not q:
            continue
        s = sig.get(p["code"], {})
        out.append({"code": p["code"], "name": p["name"], "club": p["club"], "play": q["play"],
                    "min": q["min"], "ev": q["ev"], "class": s.get("class"), "group": s.get("group")})  # fmt: skip
    return out


def write_json(path: Path, doc) -> str:
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return sha256_file(path)


def save_forecast(out: Path, *, forecasts: dict, evidence: dict, fits: dict, explanation: dict,
                  manifest: dict) -> dict:  # fmt: skip
    """Write the four files, then the manifest with their SHA-256."""
    docs = {"forecasts.json": {"round": manifest["round"], "variants": forecasts},
            "evidence.json": evidence, "fit.json": fits, "explanation.json": explanation}  # fmt: skip
    files = {name: write_json(out / name, doc) for name, doc in docs.items()}
    manifest = {**manifest, "files": files}
    write_json(out / "manifest.json", manifest)
    return manifest


def _utc(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def check_forecast(
    folder: Path, deadline: datetime, settings_sha: str
) -> tuple[dict | None, str | None]:
    """(manifest, None) if the saved forecast in ``folder`` counts, else (None, why not)."""
    path = folder / "manifest.json"
    if not path.is_file():
        return None, "no manifest"
    m = json.loads(path.read_text(encoding="utf-8"))
    if _utc(m["built_at"]) >= deadline or _utc(m["deadline"]) > deadline:
        return (
            None,
            f"built at {m['built_at']}, not before the first tip-off {deadline.isoformat()}",
        )
    for name in SAVED:
        if not (folder / name).is_file() or sha256_file(folder / name) != m["files"].get(name):
            return None, f"{name} differs from the manifest"
    if m.get("settings_sha256") != settings_sha:
        return None, "settings differ from the spec"
    if not m.get("code", {}).get("clean"):
        return None, "made with uncommitted code"
    return m, None


def pick_forecast(
    round_dir: Path, deadline: datetime, settings_sha: str
) -> tuple[Path | None, list[dict]]:
    """The latest valid forecast of a round, and every one rejected with the reason."""
    good, rejected = [], []
    for folder in sorted(p for p in Path(round_dir).glob("*") if p.is_dir()):
        m, why = check_forecast(folder, deadline, settings_sha)
        if m is None:
            rejected.append({"folder": folder.name, "reason": why})
        else:
            good.append((_utc(m["built_at"]), folder))
    return (max(good)[1] if good else None), rejected


def score_forecast(forecasts: dict, round_no: int, actual_fp: dict[str, float],
                   actual_min: dict[str, float], dressed: set[str]) -> dict[str, dict[str, dict]]:  # fmt: skip
    """variant -> code -> the saved prediction with what happened; identical rows only."""
    variants = forecasts["variants"]
    common = set.intersection(*({x["code"] for x in rows} for rows in variants.values()))
    return {
        name: {x["code"]: {**x, "round": round_no, "actual": actual_fp.get(x["code"], 0.0),
                           "actual_min": actual_min.get(x["code"], 0.0), "dressed": x["code"] in dressed}
               for x in rows if x["code"] in common}
        for name, rows in variants.items()
    }  # fmt: skip


def round_metrics(rows: dict[str, dict[str, dict]], clubs: set[str]) -> dict[str, dict]:
    """The backtest's measures on saved rows: all, covered clubs, players with a
    domestic class, and the fantasy universe (P >= 0.5 in any variant)."""
    universe = {c for v in rows.values() for c, x in v.items() if x["play"] >= 0.5}
    evidence = {
        c for v in rows.values() for c, x in v.items() if x.get("class")
    }  # same set for all
    out = {}
    for name, v in rows.items():
        xs = list(v.values())
        out[name] = {
            "all": metrics(xs), "covered": metrics(xs, lambda x: x["club"] in clubs),
            "with_evidence": metrics(xs, lambda x: x["code"] in evidence),
            "fantasy": metrics([x for c, x in v.items() if c in universe]),
        }  # fmt: skip
    return out


def paired_difference(rows: list[dict], a: str, b: str, rounds: set[int], clubs: set[str],
                      n_boot: int = 2000) -> dict:  # fmt: skip
    """Brier difference (b minus a; negative: b is better) on the clubs' rows of
    these rounds: pooled per row, per round, and a 90% interval from a bootstrap
    over rounds (rows of one round are not independent)."""
    import numpy as np

    xs = [x for x in rows if x["round"] in rounds and x["club"] in clubs and f"{b}_play" in x]
    if not xs:
        return {"n": 0}
    d = np.array(
        [(x[f"{b}_play"] - x["dressed"]) ** 2 - (x[f"{a}_play"] - x["dressed"]) ** 2 for x in xs]
    )
    rnd = np.array([x["round"] for x in xs])
    keys = sorted(set(rnd.tolist()))
    per_round = {int(r): float(d[rnd == r].mean()) for r in keys}
    sums = {r: float(d[rnd == r].sum()) for r in keys}
    counts = {r: int((rnd == r).sum()) for r in keys}
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(n_boot):
        pick = rng.choice(keys, len(keys))
        boot.append(sum(sums[r] for r in pick) / sum(counts[r] for r in pick))
    lo, hi = np.percentile(boot, [5, 95])
    return {"n": len(xs), "changed": int(sum(abs(x[f"{b}_play"] - x[f"{a}_play"]) > 1e-9 for x in xs)),
            "mean_diff": float(d.mean()), "ci90_rounds": [float(lo), float(hi)],
            "rounds_better": sum(v < -1e-12 for v in per_round.values()),
            "rounds_worse": sum(v > 1e-12 for v in per_round.values()), "per_round": per_round}  # fmt: skip


def flat_rows(rows: dict[str, dict[str, dict]]) -> list[dict]:
    """One row per player: each variant's play, minutes and expected score side by side."""
    first = next(iter(rows.values()))
    return [{"round": x["round"], "code": c, "club": x["club"], "class": x["class"], "dressed": x["dressed"],
             "actual": x["actual"], "actual_min": x["actual_min"],
             **{f"{n}_{k}": rows[n][c][k] for n in rows for k in ("play", "min", "ev")}}
            for c, x in first.items()]  # fmt: skip


def candidate_changes(
    rows: dict[str, dict[str, dict]], ref: str, cand: str, clubs: set[str]
) -> int:
    """How many of the clubs' players the saved candidate gives another P(plays)
    than the reference: known from the forecast alone, before any outcome."""
    return sum(
        1
        for c, x in rows[cand].items()
        if x["club"] in clubs and abs(x["play"] - rows[ref][c]["play"]) > 1e-9
    )


def decision_rounds(results: list[dict], need: int) -> list[dict]:
    """The first ``need`` informative scored rounds: those where the candidate
    differed from the reference (no domestic signal in a round -- e.g. no
    domestic games in the windows -- leaves nothing to compare)."""
    return [r for r in results if r["candidate_changes"] > 0][:need]


def decide(results: list[dict], paired: dict, decision: dict) -> dict:
    """The spec's rule on the decision rounds (``decision_rounds``)."""
    ref, cand = decision["reference"], decision["candidate"]
    need = int(decision["rounds_required"])
    if len(results) < need or not paired.get("n"):
        return {"status": "pending", "rounds_scored": len(results), "rounds_required": need}
    fp = [
        r["variants"][cand]["fantasy"]["fp_rmse"] - r["variants"][ref]["fantasy"]["fp_rmse"]
        for r in results
    ]
    fp_diff = sum(fp) / len(fp)
    checks = {
        "pooled difference below 0": paired["mean_diff"] < 0,
        "90% interval below 0": paired["ci90_rounds"][1] < 0,
        f"better in at least {decision['min_rounds_better']} rounds": paired["rounds_better"]
        >= decision["min_rounds_better"],
        f"fantasy-points RMSE at most {decision['max_fp_rmse_worse']} worse": fp_diff
        <= decision["max_fp_rmse_worse"],
    }
    return {"status": "adopt" if all(checks.values()) else "not adopted", "rounds_scored": len(results),
            "rounds_required": need, "checks": checks, "fp_rmse_diff": fp_diff}  # fmt: skip
