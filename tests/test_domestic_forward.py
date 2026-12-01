"""domestic-v1 forward test: forecasts saved before the deadline, scored unchanged."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timezone

import pytest

from elfantasy.experiments import domestic_forward as F

DEADLINE = datetime(2026, 12, 3, 17, 30, tzinfo=timezone.utc)


def _variants(cand_play=0.3):
    def row(code, club, play, cls=None):
        return {"code": code, "name": code, "club": club, "play": play, "min": 20.0, "ev": 10.0 * play,
                "class": cls, "group": "healthy|rotation"}  # fmt: skip

    return {
        "baseline": [row("A", "MAD", 0.97), row("B", "MAD", 0.97), row("X", "PAR", 0.97)],
        "calibration": [row("A", "MAD", 0.9), row("B", "MAD", 0.5), row("X", "PAR", 0.97)],
        "calibration+participation": [
            row("A", "MAD", 0.95, "healthy_played"),
            row("B", "MAD", cand_play, "healthy_absent"),
            row("X", "PAR", 0.97),
        ],  # fmt: skip
    }


def _save(folder, built="2026-12-02T10:00:00+00:00", clean=True, sha="s", cand_play=0.3):
    folder.mkdir(parents=True)
    return F.save_forecast(
        folder, forecasts=_variants(cand_play), evidence={"rows": 0}, fits={}, explanation={},
        manifest={"round": 15, "built_at": built, "deadline": DEADLINE.isoformat(), "settings_sha256": sha,
                  "code": {"commit": "abc", "clean": clean, "changed": []}},
    )  # fmt: skip


def test_only_an_untouched_forecast_saved_in_time_with_committed_code_counts(tmp_path):
    _save(tmp_path / "a")  # valid
    _save(tmp_path / "b", built="2026-12-03T09:00:00+00:00")  # valid, later: this one counts
    _save(tmp_path / "c", built="2026-12-03T17:31:00+00:00")  # after the first tip-off
    _save(tmp_path / "d", built="2026-12-03T10:00:00+00:00", clean=False)  # uncommitted code
    _save(tmp_path / "e", built="2026-12-03T11:00:00+00:00", sha="other")  # other settings
    _save(tmp_path / "f", built="2026-12-03T12:00:00+00:00")
    edited = json.loads((tmp_path / "f" / "forecasts.json").read_text(encoding="utf-8"))
    edited["variants"]["calibration+participation"][1]["play"] = 0.0  # changed after the fact
    (tmp_path / "f" / "forecasts.json").write_text(json.dumps(edited), encoding="utf-8")
    folder, rejected = F.pick_forecast(tmp_path, DEADLINE, "s")
    assert folder is not None and folder.name == "b"
    why = {x["folder"]: x["reason"] for x in rejected}
    assert set(why) == {"c", "d", "e", "f"}
    assert "not before" in why["c"] and "uncommitted" in why["d"]
    assert "settings" in why["e"] and "differs from the manifest" in why["f"]


@pytest.mark.filterwarnings("ignore::scipy.stats.ConstantInputWarning")  # a tiny fixture
def test_saved_predictions_are_scored_as_saved():
    saved = {"round": 15, "variants": _variants()}
    rows = F.score_forecast(saved, 15, {"A": 12.0}, {"A": 25.0}, dressed={"A", "X"})
    assert rows["calibration+participation"]["B"]["play"] == 0.3  # nothing refitted or reprojected
    m = F.round_metrics(rows, {"MAD"})
    # Covered clubs: A dressed, B not.
    assert m["baseline"]["covered"]["brier"] == pytest.approx(((0.97 - 1) ** 2 + 0.97**2) / 2)
    assert m["calibration+participation"]["covered"]["brier"] == pytest.approx(
        ((0.95 - 1) ** 2 + 0.3**2) / 2
    )
    assert m["calibration"]["with_evidence"]["n"] == 2  # players with a domestic class
    flat = F.flat_rows(rows)
    p = F.paired_difference(flat, "calibration", "calibration+participation", {15}, {"MAD"})
    assert p["n"] == 2 and p["mean_diff"] == pytest.approx(
        (((0.95 - 1) ** 2 + 0.3**2) - ((0.9 - 1) ** 2 + 0.5**2)) / 2
    )


def test_decision_rule():
    rule = {"rounds_required": 6, "min_rounds_better": 4, "max_fp_rmse_worse": 0.02,
            "reference": "calibration", "candidate": "calibration+participation"}  # fmt: skip

    def results(n, fp_ref=6.0, fp_cand=6.0):
        return [{"round": 15 + i, "variants": {"calibration": {"fantasy": {"fp_rmse": fp_ref}},
                                               "calibration+participation": {"fantasy": {"fp_rmse": fp_cand}}}}
                for i in range(n)]  # fmt: skip

    good = {"n": 600, "mean_diff": -0.008, "ci90_rounds": [-0.012, -0.004], "rounds_better": 5}
    assert F.decide(results(5), good, rule)["status"] == "pending"
    assert F.decide(results(6), good, rule)["status"] == "adopt"
    crosses = {**good, "ci90_rounds": [-0.012, 0.001]}
    assert F.decide(results(6), crosses, rule)["status"] == "not adopted"
    assert F.decide(results(6, fp_cand=6.03), good, rule)["status"] == "not adopted"


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_code_version_sees_uncommitted_changes(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=tmp_path,
                       check=True, capture_output=True)  # fmt: skip

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    v = F.code_version(tmp_path)
    assert v["clean"] is True and len(v["commit"]) == 40
    (tmp_path / "src" / "a.py").write_text("x = 2\n", encoding="utf-8")
    v = F.code_version(tmp_path)
    assert v["clean"] is False and v["changed"] == ["src/a.py"]
    assert F.code_version(tmp_path / "missing")["clean"] is None  # unknown: not clean


def test_a_round_without_a_domestic_signal_is_not_a_decision_round():
    same = {
        "round": 15,
        "variants": {**_variants(), "calibration+participation": _variants()["calibration"]},
    }
    rows = F.score_forecast(same, 15, {}, {}, set())
    assert F.candidate_changes(rows, "calibration", "calibration+participation", {"MAD"}) == 0
    differs = F.score_forecast({"round": 16, "variants": _variants()}, 16, {}, {}, set())
    assert F.candidate_changes(differs, "calibration", "calibration+participation", {"MAD"}) == 2
    results = [
        {"round": r, "candidate_changes": n} for r, n in ((15, 0), (16, 3), (17, 1), (18, 2))
    ]
    assert [x["round"] for x in F.decision_rounds(results, 2)] == [16, 17]
