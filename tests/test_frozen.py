import numpy as np
import pandas as pd
import pytest

from tscm.collect.store import EVALUATION, PROFILING
from tscm.eval import frozen, harness


def test_no_frozen_threshold_has_drifted():
    drift = frozen.drifted()
    assert not drift, (f"frozen thresholds changed: {drift}. Log the change in "
                       "frozen.CHANGES and ARCHITECTURE.md (Freeze) before editing THRESHOLDS.")


def test_logged_changes_name_frozen_thresholds():
    for change in frozen.CHANGES:
        assert change.name in frozen.THRESHOLDS
        assert frozen.THRESHOLDS[change.name] == change.new


def test_only_evaluation_runs_after_the_freeze_are_scorable():
    runs = pd.DataFrame({
        "run_id": ["old-eval", "new-train", "new-eval"],
        "source": [EVALUATION, PROFILING, EVALUATION],
        "start_time": [frozen.FROZEN_AT - 60, frozen.FROZEN_AT + 60, frozen.FROZEN_AT + 60],
    })
    assert frozen.scorable(runs).tolist() == [False, False, True]
    frozen.check_test_runs(runs.iloc[[2]])
    with pytest.raises(ValueError, match="old-eval"):
        frozen.check_test_runs(runs)


def test_targets_name_known_splits_and_bounds():
    for target in frozen.TARGETS:
        assert target.split in harness.SPLITS + ("fit", "*")
        assert target.low is not None or target.high is not None
    milestones = {t.milestone for t in frozen.TARGETS}
    assert {2, 3, 4, 5, 6, 7} <= milestones


def test_derived_metrics_compare_against_the_best_baseline():
    scores = {"tscm": {"mape": 0.12, "n": 40.0, "coverage": 0.9},
              "ernest": {"mape": 0.30}, "black_box_gbm": {"mape": 0.20}}
    values = frozen.derived(scores)
    assert values["mape_over_best_baseline"] == pytest.approx(0.6)
    assert values["mape_minus_best_baseline"] == pytest.approx(-0.08)
    assert values["coverage_p"] > frozen.COVERAGE_ALPHA


def test_check_reports_each_target_of_the_split():
    scores = {"tscm": {"mape": 0.18, "worst_job_mape": 0.5, "n": 40.0, "coverage": 0.6},
              "ernest": {"mape": 0.20}}
    verdicts = {v.target.metric: v for v in frozen.check(2, "size", scores)}
    assert set(verdicts) == {"mape", "mape_over_best_baseline", "worst_job_mape"}
    assert verdicts["mape"].passed
    assert not verdicts["mape_over_best_baseline"].passed  # 0.9: not 30% better
    assert not verdicts["worst_job_mape"].passed
    coverage = frozen.check(4, "size", scores)
    assert [v.target.metric for v in coverage] == ["coverage_p"]
    assert not coverage[0].passed  # 60% of 40 runs is not consistent with 90%


def test_missing_metrics_are_unmeasured_not_passed():
    verdict = frozen.check(3, "regime", {"tscm": {}})[0]
    assert not verdict.measured and not verdict.passed
    assert np.isnan(frozen.coverage_p(0.9, frozen.MIN_COVERAGE_RUNS - 1))
