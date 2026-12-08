import numpy as np
import pandas as pd
import pytest

from tcpp.collect.store import EVALUATION, PROFILING
from tcpp.eval import frozen, harness
from tcpp.eval.bellamy import Bellamy
from tcpp.model import GiB


def test_no_frozen_threshold_has_drifted():
    drift = frozen.drifted()
    assert not drift, (f"frozen thresholds changed: {drift}. Log the change in "
                       "frozen.CHANGES and ARCHITECTURE.md (Freeze) before editing THRESHOLDS.")


def test_logged_changes_name_frozen_thresholds():
    for change in frozen.CHANGES:
        assert change.name in frozen.frozen_values()
        assert frozen.frozen_values()[change.name] == change.new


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


def test_logged_target_changes_name_targets():
    names = {f"{t.milestone} {t.split} {t.metric}": t for t in frozen.TARGETS}
    for change in frozen.TARGET_CHANGES:
        assert change.name in names
        target = names[change.name]
        assert change.new in (target.low, target.high)


def test_memory_coverage_is_judged_like_runtime_coverage():
    scores = {"tcpp": {"mape": 0.1, "n": 40.0, "coverage": 0.9, "memory_mape": 0.1,
                       "memory_n": 40.0, "memory_coverage": 0.6}}
    verdicts = {v.target.metric: v for v in frozen.check(4, "size", scores)}
    assert verdicts["coverage_p"].passed
    assert not verdicts["memory_coverage_p"].passed  # 60% of 40 is not consistent with 90%


def test_derived_metrics_compare_against_the_best_baseline():
    scores = {"tcpp": {"mape": 0.12, "n": 40.0, "coverage": 0.9},
              "ernest": {"mape": 0.30}, "black_box_gbm": {"mape": 0.20}}
    values = frozen.derived(scores)
    assert values["mape_over_best_baseline"] == pytest.approx(0.6)
    assert values["mape_minus_best_baseline"] == pytest.approx(-0.08)
    assert values["coverage_p"] > frozen.COVERAGE_ALPHA


def test_check_reports_each_target_of_the_split():
    scores = {"tcpp": {"mape": 0.18, "worst_job_mape": 0.5, "n": 40.0, "coverage": 0.6},
              "ernest": {"mape": 0.20}}
    verdicts = {v.target.metric: v for v in frozen.check(2, "size", scores)}
    assert set(verdicts) == {"mape", "mape_over_best_baseline", "worst_job_mape"}
    assert verdicts["mape"].passed
    assert not verdicts["mape_over_best_baseline"].passed  # 0.9: not 30% better
    assert not verdicts["worst_job_mape"].passed
    coverage = frozen.check(4, "size", scores)
    assert [v.target.metric for v in coverage] == ["coverage_p", "memory_coverage_p"]
    assert not coverage[0].passed  # 60% of 40 runs is not consistent with 90%


def test_missing_metrics_are_unmeasured_not_passed():
    verdict = frozen.check(3, "regime", {"tcpp": {}})[0]
    assert not verdict.measured and not verdict.passed
    assert np.isnan(frozen.coverage_p(0.9, frozen.MIN_COVERAGE_RUNS - 1))


# Baselines.

C3O_CORPUS = pd.DataFrame({"job_id": ["c3o_kmeans"]})  # enough to construct Bellamy


def test_the_best_baseline_comes_from_the_frozen_set_only():
    scores = {"tcpp": {"mape": 0.12}, "ernest": {"mape": 0.30}, "c3o": {"mape": float("nan")},
              "c3o_gbm": {"mape": 0.05}, "made_up": {"mape": 0.01}}
    assert frozen.derived(scores)["mape_over_best_baseline"] == pytest.approx(0.4)


def test_the_frozen_set_is_built_as_frozen():
    made = harness.frozen_baselines(C3O_CORPUS)
    assert tuple(made) == frozen.BASELINES
    assert tuple(harness.reported_baselines()) == frozen.REPORTED_BASELINES
    assert not set(frozen.REPORTED_BASELINES) & set(frozen.BASELINES)
    harness.check_frozen_baselines({**made, **harness.reported_baselines()})
    assert made["c3o"].models == tuple(harness.C3O_MODELS)  # its own choice among all four


@pytest.mark.parametrize("change, message", [
    (lambda b: b.pop("bellamy"), "missing"),
    (lambda b: b.update(bellamy=Bellamy(corpus=C3O_CORPUS, trials=2)), "trials"),
    (lambda b: b.update(c3o=harness.C3OGbm()), "models"),
    (lambda b: b.update(ernest=harness.Ernest()), "Ernest"),  # fitted to every job at once
    (lambda b: b.update(bellamy=Bellamy()), "C3O's runs"),
])
def test_final_scoring_refuses_altered_baselines(change, message):
    baselines = harness.frozen_baselines(C3O_CORPUS)
    change(baselines)
    with pytest.raises(ValueError, match=message):
        harness.check_frozen_baselines(baselines)


def test_final_evaluate_needs_the_frozen_baselines():
    test = pd.DataFrame({"run_id": ["r"], "source": [EVALUATION],
                         "start_time": [frozen.FROZEN_AT + 60], "T": [1.0]})
    with pytest.raises(ValueError, match="frozen baselines"):
        harness.evaluate("size", test, test, lambda _: {}, baselines=None, final=True)


def _golden_table():
    """Two jobs on a grid of s, m and M_e; the test holds s = 4 GiB on 2 machines out and
    adds 16 GiB on 4, an extrapolation."""
    rows = []
    for job, scale in (("a", 1.0), ("b", 2.5)):
        for s in (1, 2, 4, 8):
            for m in (1, 2, 4):
                for M_e in (8, 32):
                    slow = 1.3 if M_e == 8 and s / m > 2 else 1.0
                    T = scale * (5 + 12 * s / m + 1.5 * np.log(m) + 0.4 * m) * slow
                    rows.append(dict(job_id=job, s=s * GiB, m=float(m), M_e=M_e * GiB,
                                     f_spark=0.6, T=T))
    frame = pd.DataFrame(rows)
    test = frame[(frame["s"] == 4 * GiB) & (frame["m"] == 2)]
    extra = pd.DataFrame([dict(job_id=j, s=16 * GiB, m=4.0, M_e=32 * GiB, f_spark=0.6,
                               T=np.nan) for j in "ab"])
    return frame.drop(test.index).reset_index(drop=True), pd.concat([test, extra],
                                                                    ignore_index=True)


# Predictions of the frozen baselines on _golden_table, recorded when they were frozen. A
# change to a baseline's code or settings, or to a library it uses, changes them: log it
# in frozen.CHANGES. Bellamy takes minutes at its frozen settings; BASELINE_SETTINGS
# covers it.
GOLDEN = {
    "ernest": [33.390431, 33.390431, 83.476077, 83.476077, 63.679155, 159.197888],
    "bell": [33.390431, 33.390431, 83.476077, 83.476077, 63.679155, 159.197888],
    "c3o": [33.390431, 33.390431, 83.476077, 83.476077, 63.679155, 159.197888],
    "black_box_gbm": [85.360529, 67.866736, 85.360529, 67.866736, 51.610515, 51.610515],
    "c3o_gbm": [56.577063, 41.559098, 141.442657, 103.897746, 32.679164, 81.69791],
    "c3o_optimistic": [36.123254, 31.791241, 90.308134, 79.478102, 32.679439, 81.698597],
}


def test_frozen_baselines_predict_as_when_frozen():
    train, test = _golden_table()
    made = {**harness.frozen_baselines(C3O_CORPUS), **harness.reported_baselines()}
    made.pop("bellamy")
    assert set(made) == set(GOLDEN)
    for label, model in made.items():
        np.testing.assert_allclose(model.fit(train).predict(test), GOLDEN[label], rtol=1e-6,
                                   err_msg=label)


def test_baselines_added_after_the_freeze_are_reported_only():
    added = set(frozen.ADDED_BASELINES)
    assert not added & set(frozen.BASELINES) and not added & set(frozen.REPORTED_BASELINES)
    assert frozen.ADDED_BASELINES_ON > frozen.BASELINES_FROZEN_ON
