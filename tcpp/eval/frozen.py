"""What was fixed before any test split is scored (ARCHITECTURE.md, Evaluation plan: Freeze).

Four things are frozen:

- **Thresholds**: every constant that decides which forms, edges or runs discovery keeps.
  tests/test_frozen.py fails when a live constant differs from THRESHOLDS, so none can
  change silently: a change needs an entry in CHANGES and in ARCHITECTURE.md.
- **Baselines** (frozen 2026-12-07): the set the best baseline is taken from, each as
  published, and their settings (BASELINE_SETTINGS, under the same drift test).
- **Test runs**: only evaluation runs that started after FROZEN_AT may be scored as test
  data. The held-out runs of earlier leases shaped two rule changes (the machine-count
  rule and keeping warm-up out of stage-level selection), so they are development data.
- **Success targets** per milestone, judged on test runs only.

Model code may still change after the freeze, but only on evidence from training and
development runs. A change made after a test split was scored is logged in CHANGES, and
the scores before and after it are both reported.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from tcpp.collect.store import EVALUATION

FROZEN_ON = "2026-12-07"
FROZEN_AT = pd.Timestamp("2026-12-07T02:15:00Z").timestamp()  # runs table start_time, seconds
NOMINAL_COVERAGE = 0.90
COVERAGE_ALPHA = 0.05  # coverage passes unless a two-sided binomial test rejects 90% at this level
MIN_COVERAGE_RUNS = 20  # fewer test runs cannot judge coverage

# Module attribute -> frozen value.
THRESHOLDS = {
    # Form selection (Functional-form discovery, Selection procedure).
    "tcpp.forms.select.MIN_JOBS": 3,
    "tcpp.forms.select.MIN_MACHINE_COUNTS": 3,
    "tcpp.forms.select.MIN_INSTANCES": 20,
    "tcpp.forms.select.STABILITY": 0.10,
    "tcpp.forms.select.BOOTSTRAP": 200,
    "tcpp.forms.select.ERROR_CAP": 10.0,
    "tcpp.model.MAX_FORMS": 5,
    "tcpp.model.MAX_CONSTANTS": 3,
    "tcpp.forms.library.MAX_COORDINATION_TERMS": 2,
    # Symbolic regression for the regime functions.
    "tcpp.forms.symbolic.MAX_COMPLEXITY": 15,
    "tcpp.forms.symbolic.UNARY": ("log", "exp", "relu"),
    "tcpp.forms.symbolic.BINARY": ("+", "-", "*", "/"),
    "tcpp.forms.expression.ADMISSIBLE_RANGE": 10.0,
    "tcpp.forms.expression.MONOTONE_TOLERANCE": 1e-6,
    "tcpp.forms.symbolic.MIN_HEAP_LEVELS": 2,  # added 2026-12-07, see CHANGES
    "tcpp.forms.symbolic.EQUIVALENCE_TOLERANCE": 1e-4,  # added 2026-12-07, see CHANGES
    "tcpp.fit.modular.SPILL_COST_MAX": 4.0,  # added 2026-12-08 after scoring, see CHANGES
    # Constrained graph discovery (milestone 6).
    "tcpp.graph.discovery.MIN_JOBS": 30,
    "tcpp.graph.discovery.DETERMINISTIC_R2": 0.99,
    "tcpp.graph.discovery.STABILITY": 0.7,
    "tcpp.graph.discovery.BOOTSTRAPS": 200,
    "tcpp.graph.discovery.ALPHA": 0.05,
    # Definitions the targets are measured against.
    "tcpp.query.queries.DEFAULT_TOLERANCE": 0.05,  # M_req: within 5% of unlimited-memory T
    "tcpp.design.profiling.INTERVAL_TARGET": 0.20,  # Phase C stops at +/-20%
    "tcpp.query.guards.SIZE_LIMIT": 10.0,
}


# Baselines. A split's best baseline is the one of BASELINES with the lowest MAPE over the
# split's test runs: one method for every job, as a practitioner would pick, not the best
# per job. Each runs as published: C3O with its own leave-one-out choice among its four
# models, Bellamy pretrained with C3O's runs. REPORTED_BASELINES, C3O's models alone, are
# scored beside them but never chosen as the best: choosing among them by test error is a
# choice C3O cannot make, and with about 20 test runs the least of several noisy errors is
# biased low. The black-box GBM is the correlational control, not a published method; it is
# in the set because leaving out the strongest in-distribution model would flatter TCPP.
BASELINES_FROZEN_ON = "2026-12-07"
BASELINES = ("ernest", "bell", "c3o", "bellamy", "black_box_gbm")
REPORTED_BASELINES = ("c3o_gbm", "c3o_optimistic")
# Memory baselines are reported only: milestone 3's memory target is absolute (<= 15%).
MEMORY_BASELINES = ("ks_plus_regression", "ruya", "ks_plus_segments")
# Added on 2026-12-08, AFTER every test split was scored, so that the two results no
# frozen baseline gives have a comparison: 90% intervals (jackknife+ around Ernest and KS+,
# 10-fold CV+ around C3O, LightGBM quantile regression on the black-box GBM's features) and
# the memory requirement (the same M_e scan for the runtime baselines that see M_e; Ruya's
# and KS+'s allocations as published). Reported only, never a split's best baseline; their
# settings are harness.INTERVAL_ALPHA and CONFORMAL_FOLDS and the black-box GBM's.
ADDED_BASELINES_ON = "2026-12-08"
ADDED_BASELINES = ("conformal_ernest", "conformal_c3o", "quantile_gbm", "conformal_ks_plus",
                   "quantile_gbm_memory")

BASELINE_SETTINGS = {
    "tcpp.eval.harness.GBM_SETTINGS": {
        "objective": "regression", "verbosity": -1, "num_leaves": 7, "min_data_in_leaf": 2,
        "min_data_in_bin": 1, "seed": 0, "deterministic": True, "force_row_wise": True,
        "num_threads": 1},
    "tcpp.eval.harness.GBM_ROUNDS": 100,
    "tcpp.eval.harness.C3O_GBM": (0.1, 1000),
    "tcpp.eval.harness.C3O_OPTIMISTIC_GBM": ((0.05, 300), (0.5, 50)),
    "tcpp.eval.harness.C3O_SEED": 0,
    "tcpp.eval.harness.BELL_NEIGHBOURS": 3,
    "tcpp.eval.harness.KS_PLUS_SEGMENTS": 4,
    "tcpp.eval.bellamy.ENCODING_DIM": 40,
    "tcpp.eval.bellamy.HIDDEN_DIM": 8,
    "tcpp.eval.bellamy.BATCH_SIZE": 64,
    "tcpp.eval.bellamy.EPOCHS": (2500, 2500),
    "tcpp.eval.bellamy.TRIALS": 12,
    "tcpp.eval.bellamy.GRID": {"dropout": (0.05, 0.1, 0.2), "lr": (0.1, 0.01, 0.001),
                               "weight_decay": (0.01, 0.001, 0.0001)},
    "tcpp.eval.bellamy.RUNGS": (1000, 2000),
    "tcpp.eval.bellamy.FINE_TUNE_LR": 0.001,
    "tcpp.eval.bellamy.FINE_TUNE_DECAY": 0.001,
    "tcpp.eval.bellamy.PATIENCE": 1000,
    "tcpp.eval.bellamy.STOP_BELOW": 5.0,
    "tcpp.eval.bellamy.TARGET_NOISE": 0.25,
    "tcpp.eval.bellamy.SEED": 0,
}


@dataclass(frozen=True)
class Change:
    date: str
    name: str
    old: object
    new: object
    reason: str


CHANGES: tuple[Change, ...] = (
    Change("2026-12-07", "tcpp.forms.symbolic.MIN_HEAP_LEVELS", None, 2,
           "New rule: a job is scored in the GC unit only if its runs span 2 executor "
           "memories. Jobs with one heap test size, not the regime; their logit errors "
           "(1.4-3.5) let a constant win half the bootstrap resamples. Training runs only."),
    Change("2026-12-07", "tcpp.forms.symbolic.EQUIVALENCE_TOLERANCE", None, 1e-4,
           "New rule: candidates equal up to constants on every row are one candidate; "
           "duplicates split bootstrap wins (GC top-form frequency 0.46). Training runs "
           "only. No test split had been scored."),
    Change("2026-12-08", "tcpp.fit.modular.SPILL_COST_MAX", None, 4.0,
           "New bound, AFTER every test split was scored: theta_4 at most 4 disk passes "
           "per spilled byte. Query 25's joins fitted 40-65 from 0.1 GiB of Phase A step 2 "
           "spill, a fixed cost per spilling task read as a cost per byte, and predicted "
           "16-40% slowdowns at full size where stages took 2-4% longer. Training runs "
           "only; chosen after seeing the regime split's errors (2 and 4 score the same). "
           "Scores before and after are both reported (ARCHITECTURE.md, Budget plan)."),
)


def frozen_values() -> dict[str, object]:
    """Every frozen constant: the thresholds and the baselines' settings."""
    return {**THRESHOLDS, **BASELINE_SETTINGS}


# Changes to the success targets, logged like threshold changes. ``name`` is
# "<milestone> <split> <metric>"; ``old`` is None for an added target.
TARGET_CHANGES: tuple[Change, ...] = (
    Change("2026-12-07", "4 * memory_coverage_p", None, COVERAGE_ALPHA,
           "Added: peak-memory 90% intervals are judged like runtime's, by a two-sided "
           "binomial test on every split with at least 20 runs. Before any test split was "
           "scored; development runs had shown 44-70% coverage, 84% after the memory fixes."),
)


def live_thresholds() -> dict[str, object]:
    """The value each frozen name has in the code now."""
    values = {}
    for name in frozen_values():
        module, attribute = name.rsplit(".", 1)
        values[name] = getattr(importlib.import_module(module), attribute)
    return values


def drifted() -> dict[str, tuple[object, object]]:
    """Frozen names whose live value differs: name -> (frozen, live)."""
    frozen = frozen_values()
    return {name: (frozen[name], value) for name, value in live_thresholds().items()
            if value != frozen[name]}


# Test runs.


def scorable(runs: pd.DataFrame) -> pd.Series:
    """Runs that may be scored as test data: evaluation runs started after the freeze."""
    return (runs["source"] == EVALUATION) & (runs["start_time"].astype(float) >= FROZEN_AT)


def check_test_runs(test: pd.DataFrame) -> None:
    bad = test.loc[~scorable(test), "run_id"].tolist()
    if bad:
        raise ValueError(f"{len(bad)} test runs are training or development runs, not "
                         f"evaluation runs collected after {FROZEN_ON}: {bad[:5]}")


# Success targets.


@dataclass(frozen=True)
class Target:
    milestone: int
    split: str  # an evaluation split name, "*" for every split, or "fit"
    metric: str
    low: float | None
    high: float | None
    why: str

    def passes(self, value: float) -> bool:
        if not np.isfinite(value):
            return False
        return ((self.low is None or value >= self.low)
                and (self.high is None or value <= self.high))


# Metrics: mape, median_ape and memory_mape as harness.evaluate reports them; the derived
# ones are computed by `derived`. Baselines are the ones each split can run.
TARGETS = (
    Target(2, "fit", "max_rhat", None, 1.01, "NUTS converged on every parameter"),
    Target(2, "fit", "min_ess", 400.0, None, "enough effective draws for 90% intervals"),
    Target(2, "fit", "divergent_share", None, 0.01, "the posterior geometry is sampled"),
    Target(2, "interpolation", "mape", None, 0.10, "Ernest and C3O report 5-15% here"),
    Target(2, "interpolation", "mape_minus_best_baseline", None, 0.02,
           "matches the correlational models where they are strong"),
    Target(2, "size", "mape", None, 0.20, "2-12x the largest training input"),
    Target(2, "size", "mape_over_best_baseline", None, 0.70,
           "the central claim: at least 30% less error when extrapolating size"),
    Target(2, "size", "worst_job_mape", None, 0.35, "no job's extrapolation collapses"),
    Target(3, "regime", "mape", None, 0.25, "runs that cross rho = 1 at large input"),
    Target(3, "regime", "mape_over_best_baseline", None, 0.50,
           "regime changes are where baselines fail most (Ernest: 127-187% on K-Means)"),
    Target(3, "regime", "memory_mape", None, 0.15, "peak executor memory"),
    Target(3, "memory_sweep", "median_m_req_error", None, 0.25,
           "M_req against the bisected knee, median over jobs"),
    Target(4, "*", "coverage_p", COVERAGE_ALPHA, None,
           "90% intervals cover about 90%: a binomial test does not reject it"),
    Target(4, "interpolation", "median_relative_width", None, 0.50,
           "coverage is not bought with width: about +/-25% at interpolation points"),
    Target(4, "*", "memory_coverage_p", COVERAGE_ALPHA, None,
           "90% peak-memory intervals cover about 90% too (added 2026-12-07)"),
    Target(5, "machine_type", "mape", None, 0.20, "a new machine type, calibration only"),
    Target(6, "cold_start_0", "mape", None, 0.30, "a new job from other jobs alone"),
    Target(6, "cold_start_4", "mape", None, 0.15, "the 15% profiling-cost threshold"),
    Target(7, "gpu_one_machine", "mape", None, 0.10, "step time within one machine"),
    Target(7, "gpu_two_machines", "mape", None, 0.20, "step time across the network"),
    Target(7, "gpu_one_machine", "memory_mape", None, 0.10, "peak GPU memory"),
)


def coverage_p(coverage: float, n: int, nominal: float = NOMINAL_COVERAGE) -> float:
    """p-value of a two-sided binomial test of the observed coverage against nominal."""
    if n < MIN_COVERAGE_RUNS or not np.isfinite(coverage):
        return float("nan")
    return float(binomtest(round(coverage * n), n, nominal).pvalue)


def derived(scores: dict[str, dict[str, float]]) -> dict[str, float]:
    """TCPP's metrics plus those defined against the baselines or the sample size."""
    own = dict(scores.get("tcpp", {}))
    baselines = [scores[label]["mape"] for label in BASELINES
                 if label in scores and np.isfinite(scores[label].get("mape", np.nan))]
    if baselines and "mape" in own:
        best = min(baselines)
        own["mape_over_best_baseline"] = own["mape"] / best if best > 0 else float("inf")
        own["mape_minus_best_baseline"] = own["mape"] - best
    if "coverage" in own and "n" in own:
        own["coverage_p"] = coverage_p(own["coverage"], int(own["n"]))
    if "memory_coverage" in own and "memory_n" in own:
        own["memory_coverage_p"] = coverage_p(own["memory_coverage"], int(own["memory_n"]))
    return own


@dataclass(frozen=True)
class Verdict:
    target: Target
    value: float

    @property
    def measured(self) -> bool:
        return bool(np.isfinite(self.value))

    @property
    def passed(self) -> bool:
        return self.target.passes(self.value)


def check(milestone: int, split: str, scores: dict[str, dict[str, float]]) -> list[Verdict]:
    """Verdicts for the milestone's targets on one split; NaN where a metric is missing."""
    values = derived(scores)
    return [Verdict(t, float(values.get(t.metric, np.nan))) for t in TARGETS
            if t.milestone == milestone and t.split in (split, "*")]
