"""What was fixed before any test split is scored (ARCHITECTURE.md, Evaluation plan: Freeze).

Three things are frozen:

- **Thresholds**: every constant that decides which forms, edges or runs discovery keeps.
  tests/test_frozen.py fails when a live constant differs from THRESHOLDS, so none can
  change silently: a change needs an entry in CHANGES and in ARCHITECTURE.md.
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

from tscm.collect.store import EVALUATION

FROZEN_ON = "2026-12-07"
FROZEN_AT = pd.Timestamp("2026-12-07T02:15:00Z").timestamp()  # runs table start_time, seconds
NOMINAL_COVERAGE = 0.90
COVERAGE_ALPHA = 0.05  # coverage passes unless a two-sided binomial test rejects 90% at this level
MIN_COVERAGE_RUNS = 20  # fewer test runs cannot judge coverage

# Module attribute -> frozen value.
THRESHOLDS = {
    # Form selection (Functional-form discovery, Selection procedure).
    "tscm.forms.select.MIN_JOBS": 3,
    "tscm.forms.select.MIN_MACHINE_COUNTS": 3,
    "tscm.forms.select.MIN_INSTANCES": 20,
    "tscm.forms.select.STABILITY": 0.10,
    "tscm.forms.select.BOOTSTRAP": 200,
    "tscm.forms.select.ERROR_CAP": 10.0,
    "tscm.model.MAX_FORMS": 5,
    "tscm.model.MAX_CONSTANTS": 3,
    "tscm.forms.library.MAX_COORDINATION_TERMS": 2,
    # Symbolic regression for the regime functions.
    "tscm.forms.symbolic.MAX_COMPLEXITY": 15,
    "tscm.forms.symbolic.UNARY": ("log", "exp", "relu"),
    "tscm.forms.symbolic.BINARY": ("+", "-", "*", "/"),
    "tscm.forms.expression.ADMISSIBLE_RANGE": 10.0,
    "tscm.forms.expression.MONOTONE_TOLERANCE": 1e-6,
    # Constrained graph discovery (milestone 6).
    "tscm.graph.discovery.MIN_JOBS": 30,
    "tscm.graph.discovery.DETERMINISTIC_R2": 0.99,
    "tscm.graph.discovery.STABILITY": 0.7,
    "tscm.graph.discovery.BOOTSTRAPS": 200,
    "tscm.graph.discovery.ALPHA": 0.05,
    # Definitions the targets are measured against.
    "tscm.query.queries.DEFAULT_TOLERANCE": 0.05,  # M_req: within 5% of unlimited-memory T
    "tscm.design.profiling.INTERVAL_TARGET": 0.20,  # Phase C stops at +/-20%
    "tscm.query.guards.SIZE_LIMIT": 10.0,
}


@dataclass(frozen=True)
class Change:
    date: str
    name: str
    old: object
    new: object
    reason: str


CHANGES: tuple[Change, ...] = ()


def live_thresholds() -> dict[str, object]:
    """The value each frozen name has in the code now."""
    values = {}
    for name in THRESHOLDS:
        module, attribute = name.rsplit(".", 1)
        values[name] = getattr(importlib.import_module(module), attribute)
    return values


def drifted() -> dict[str, tuple[object, object]]:
    """Frozen names whose live value differs: name -> (frozen, live)."""
    return {name: (THRESHOLDS[name], value) for name, value in live_thresholds().items()
            if value != THRESHOLDS[name]}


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
    """The TSCM's metrics plus those defined against the baselines or the sample size."""
    own = dict(scores.get("tscm", {}))
    baselines = [s["mape"] for label, s in scores.items()
                 if label != "tscm" and np.isfinite(s.get("mape", np.nan))]
    if baselines and "mape" in own:
        best = min(baselines)
        own["mape_over_best_baseline"] = own["mape"] / best if best > 0 else float("inf")
        own["mape_minus_best_baseline"] = own["mape"] - best
    if "coverage" in own and "n" in own:
        own["coverage_p"] = coverage_p(own["coverage"], int(own["n"]))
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
