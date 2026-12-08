"""Evaluation: the splits that each test one claim, baselines, metrics and ablations.

Baselines implemented here are the ones that need nothing beyond the runs table. Bellamy
(`tcpp.eval.bellamy`), DNNPerf (`tcpp.eval.dnnperf`), GPUMemNet (`tcpp.eval.gpumemnet`,
retrained on its public data) and TraPPM (`tcpp.eval.trappm`, its regressor retrained on
our runs) have their own modules; the last three predict the GPU runs table. QualX needs
its authors' model and data. Each is a class with ``fit(train)`` and ``predict(test)``,
which slots into ``evaluate``.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Protocol

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import nnls

from tcpp.eval import frozen
from tcpp.fit.modular import ModularFit
from tcpp.forms import library as lib
from tcpp.forms.catalog import REFERENCE, Forms
from tcpp.model import GiB, Job, Stage
from tcpp.query import forward as fwd
from tcpp.query import queries

# Split names, as `evaluate` and the frozen success targets use them.
SPLITS = ("interpolation", "size", "regime", "machine_type", "cold_start_0", "cold_start_2",
          "cold_start_4", "cold_start_8", "memory_sweep", "gpu_one_machine", "gpu_two_machines")
# Tier 0 columns of the runs table: what a run's configuration fixes before it starts. The
# job parameters (p_*) and data characteristics (d_*) are added per frame (`tier0_columns`).
# Shrinking spark.memory.fraction raised memory pressure in most Phase A step 2 runs, so a
# model without f_spark sees runs of equal size, machines and M_e whose times differ 2x.
CONFIG_FEATURES = (
    "s", "m", "M_e", "c_e", "e", "f_spark", "shuffle_partitions", "partition_bytes",
    "file_bytes", "c_h", "R_h", "B_disk", "B_net", "L_node", "L_net", "L_disk",
)


def tier0_columns(frame: pd.DataFrame, exclude: tuple[str, ...] = ()) -> list[str]:
    """The Tier 0 columns ``frame`` has, job parameters and data characteristics included."""
    columns = [c for c in CONFIG_FEATURES if c in frame]
    columns += sorted(c for c in frame if c.startswith(("p_", "d_")))
    return [c for c in columns if c not in exclude]


def tier0_matrix(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Those columns as floats; a run without one (another job's parameter) gets NaN.

    Gradient-boosted trees split on order alone, so no transform is applied.
    """
    return frame.reindex(columns=columns).to_numpy(float)


# Metrics


def mape(predicted, observed) -> float:
    predicted, observed = np.asarray(predicted, float), np.asarray(observed, float)
    return float(np.mean(np.abs(predicted - observed) / observed))


def median_ape(predicted, observed) -> float:
    predicted, observed = np.asarray(predicted, float), np.asarray(observed, float)
    return float(np.median(np.abs(predicted - observed) / observed))


def coverage(low, high, observed) -> float:
    low, high, observed = (np.asarray(v, float) for v in (low, high, observed))
    return float(np.mean((observed >= low) & (observed <= high)))


def memory_requirement_error(predicted: float, measured: float) -> float:
    return abs(predicted - measured) / measured


def profiling_cost_to_target(
    cumulative_su: np.ndarray,
    mape_after_run: np.ndarray,
    target: float = 0.15,
) -> float:
    """SU spent when MAPE first reaches the target; infinity if it never does."""
    hit = np.flatnonzero(np.asarray(mape_after_run) <= target)
    return float(np.asarray(cumulative_su)[hit[0]]) if hit.size else float("inf")


def deadline_regret(chosen_cost: float, best_cost: float) -> float:
    """Relative extra cost of the chosen configuration over the best feasible one."""
    return (chosen_cost - best_cost) / best_cost


# Splits. Each returns (train, test) run tables.


Split = tuple[pd.DataFrame, pd.DataFrame]


def interpolation_split(runs: pd.DataFrame, test_share: float = 0.25, seed: int = 0) -> Split:
    shuffled = runs.sample(frac=1.0, random_state=seed)
    cut = int(round(len(shuffled) * (1.0 - test_share)))
    return shuffled.iloc[:cut], shuffled.iloc[cut:]


def size_extrapolation_split(runs: pd.DataFrame, s_target: float) -> Split:
    """Train on inputs up to 8% of s_target; test above that, up to full size."""
    return _by_mask(runs, runs["s"] <= 0.08 * s_target)


def regime_extrapolation_split(
    runs: pd.DataFrame,
    max_pressure: pd.Series,
    large_input: float,
) -> Split:
    """Train on rho < 1 plus Phase A step 2; test on rho > 1 at large input."""
    calm = max_pressure < 1.0
    train = runs[calm | (runs["phase"] == "A2")]
    test = runs[~calm & (runs["s"] >= large_input) & (runs["phase"] != "A2")]
    return train, test


def machine_transfer_split(
    runs: pd.DataFrame,
    job_id: str,
    source_types: tuple[str, ...],
    profiled_on: str,
    target_type: str,
) -> Split:
    """All jobs on types A, B and the profiled job on A; test the same job on type C."""
    is_job = runs["job_id"] == job_id
    train = runs[(~is_job & runs["machine_type"].isin(source_types))
                 | (is_job & (runs["machine_type"] == profiled_on))]
    return train, runs[is_job & (runs["machine_type"] == target_type)]


def cold_start_split(runs: pd.DataFrame, job_id: str, n_runs: int, seed: int = 0) -> Split:
    """Other jobs plus ``n_runs`` of the new job; the rest of the new job is the test set."""
    is_job = runs["job_id"] == job_id
    target = runs[is_job].sample(frac=1.0, random_state=seed)
    return pd.concat([runs[~is_job], target.iloc[:n_runs]]), target.iloc[n_runs:]


def _by_mask(runs: pd.DataFrame, mask: pd.Series) -> Split:
    return runs[mask], runs[~mask]


# Baselines


class Baseline(Protocol):
    def fit(self, train: pd.DataFrame) -> Baseline: ...
    def predict(self, test: pd.DataFrame) -> np.ndarray: ...


def _ernest_design(frame: pd.DataFrame) -> np.ndarray:
    s = frame["s"].to_numpy(float) / GiB
    m = frame["m"].to_numpy(float)
    return np.column_stack([np.ones_like(s), s / m, np.log(m), m])


@dataclass
class Ernest:
    """theta_0 + theta_1 s/m + theta_2 log m + theta_3 m, by NNLS."""

    target: str = "T"
    coefficients: np.ndarray | None = None

    def fit(self, train):
        self.coefficients = nnls(_ernest_design(train), train[self.target].to_numpy(float))[0]
        return self

    def predict(self, test):
        return _ernest_design(test) @ self.coefficients


@dataclass
class ErnestGpu:
    """Ernest-style NNLS on GPU count: the multi-GPU scaling baseline."""

    coefficients: np.ndarray | None = None

    @staticmethod
    def _design(N):
        N = np.asarray(N, float)
        return np.column_stack([np.ones_like(N), 1.0 / N, np.log(N), N])

    def fit(self, N, T_step):
        self.coefficients = nnls(self._design(N), np.asarray(T_step, float))[0]
        return self

    def predict(self, N):
        return self._design(N) @ self.coefficients


# Baseline settings. They are frozen (frozen.BASELINE_SETTINGS), as the baselines are.
GBM_SETTINGS = {"objective": "regression", "verbosity": -1, "num_leaves": 7,
                "min_data_in_leaf": 2, "min_data_in_bin": 1, "seed": 0,
                "deterministic": True, "force_row_wise": True,
                # Dozens of rows: OpenMP spin-waiting makes the default ~500x slower.
                "num_threads": 1}
GBM_ROUNDS = 100
# C3O's GradientBoosting (learning rate, trees), and its optimistic model's GBM parts for
# the context and the speedup curve. C3O fixes no seed; the port uses C3O_SEED.
C3O_GBM = (0.1, 1000)
C3O_OPTIMISTIC_GBM = ((0.05, 300), (0.5, 50))
C3O_SEED = 0
BELL_NEIGHBOURS = 3
KS_PLUS_SEGMENTS = 4


def _train_gbm(features: np.ndarray, target: np.ndarray) -> lgb.Booster:
    return lgb.train(GBM_SETTINGS, lgb.Dataset(features, target, params={"verbose": -1}),
                     num_boost_round=GBM_ROUNDS)


@dataclass
class BlackBoxGbm:
    """The correlational control: one GBM per outcome on every Tier 0 column, in log space."""

    target: str = "T"
    exclude: tuple[str, ...] = ()  # Tier 0 columns left out
    log_target: bool = True
    columns: list[str] | None = None
    model: lgb.Booster | None = None

    def features(self, frame: pd.DataFrame) -> np.ndarray:
        return tier0_matrix(frame, self.columns or tier0_columns(frame, self.exclude))

    def fit(self, train):
        self.columns = tier0_columns(train, self.exclude)
        target = train[self.target].to_numpy(float)
        self.model = _train_gbm(self.features(train),
                                np.log(target) if self.log_target else target)
        return self

    def predict(self, test):
        predicted = self.model.predict(self.features(test))
        return np.exp(predicted) if self.log_target else predicted


# C3O (Will et al., 2021), ported from dos-group/c3o at 4ee5a4b (RuntimePrediction/): its
# four runtime models and its choice among them by leave-one-out error. Its features are
# the scale-out first, then the execution context; here the context is every Tier 0
# column but m, data size first, since C3O's Ernest takes its second feature as the
# problem size. C3O fits one predictor per job, on the median runtime of each repeated
# configuration.


def _c3o_gbm(learning_rate: float = C3O_GBM[0], n_estimators: int = C3O_GBM[1]):
    """C3O's GradientBoosting: standardized features, scikit-learn's GBM on runtime."""
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline([("ss", StandardScaler()),
                     ("gb", GradientBoostingRegressor(learning_rate=learning_rate,
                                                      n_estimators=n_estimators,
                                                      random_state=C3O_SEED))])


def _c3o_poly3():
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures

    return make_pipeline(PolynomialFeatures(3), LinearRegression())


def _c3o_linear():
    from sklearn.linear_model import LinearRegression

    return LinearRegression()


class _C3OErnest:
    """C3O's ErnestModel: 1, size / scale-out, log scale-out, scale-out, by NNLS."""

    @staticmethod
    def _design(X):
        scaleout, size = X[:, 0], X[:, 1]
        return np.c_[np.ones_like(scaleout), size / scaleout, np.log(scaleout), scaleout]

    def fit(self, X, y):
        self.coefficients = nnls(self._design(X), np.asarray(y, float))[0]
        return self

    def predict(self, X):
        return self._design(X) @ self.coefficients


class _C3OScaleOut:
    """C3O's SSModel: speedup over the smallest scale-out, from the largest group of runs
    that differ in scale-out alone; flat beyond the largest scale-out seen."""

    def __init__(self, regressor):
        self.regressor = regressor

    def fit(self, X, y):
        if X.shape[1] > 1:
            frame = pd.DataFrame(np.column_stack([X, y]))
            groups = frame.groupby(list(range(1, X.shape[1])), dropna=False)
            # C3O's sorted(groups, key=len)[-1]: of equally large groups, the last one.
            largest = sorted((group for _, group in groups), key=len)[-1]
            X, y = largest.iloc[:, [0]].to_numpy(), largest.iloc[:, -1].to_numpy()
        self.low, self.high = X.min(), X.max()
        self.regressor.fit(X, y)
        return self

    def predict(self, scaleout):
        base = self.regressor.predict(np.array([[self.low]]))
        runtime = self.regressor.predict(scaleout).astype(float)
        runtime[scaleout.ravel() > self.high] = self.regressor.predict(np.array([[self.high]]))[0]
        return runtime / base


class _C3OOptimistic:
    """C3O's OptimisticModel: the speedup curve times a model of the runtime projected to
    the smallest scale-out, fitted on the context alone."""

    def __init__(self, inputs, scaleout):
        self.inputs, self.scaleout = inputs, _C3OScaleOut(scaleout)

    def fit(self, X, y):
        self.scaleout.fit(X, y)
        projected = np.asarray(y, float) / self.scaleout.predict(X[:, [0]])
        self.inputs.fit(X[:, 1:] if X.shape[1] > 1 else X[:, [0]], projected)
        return self

    def predict(self, X):
        context = X[:, 1:] if X.shape[1] > 1 else X[:, [0]]
        return self.scaleout.predict(X[:, [0]]) * self.inputs.predict(context)


C3O_MODELS = {
    "basic_optimistic": lambda: _C3OOptimistic(_c3o_linear(), _c3o_poly3()),
    "optimistic_gbm": lambda: _C3OOptimistic(_c3o_gbm(*C3O_OPTIMISTIC_GBM[0]),
                                             _c3o_gbm(*C3O_OPTIMISTIC_GBM[1])),
    "gbm": _c3o_gbm,
    "ernest": _C3OErnest,
}


@dataclass
class C3O:
    """C3O's runtime predictor, or one of its models (``models``), fitted per job.

    With several models it picks, per job, the one with the lowest leave-one-out mean
    absolute error and refits it on all the job's configurations, as C3O's Predictor does.
    A test run of a job with no training runs gets NaN: C3O predicts only jobs it has runs
    of, and a baseline with a non-finite MAPE is left out of the frozen comparisons.
    """

    models: tuple[str, ...] = tuple(C3O_MODELS)
    fitted: dict = field(default_factory=dict)  # job -> (columns, model name, model)

    @staticmethod
    def _columns(frame: pd.DataFrame) -> list[str]:
        context = [c for c in tier0_columns(frame, exclude=("m",)) if frame[c].notna().all()]
        return ["m", *sorted(context, key=lambda c: c != "s")]

    @staticmethod
    def _by_job(frame: pd.DataFrame):
        if "job_id" not in frame:
            return [(None, frame)]
        return list(frame.groupby("job_id", sort=False))

    def _choose(self, X, y) -> str:
        if len(self.models) == 1 or len(y) < 3:
            return self.models[0]
        errors = {}
        for name in self.models:
            folds = []
            for i in range(len(y)):
                keep = np.arange(len(y)) != i
                model = C3O_MODELS[name]().fit(X[keep], y[keep])
                folds.append(abs(float(model.predict(X[[i]])[0]) - y[i]))
            errors[name] = float(np.mean(folds))
        return min(errors, key=errors.get)

    def fit(self, train):
        self.fitted = {}
        for job, rows in self._by_job(train):
            columns = self._columns(rows)
            medians = rows.groupby(columns, dropna=False)["T"].median().reset_index()
            X, y = medians[columns].to_numpy(float), medians["T"].to_numpy(float)
            name = self._choose(X, y)
            self.fitted[job] = columns, name, C3O_MODELS[name]().fit(X, y)
        return self

    def predict(self, test):
        test = test.reset_index(drop=True)
        predicted = np.full(len(test), np.nan)
        for job, rows in self._by_job(test):
            if job not in self.fitted:
                continue
            columns, _, model = self.fitted[job]
            predicted[rows.index] = model.predict(rows.reindex(columns=columns).to_numpy(float))
        return predicted

    def chosen(self) -> dict:
        """The model picked for each job."""
        return {job: name for job, (_, name, _) in self.fitted.items()}


def C3OGbm() -> C3O:  # noqa: N802 - kept as the baseline's name
    """C3O's GBM alone."""
    return C3O(models=("gbm",))


def C3OOptimistic() -> C3O:  # noqa: N802
    """C3O's optimistic model with GBM parts (OptimisticGradientBoosting) alone."""
    return C3O(models=("optimistic_gbm",))


@dataclass
class Bell:
    """Bell's selection: parametric Ernest or nearest-neighbor, picked by cross-validation."""

    neighbours: int = BELL_NEIGHBOURS
    parametric: Ernest | None = None
    train: pd.DataFrame | None = None
    use_parametric: bool = True

    def fit(self, train):
        self.train = train
        self.parametric = Ernest().fit(train)
        errors = {"parametric": [], "local": []}
        for i in range(len(train)):
            held, rest = train.iloc[[i]], train.drop(train.index[i])
            if len(rest) < 2:
                continue
            observed = held["T"].to_numpy(float)
            errors["parametric"].append(mape(Ernest().fit(rest).predict(held), observed))
            errors["local"].append(mape(self._local(rest, held), observed))
        if errors["parametric"]:
            self.use_parametric = np.mean(errors["parametric"]) <= np.mean(errors["local"])
        return self

    def _local(self, reference, query):
        known = np.log(reference[["s", "m"]].to_numpy(float))
        wanted = np.log(query[["s", "m"]].to_numpy(float))
        distances = np.linalg.norm(known[None] - wanted[:, None], axis=2)
        nearest = np.argsort(distances, axis=1)[:, : self.neighbours]
        return reference["T"].to_numpy(float)[nearest].mean(axis=1)

    def predict(self, test):
        if self.use_parametric:
            return self.parametric.predict(test)
        return self._local(self.train, test)


@dataclass
class PerJob:
    """A copy of ``prototype`` fitted to each job's runs alone.

    Ernest and Bell model one application from its own runs, as published; fitted to
    several jobs at once, they would average the jobs. A test run of a job with no
    training runs gets NaN, which leaves the baseline out of the frozen comparisons.
    """

    prototype: Baseline
    fitted: dict = field(default_factory=dict)  # job -> fitted copy

    @staticmethod
    def _jobs(frame: pd.DataFrame):
        if "job_id" not in frame:
            return [(None, frame)]
        return list(frame.groupby("job_id", sort=False))

    def fit(self, train):
        self.fitted = {job: copy.deepcopy(self.prototype).fit(rows)
                       for job, rows in self._jobs(train)}
        return self

    def predict(self, test):
        test = test.reset_index(drop=True)
        predicted = np.full(len(test), np.nan)
        for job, rows in self._jobs(test):
            if job in self.fitted:
                predicted[rows.index] = self.fitted[job].predict(rows)
        return predicted

    def predict_interval(self, test) -> dict[str, np.ndarray]:
        """The fitted copies' ``predict_interval``, per job; NaN for a job not fitted."""
        test = test.reset_index(drop=True)
        out = {q: np.full(len(test), np.nan) for q in ("p50", "lo", "hi")}
        for job, rows in self._jobs(test):
            if job in self.fitted:
                for q, values in self.fitted[job].predict_interval(rows).items():
                    out[q][rows.index] = values
        return out


@dataclass
class KsPlusMemory:
    """Peak-memory regression on input size, KS+ style."""

    coefficients: np.ndarray | None = None

    def fit(self, train):
        design = np.column_stack([np.ones(len(train)), train["s"].to_numpy(float) / GiB])
        self.coefficients = nnls(design, train["M_peak"].to_numpy(float))[0]
        return self

    def predict(self, test):
        design = np.column_stack([np.ones(len(test)), test["s"].to_numpy(float) / GiB])
        return design @ self.coefficients


@dataclass
class RuyaMemory:
    """Ruya-style: the linear memory model, raised by its worst under-prediction.

    Ruya models a job's total memory need across the cluster from its input size. With
    ``total`` it fits M_total, the sum of the executors' peaks (recorded from December
    2026), and predicts each executor's share, total / (m e), comparable with M_peak.
    Without it, it fits M_peak itself, the only memory leases 1-3 recorded.
    """

    total: bool = False
    model: KsPlusMemory | None = None
    margin: float = 0.0

    def _frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.total:
            return frame
        return frame[frame["M_total"].notna()].assign(M_peak=lambda f: f["M_total"])

    def fit(self, train):
        train = self._frame(train)
        self.model = KsPlusMemory().fit(train)
        self.margin = float(np.max(train["M_peak"].to_numpy(float) - self.model.predict(train)))
        return self

    def predict(self, test):
        need = self.model.predict(test) + max(self.margin, 0.0)
        if self.total:
            return need / (test["m"].to_numpy(float) * test["e"].to_numpy(float))
        return need


def _segment_peaks(times: np.ndarray, used: np.ndarray, k: int) -> np.ndarray:
    """Peak memory in each of k equal-time segments; an empty one keeps the last peak."""
    edges = np.linspace(times.min(), times.max(), k + 1)
    index = np.clip(np.searchsorted(edges, times, side="right") - 1, 0, k - 1)
    peaks = np.full(k, np.nan)
    for j in range(k):
        if (index == j).any():
            peaks[j] = used[index == j].max()
    for j in range(k):  # carry forward, then back for leading gaps
        if np.isnan(peaks[j]) and j > 0:
            peaks[j] = peaks[j - 1]
    for j in range(k - 2, -1, -1):
        if np.isnan(peaks[j]):
            peaks[j] = peaks[j + 1]
    return peaks


@dataclass
class KsPlusSegments:
    """KS+ (Bader et al., 2022): memory over time as k segments, each predicted from input.

    Each executor's memory series (the memory table, driver excluded) is cut into k
    segments of equal length. Per segment, a linear model of the peak on the executor's
    share of the input, s / (m e), is raised by its largest under-prediction in training,
    so the allocation is a step function over the run; the run's time is predicted the same
    way, which places the steps. ``predict`` gives the largest step, comparable with M_peak;
    `predict_steps` gives the whole function. Runs without samples are left out of fitting.
    """

    memory: pd.DataFrame
    k: int = KS_PLUS_SEGMENTS
    peaks: list[np.ndarray] | None = None  # per segment: (intercept, slope, offset)
    runtime: np.ndarray | None = None

    @staticmethod
    def _share(frame: pd.DataFrame) -> np.ndarray:
        return frame["s"].to_numpy(float) / GiB / (frame["m"].to_numpy(float)
                                                   * frame["e"].to_numpy(float))

    def fit(self, train):
        samples = self.memory[self.memory["run_id"].isin(train["run_id"])
                              & (self.memory["executor_id"] != "driver")]
        share = dict(zip(train["run_id"], self._share(train), strict=True))
        rows, targets = [], []
        for (run_id, _), series in samples.groupby(["run_id", "executor_id"]):
            if len(series) < 2:
                continue
            rows.append(share[run_id])
            targets.append(_segment_peaks(series["time"].to_numpy(float),
                                          series["used"].to_numpy(float), self.k))
        if not rows:
            raise ValueError("no executor has two or more memory samples to fit")
        x, y = np.asarray(rows), np.vstack(targets)
        design = np.column_stack([np.ones_like(x), x])
        self.peaks = []
        for j in range(self.k):
            coefficients = nnls(design, y[:, j])[0]
            offset = max(float(np.max(y[:, j] - design @ coefficients)), 0.0)
            self.peaks.append(np.array([*coefficients, offset]))
        timed = np.column_stack([np.ones(len(train)), self._share(train)])
        self.runtime = nnls(timed, train["T"].to_numpy(float))[0]
        return self

    def predict_steps(self, test) -> tuple[np.ndarray, np.ndarray]:
        """(segment ends in seconds from the start, memory per segment), each (runs, k)."""
        x = self._share(test)
        memory = np.column_stack([a + b * x + offset for a, b, offset in self.peaks])
        T = self.runtime[0] + self.runtime[1] * x
        ends = T[:, None] * np.arange(1, self.k + 1)[None] / self.k
        return ends, memory

    def predict(self, test):
        return self.predict_steps(test)[1].max(axis=1)


# Baselines added on 2026-12-08, after every test split was scored (frozen.ADDED_BASELINES):
# a comparison for the two results no frozen baseline gives, 90% intervals and the memory
# requirement. Reported beside the frozen set, never its best baseline.

INTERVAL_ALPHA = 0.1  # 90% intervals, as TCPP's
CONFORMAL_FOLDS = 10  # CV+ folds for baselines too slow to refit once per training run
_TINY = 1e-9  # floor before taking logs of a prediction


def _order_statistic(values: np.ndarray, rank: int) -> np.ndarray:
    """The rank-th smallest (1-based) of each column; -inf below 1 and +inf above n."""
    n = values.shape[0]
    if rank < 1:
        return np.full(values.shape[1], -np.inf)
    if rank > n:
        return np.full(values.shape[1], np.inf)
    return np.sort(values, axis=0)[rank - 1]


@dataclass
class Conformal:
    """Jackknife+ or CV+ intervals (Barber et al., 2021) around a point baseline.

    The prototype is refitted with each fold of the training runs left out (one run per
    fold for jackknife+, ``folds`` = None). A held-out run's residual is its absolute log
    error under the model that did not see it. For a test run, the interval runs from the
    ⌊α(n+1)⌋-th smallest of (each model's log prediction − the residuals of the runs it
    left out) to the ⌈(1−α)(n+1)⌉-th smallest of the same plus the residuals. Coverage is
    at least 1 − 2α, and close to 1 − α in practice, when test runs are exchangeable with
    training runs; extrapolation breaks that, which is what the comparison tests. The
    point prediction is the prototype fitted to every training run.
    """

    prototype: Baseline
    target: str = "T"
    folds: int | None = None
    alpha: float = INTERVAL_ALPHA
    n_jobs: int = 1
    seed: int = 0
    full: Baseline | None = None
    members: list = field(default_factory=list)
    fold_of: np.ndarray | None = None
    residuals: np.ndarray | None = None

    def fit(self, train):
        train = train.reset_index(drop=True)
        n = len(train)
        k = n if self.folds is None else min(self.folds, n)
        self.fold_of = np.random.default_rng(self.seed).permutation(np.arange(n) % k)
        parts = [train[self.fold_of != j] for j in range(k)] + [train]
        if self.n_jobs == 1:
            fitted = [copy.deepcopy(self.prototype).fit(part) for part in parts]
        else:
            from joblib import Parallel, delayed

            fitted = Parallel(n_jobs=self.n_jobs)(
                delayed(lambda p: copy.deepcopy(self.prototype).fit(p))(part)
                for part in parts)
        self.members, self.full = fitted[:k], fitted[k]
        held = np.empty(n)
        for j, member in enumerate(self.members):
            mask = self.fold_of == j
            held[mask] = np.log(np.maximum(member.predict(train[mask]), _TINY))
        self.residuals = np.abs(np.log(train[self.target].to_numpy(float)) - held)
        return self

    def predict(self, test):
        return self.full.predict(test)

    def predict_interval(self, test) -> dict[str, np.ndarray]:
        log_members = np.stack([np.log(np.maximum(m.predict(test), _TINY))
                                for m in self.members])
        per_run = log_members[self.fold_of]  # (training runs, test runs)
        n = len(self.residuals)
        low = _order_statistic(per_run - self.residuals[:, None],
                               int(np.floor(self.alpha * (n + 1))))
        high = _order_statistic(per_run + self.residuals[:, None],
                                int(np.ceil((1 - self.alpha) * (n + 1))))
        return {"p50": np.asarray(self.predict(test), float), "lo": np.exp(low),
                "hi": np.exp(high)}


@dataclass
class QuantileGbm:
    """LightGBM quantile regression on the black-box GBM's features, in log space.

    Three models, at α/2, 0.5 and 1 − α/2, with the black-box GBM's settings but the
    quantile objective; crossed quantiles are sorted per run.
    """

    target: str = "T"
    alpha: float = INTERVAL_ALPHA
    exclude: tuple[str, ...] = ()
    columns: list[str] | None = None
    boosters: dict = field(default_factory=dict)

    def fit(self, train):
        self.columns = tier0_columns(train, self.exclude)
        x = tier0_matrix(train, self.columns)
        y = np.log(train[self.target].to_numpy(float))
        self.boosters = {
            q: lgb.train({**GBM_SETTINGS, "objective": "quantile", "alpha": q},
                         lgb.Dataset(x, y, params={"verbose": -1}),
                         num_boost_round=GBM_ROUNDS)
            for q in (self.alpha / 2, 0.5, 1 - self.alpha / 2)}
        return self

    def predict(self, test):
        return self.predict_interval(test)["p50"]

    def predict_interval(self, test) -> dict[str, np.ndarray]:
        x = tier0_matrix(test, self.columns)
        low, mid, high = np.sort(np.stack([self.boosters[q].predict(x)
                                           for q in sorted(self.boosters)]), axis=0)
        return {"p50": np.exp(mid), "lo": np.exp(low), "hi": np.exp(high)}


def interval_scores(p50, low, high, observed, alpha: float = INTERVAL_ALPHA) -> dict:
    """MAPE, coverage, median relative width and mean relative interval score.

    The interval score (Gneiting and Raftery, 2007) is the width plus 2/α times how far
    the observation falls outside, so neither narrow intervals that miss nor wide ones
    that cover win by themselves; here divided by the observation, lower is better.
    """
    p50, low, high, y = (np.asarray(v, float) for v in (p50, low, high, observed))
    outside = np.maximum(low - y, 0.0) + np.maximum(y - high, 0.0)
    return {"n": float(len(y)), "mape": mape(p50, y), "coverage": coverage(low, high, y),
            "median_relative_width": float(np.median((high - low) / p50)),
            "interval_score": float(np.mean(((high - low) + 2.0 / alpha * outside) / y))}


def baseline_memory_requirement(
    model: Baseline,
    config: pd.DataFrame,
    floor_bytes: float,
    tolerance: float = 0.05,
    points: int = 200,
) -> float:
    """A fitted runtime baseline's answer to TCPP's memory-requirement query.

    ``config`` is one run's row. Its runtime is predicted at executor memories on a log
    grid from ``floor_bytes`` to 16 times its own M_e (standing in for unlimited memory,
    as `queries.memory_requirement` does) at f_spark 0.6, and the answer is the smallest
    grid value from which every larger one predicts at most ``tolerance`` above the
    unlimited-memory runtime. A baseline blind to M_e (Ernest, Bell) answers the floor.
    """
    row = config.iloc[[0]]
    grid = np.geomspace(floor_bytes, 16.0 * float(row["M_e"].iloc[0]), points)
    rows = pd.concat([row] * points, ignore_index=True).assign(M_e=grid, f_spark=0.6)
    T = np.asarray(model.predict(rows), float)
    slow = np.nonzero(~(T <= (1.0 + tolerance) * T[-1]))[0]
    return float(grid[slow.max() + 1]) if len(slow) else float(grid[0])


# The model under test


def predict_runs(post: fwd.Posterior, cfgs, n_samples: int = 400, seed: int = 0) -> dict:
    """P50 and 90% interval of T and M_peak for each config."""
    out = fwd.run(post, cfgs, n_samples, seed)
    report = {}
    for name in ("T", "M_peak"):
        low, median, high = np.quantile(out[name], [0.05, 0.5, 0.95], axis=1)
        report[name] = {"p50": median, "lo": low, "hi": high}
    return report


@dataclass
class SplitReport:
    name: str
    scores: dict[str, dict[str, float]]
    verdicts: list[frozen.Verdict] = field(default_factory=list)


def evaluate(
    name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    tcpp_predict: Callable[[pd.DataFrame], dict],
    baselines: dict[str, Baseline] | None = None,
    final: bool = False,
) -> SplitReport:
    """Score TCPP and each baseline on one split, overall and for the worst job.

    ``final`` scores a split for the record: every test run must be an evaluation run
    collected after the freeze (`frozen.check_test_runs`), ``baselines`` must hold the
    frozen set (`frozen_baselines`; others, such as `reported_baselines`, are scored
    beside it), and the report carries the verdicts of the frozen success targets for
    every milestone.
    """
    if final:
        frozen.check_test_runs(test)
        check_frozen_baselines(baselines)
    observed = test["T"].to_numpy(float)
    predicted = tcpp_predict(test)
    T = predicted["T"]
    scores = {"tcpp": {
        "n": float(len(test)),
        "mape": mape(T["p50"], observed),
        "median_ape": median_ape(T["p50"], observed),
        "coverage": coverage(T["lo"], T["hi"], observed),
        "median_relative_width": float(np.median((np.asarray(T["hi"]) - np.asarray(T["lo"]))
                                                 / np.asarray(T["p50"]))),
    }}
    if "job_id" in test:
        errors = np.abs(np.asarray(T["p50"]) - observed) / observed
        scores["tcpp"]["worst_job_mape"] = float(
            pd.Series(errors, index=test.index).groupby(test["job_id"]).mean().max())
    if "M_peak" in predicted and test["M_peak"].notna().all():
        memory = predicted["M_peak"]
        scores["tcpp"]["memory_mape"] = mape(memory["p50"], test["M_peak"])
        scores["tcpp"]["memory_coverage"] = coverage(memory["lo"], memory["hi"], test["M_peak"])
        scores["tcpp"]["memory_n"] = float(len(test))
    for label, model in (baselines or default_baselines()).items():
        fitted = model.fit(train)
        scores[label] = {"mape": mape(fitted.predict(test), observed),
                         "median_ape": median_ape(fitted.predict(test), observed)}
    verdicts = ([v for milestone in sorted({t.milestone for t in frozen.TARGETS})
                 for v in frozen.check(milestone, name, scores)] if final else [])
    return SplitReport(name, scores, verdicts)


def default_baselines() -> dict[str, Baseline]:
    return {
        "ernest": PerJob(Ernest()),
        "bell": PerJob(Bell()),
        "c3o": C3O(),
        "c3o_gbm": C3OGbm(),
        "c3o_optimistic": C3OOptimistic(),
        "black_box_gbm": BlackBoxGbm(),
    }


def frozen_baselines(corpus: pd.DataFrame) -> dict[str, Baseline]:
    """The frozen baseline set (`frozen.BASELINES`), each as published.

    ``corpus`` is C3O's runs (`experiments/external.py`, `c3o_corpus`), which Bellamy
    pretrains on, as published.
    """
    from tcpp.eval.bellamy import Bellamy

    _check_corpus(corpus)
    made = {"ernest": PerJob(Ernest()), "bell": PerJob(Bell()), "c3o": C3O(),
            "bellamy": Bellamy(corpus=corpus), "black_box_gbm": BlackBoxGbm()}
    assert tuple(made) == frozen.BASELINES
    return made


def reported_baselines() -> dict[str, Baseline]:
    """C3O's models alone: reported beside the frozen set, never its best baseline."""
    made = {"c3o_gbm": C3OGbm(), "c3o_optimistic": C3OOptimistic()}
    assert tuple(made) == frozen.REPORTED_BASELINES
    return made


def _check_corpus(corpus: pd.DataFrame | None) -> None:
    if corpus is None or not len(corpus) or not (
            corpus["job_id"].astype(str).str.startswith("c3o_").any()):
        raise ValueError("Bellamy pretrains with C3O's runs: pass "
                         "experiments/external.py's c3o_corpus()")


# The fields that configure a baseline, as opposed to what fitting sets.
_SETTING_FIELDS = ("target", "exclude", "log_target", "models", "neighbours", "epochs",
                   "trials", "rungs", "seed")


def check_frozen_baselines(baselines: dict[str, Baseline] | None) -> None:
    """Raise unless ``baselines`` holds every frozen baseline, configured as frozen."""
    baselines = baselines or {}
    missing = [label for label in frozen.BASELINES if label not in baselines]
    if missing:
        raise ValueError(f"final scoring needs the frozen baselines (frozen_baselines); "
                         f"missing: {missing}")
    wanted = frozen_baselines(getattr(baselines["bellamy"], "corpus", None))
    for label in frozen.BASELINES:
        given, expected = baselines[label], wanted[label]
        if isinstance(given, PerJob) and isinstance(expected, PerJob):
            given, expected = given.prototype, expected.prototype
        changed = [name for name in _SETTING_FIELDS
                   if getattr(given, name, None) != getattr(expected, name, None)]
        if type(given) is not type(expected) or changed:
            raise ValueError(f"baseline {label} differs from the frozen one: "
                             f"{type(given).__name__} {changed}")


def all_baselines(corpus: pd.DataFrame | None = None) -> dict[str, Baseline]:
    """The default baselines and Bellamy, for the evaluation proper.

    Bellamy pretrains a network per algorithm (12 trials of up to 2,500 epochs), minutes
    each, so `evaluate` does not run it by default. ``corpus`` adds other contexts' runs
    to its pretraining, such as C3O's (`experiments/external.py`, `c3o_corpus`).
    """
    from tcpp.eval.bellamy import Bellamy

    return {**default_baselines(), "bellamy": Bellamy(corpus=corpus)}


def gpu_baselines(graphs=None, external_root=None, trappm_graphs=None) -> dict[str, Baseline]:
    """The GPU baselines, each predicting one column of the GPU runs table.

    DNNPerf and TraPPM are one model per outcome: step time (T_step) and peak GPU memory
    (G_peak), trained on the runs given to ``fit``. ``graphs`` maps a run's row to its
    training graph for DNNPerf (default: traced from its model on CPU fake tensors,
    `dnnperf_graph.row_graph`), ``trappm_graphs`` to its ONNX graph for TraPPM (default
    `trappm.row_graph`). GPUMemNet predicts G_peak's bin and trains on its public
    datasets, not on the runs it is given. Its data and TraPPM's autoencoder are under
    ``external_root`` (default results/external; `experiments/external.py` fetches them).
    """
    from tcpp.eval.dnnperf import DNNPerf
    from tcpp.eval.gpumemnet import GPUMemNet
    from tcpp.eval.trappm import TraPPM

    extra = {} if graphs is None else {"graphs": graphs}
    root = {} if external_root is None else {"root": external_root}
    onnx = {} if trappm_graphs is None else {"graphs": trappm_graphs}
    return {"dnnperf_step": DNNPerf(target="T_step", **extra),
            "dnnperf_memory": DNNPerf(target="G_peak", **extra),
            "gpumemnet": GPUMemNet(**root),
            "trappm_step": TraPPM(target="T_step", **root, **onnx),
            "trappm_memory": TraPPM(target="G_peak", **root, **onnx)}


def report_by_family(
    runs: pd.DataFrame,
    predicted: np.ndarray,
) -> dict[str, float]:
    """MAPE per workload family, since gains are expected to differ across them."""
    frame = runs.assign(predicted=predicted)
    return {
        family: mape(group["predicted"], group["T"]) for family, group in frame.groupby("family")
    }


def calibration_ok(value: float, n: int) -> bool:
    """Coverage consistent with 90% at n test runs (the frozen milestone-4 rule)."""
    return frozen.coverage_p(value, n) >= frozen.COVERAGE_ALPHA


# Ablations


ABLATIONS = (
    "no_regime", "generic_functions", "whole_job", "no_tiers", "no_cross_job_priors",
    "no_phase_a2", "reference_forms", "single_form", "forms_per_family",
)


def forms_for_split(
    tables: dict[str, tuple],
    train_runs: pd.DataFrame,
    test_job: str | None = None,
    group_by: str = "operator",
    **options,
) -> Forms:
    """Form discovery on one split's training runs only, leaving out the test job.

    ``tables`` maps job id to (job, runs, stages, tasks). Discovery must be rerun per split:
    forms selected with the test runs in view would make extrapolation results optimistic.
    """
    from tcpp.fit.data import build_fit_data
    from tcpp.forms.select import discover

    allowed = set(train_runs["run_id"])
    datasets = []
    for job_id, (job, runs, stages, tasks) in tables.items():
        if job_id == test_job:
            continue
        kept = runs[runs["run_id"].isin(allowed)]
        if len(kept) >= 2:
            datasets.append(build_fit_data(job, kept, stages, tasks))
    return discover(datasets, group_by=group_by, **options)


def ablate_forms(forms: Forms, kind: str, tables=None, train_runs=None, test_job=None) -> Forms:
    """The form ablations: reference forms only, single best form, or forms per family."""
    if kind == "reference_forms":
        return REFERENCE
    if kind == "single_form":
        return forms.single()
    if kind == "forms_per_family":
        return forms_for_split(tables, train_runs, test_job, group_by="family")
    raise ValueError(f"unknown form ablation {kind!r}")


def no_regime(fit: ModularFit) -> ModularFit:
    """Set h = 0 and hold g constant: spill, recomputation and GC response all go."""
    params = {name: np.array(value, copy=True) for name, value in fit.params.items()}
    params["lam"][:] = 0.0
    params["theta_r"][:] = 0.0
    params["gamma1"] = np.array(0.0)
    params["gamma2"] = np.array(0.0)
    # Regime expressions would keep their response, so the ablation drops them too.
    forms = replace(fit.forms, units=tuple(
        u for u in fit.forms.units if u.node not in (lib.GC, lib.SPILL)))
    return ModularFit(params, fit.pinned, {**fit.diagnostics, "ablation": "no_regime"}, forms,
                      fit.choice, fit.off)


def without_phase_a2(runs: pd.DataFrame) -> pd.DataFrame:
    return runs[runs["phase"] != "A2"]


def whole_job_tables(
    job: Job,
    runs: pd.DataFrame,
    stages: pd.DataFrame,
) -> tuple[Job, pd.DataFrame]:
    """Collapse every stage into one, for the whole-job ablation."""
    grouped = stages.groupby("run_id")
    rows = pd.DataFrame({
        "run_id": list(grouped.groups),
        "stage_signature": "job",
        "iteration": 0,
        "parent_signatures": [[] for _ in grouped.groups],
        "stage_type": "job",
        "reads_cache": grouped["reads_cache"].any().to_numpy(),
        "submission_time": 0.0,
        "V_read": grouped["V_read"].sum().to_numpy(),
        "V_shuffle_read": grouped["V_shuffle_read"].sum().to_numpy(),
        "V_in": grouped["V_in"].sum().to_numpy(),
        "V_sh": grouped["V_sh"].sum().to_numpy(),
        "V_out": grouped["V_out"].sum().to_numpy(),
        "remote_shuffle_bytes": grouped["remote_shuffle_bytes"].sum().to_numpy(),
        "n": grouped["n"].sum().to_numpy(),
        "S_memory": grouped["S_memory"].sum().to_numpy(),
        "S": grouped["S"].sum().to_numpy(),
        "g": grouped["g"].mean().to_numpy(),
        "compute_time": grouped["compute_time"].sum().to_numpy(),
        "W_p95": grouped["W_p95"].max().to_numpy(),
        "T_k": grouped["T_k"].sum().to_numpy(),
        "C": grouped["C"].max().to_numpy(),
        "cpu_util": grouped["cpu_util"].mean().to_numpy(),
    })
    collapsed = Job(job.job_id, job.family, (
        Stage("job", kind="fixed", stage_type="job", writes_shuffle=True, writes_output=True,
              reads_cache=job.cached, fixed_tasks=int(rows["n"].iloc[0])),
    ), job.features, job.cached)
    return collapsed, rows


def run_level_nodes(runs: pd.DataFrame, stages: pd.DataFrame) -> pd.DataFrame:
    """Add per-run totals of the mediators, for the generic-functions ablation."""
    grouped = stages.groupby("run_id")
    return runs.assign(
        V_total=runs["run_id"].map(grouped["V_in"].sum()),
        S_total=runs["run_id"].map(grouped["S"].sum()),
        g_mean=runs["run_id"].map(grouped["g"].mean()),
    )


MEDIATORS = ("V_total", "S_total", "g_mean")


@dataclass
class GenericNodes:
    """The generic-functions ablation: the same graph, with a GBM at each node.

    Tier 1 and 2 nodes are learned from Tier 0; T from Tier 0 plus those mediators. Prediction
    feeds predicted mediators forward, so only the functional forms differ from TCPP.
    Works on run-level totals, from ``run_level_nodes``.
    """

    mediators: dict[str, lgb.Booster] | None = None
    outcome: lgb.Booster | None = None
    columns: list[str] | None = None

    def _tier0(self, frame):
        return tier0_matrix(frame, self.columns)

    def fit(self, train):
        self.columns = tier0_columns(train)
        tier0 = self._tier0(train)
        self.mediators = {
            name: _train_gbm(tier0, np.log1p(train[name].to_numpy(float))) for name in MEDIATORS
        }
        observed = np.column_stack([np.log1p(train[name].to_numpy(float)) for name in MEDIATORS])
        self.outcome = _train_gbm(np.column_stack([tier0, observed]),
                                  np.log(train["T"].to_numpy(float)))
        return self

    def predict(self, test):
        tier0 = self._tier0(test)
        predicted = np.column_stack([self.mediators[name].predict(tier0) for name in MEDIATORS])
        return np.exp(self.outcome.predict(np.column_stack([tier0, predicted])))


def memory_requirement_scores(
    post: fwd.Posterior,
    cfgs,
    measured: np.ndarray,
    n_samples: int = 200,
) -> dict[str, float]:
    """Mean error of both M_req answers against the swept ground truth."""
    tolerance, zero_spill = [], []
    for cfg, truth in zip(cfgs, measured, strict=True):
        answer = queries.memory_requirement(post, cfg, n_samples=n_samples)
        tolerance.append(memory_requirement_error(answer.tolerance_bytes, truth))
        zero_spill.append(memory_requirement_error(answer.zero_spill_bytes, truth))
    return {"tolerance": float(np.mean(tolerance)), "zero_spill": float(np.mean(zero_spill))}


