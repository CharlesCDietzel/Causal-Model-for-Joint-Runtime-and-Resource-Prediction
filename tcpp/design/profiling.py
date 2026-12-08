"""Profiling phases A, B and C, for Spark and GPU jobs.

The key idea: memory pressure is a ratio, so shrinking Spark's unified memory pool at a
small input reaches the spill and GC regimes of a full-size run without paying for one.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from tcpp.model import SPARK_RESERVED, GiB, MiB

DEFAULT_FRACTIONS = (0.005, 0.01, 0.02)
# Step 2 pressures: one point below 1 pins the spill threshold from the no-spill side.
PRESSURE_TARGETS = (0.8, 1.25, 2.0, 4.0)
# Step 2's smaller heaps, besides the generous one, so rho and M_e/M_base vary apart. Two
# heaps (32 and 2 GiB) could not tell whether GC rises with rho or only with a smaller
# heap: four levels can. A level below a job's user-memory floor is skipped.
SMALL_EXECUTOR_MEMORIES = (8 * GiB, 4 * GiB, 2 * GiB)
PAGE_SIZE = 1 * MiB  # spark.buffer.pageSize, fixed so measured W ignores memory settings
MIN_TASK_PAGES = 4  # pool share per task below which sorters fail instead of spilling
# User memory, (1 - f_spark)(M_e - 300 MB), per concurrent task, below which a job's step 2
# runs die of heap exhaustion instead of spilling. The default is K-Means': at 2 GiB
# executors (lease de0a4ca6) it died at 133 and 196 MiB per task and survived at 164-205,
# so its floor is 1.3 x the largest failure. A job with no failures has the smallest user
# memory it ran with, rounded down: a floor the evidence supports, though the true one may
# be lower.
MIN_USER_MEMORY_PER_TASK = 256 * MiB
USER_MEMORY_FLOORS = {
    "kmeans": 256 * MiB,
    "kmeans_disk": 256 * MiB,  # MLlib's K-Means as well; died at 133 MiB per task
    "sort": 159 * MiB,  # every run at 159.7-209 MiB per task succeeded
    "aggregate": 182 * MiB,  # 182.3-213
    "aggregate_zipf": 182 * MiB,  # the same job on another key, not run at 2 GiB
    "join": 150 * MiB,  # 151.0-208
}
INTERVAL_TARGET = 0.20  # stop Phase C once the 90% interval is within +/-20%
GPU_WARMUP_STEPS = 10
GPU_MEASURED_STEPS = 50


@dataclass(frozen=True)
class PlannedRun:
    phase: str
    input_fraction: float
    machines: int
    executor_memory: float | None = None
    memory_fraction: float | None = None  # spark.memory.fraction; None keeps Spark's 0.6
    note: str = ""


def phase_a_step1(
    generous_memory: float,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
) -> list[PlannedRun]:
    """One machine at three input fractions with plenty of memory: Tier 1, omega_1, M_base."""
    return [
        PlannedRun("A", fraction, 1, generous_memory, note="single-machine profile")
        for fraction in fractions
    ]


def memory_for_pressure(rho: float, W: float, C: float, c_e: int, f_spark: float = 0.6) -> float:
    """M_e reaching a target pressure: rho = (c_e W + C) / (f_spark (M_e - 300 MB)).

    ``c_e`` is the tasks running at once per executor: c_e itself when the stage fills
    every slot, as on one machine, and `tier2.concurrent_tasks` when it does not.

    Not used by Phase A step 2, which shrinks f_spark instead (see `fraction_for_pressure`).
    """
    return SPARK_RESERVED + (c_e * W + C) / (rho * f_spark)


def fraction_for_pressure(rho: float, W: float, C: float, c_e: int, M_e: float) -> float:
    """spark.memory.fraction reaching a target pressure at fixed executor memory M_e.

    ``c_e`` is the tasks running at once per executor, as in `memory_for_pressure`.
    How Phase A step 2 reaches rho. Shrinking M_e instead would also shrink user memory,
    (1 - f_spark)(M_e - 300 MB), which holds what the unified pool does not, such as the
    Parquet row group each task is reading; on Chameleon, M_e-shrunk runs died of
    OutOfMemoryError there before the pool could spill. Shrinking f_spark reaches the
    same rho with user memory left large.
    """
    fraction = (c_e * W + C) / (rho * (M_e - SPARK_RESERVED))
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"rho={rho} needs spark.memory.fraction={fraction:.3g} at this M_e")
    return fraction


def user_memory_floor(job: str) -> float:
    """User memory per concurrent task a job's step 2 runs need (`USER_MEMORY_FLOORS`)."""
    return USER_MEMORY_FLOORS.get(job, MIN_USER_MEMORY_PER_TASK)


def step2_floor(
    f_spark: float,
    M_e: float,
    c_e: int,
    page_size: float = PAGE_SIZE,
    min_task_pages: int = MIN_TASK_PAGES,
    min_user_memory_per_task: float = MIN_USER_MEMORY_PER_TASK,
) -> str | None:
    """Why a step 2 run at (f_spark, M_e) would fail rather than spill, or None if it would not.

    Page floor: each task's share of the pool, U_e / c_e, must hold a few Tungsten pages,
    or sorters fail with "Unable to acquire memory". User-memory floor: what is left
    outside the pool must hold every concurrent task's objects.
    """
    usable = M_e - SPARK_RESERVED
    pool_share = f_spark * usable / c_e
    if pool_share < min_task_pages * page_size:
        return (f"pool share per task {pool_share / MiB:.1f} MiB is under "
                f"{min_task_pages} pages")
    user_share = (1.0 - f_spark) * usable / c_e
    if user_share < min_user_memory_per_task:
        return (f"user memory per task {user_share / MiB:.0f} MiB is under "
                f"{min_user_memory_per_task / MiB:.0f} MiB")
    return None


def phase_a_step2(
    fraction: float,
    W: float,
    C: float,
    c_e: int,
    generous_memory: float,
    small_memories: Sequence[float] = SMALL_EXECUTOR_MEMORIES,
    targets: Sequence[float] = PRESSURE_TARGETS,
    page_size: float = PAGE_SIZE,
    min_task_pages: int = MIN_TASK_PAGES,
    min_user_memory_per_task: float = MIN_USER_MEMORY_PER_TASK,
) -> list[PlannedRun]:
    """Repeat the largest fraction at each target rho, at several executor memories.

    rho is reached by shrinking spark.memory.fraction at fixed M_e. The executor memories
    (the generous one and ``small_memories``) let rho and the heap ratio M_e/M_base vary
    independently, as the GC form needs. W (per-task working set) and C (cached bytes per
    executor) come from step 1's run at this fraction. A run that would need f_spark above
    1, or that falls below the page or user-memory floor (`step2_floor`), is skipped with a
    warning, not planned.
    """
    runs = []
    for M_e in (generous_memory, *small_memories):
        for rho in targets:
            try:
                f_spark = fraction_for_pressure(rho, W, C, c_e, M_e)
            except ValueError as error:
                reason = str(error)
            else:
                reason = step2_floor(f_spark, M_e, c_e, page_size, min_task_pages,
                                     min_user_memory_per_task)
            if reason:
                warnings.warn(f"skipping step 2 at rho={rho}, M_e={M_e / GiB:.3g} GiB: {reason}",
                              stacklevel=2)
                continue
            runs.append(PlannedRun("A", fraction, 1, M_e, memory_fraction=f_spark,
                                   note=f"f_spark shrink to rho={rho}"))
    return runs


def _log_det(rows: np.ndarray, ridge: float = 1e-6) -> float:
    information = rows.T @ rows + ridge * np.eye(rows.shape[1])
    return float(np.linalg.slogdet(information)[1])


def ernest_features(fractions: np.ndarray, machines: np.ndarray,
                    scale: np.ndarray | None = None) -> np.ndarray:
    """The Tier 3 NNLS columns, linearized at the prior: 1, s/m, log m, m.

    Each column is divided by ``scale``, by default its largest magnitude in these rows.
    Rows scored one at a time need a shared scale (`phase_b` uses the candidate grid's):
    scaled by itself, every row would be all ones.
    """
    fractions, machines = np.asarray(fractions, float), np.asarray(machines, float)
    columns = [np.ones_like(fractions), fractions / machines, np.log(machines), machines]
    raw = np.column_stack(columns)
    if scale is None:
        scale = np.abs(raw).max(axis=0)
    return raw / np.maximum(scale, 1e-12)


def phase_b(
    fractions: Sequence[float] = (0.01, 0.02, 0.04, 0.08),
    machines: Sequence[int] = (2, 4, 8),
    cost=None,
    min_runs: int = 4,
    max_runs: int = 6,
    prior: Sequence[tuple[float, int]] = (),
) -> list[PlannedRun]:
    """Cost-weighted D-optimal design over the fraction x machines grid.

    ``cost(fraction, m)`` is the estimated SU of a candidate, defaulting to fraction * rate
    of use (a bigger input and more machines cost more). Runs are added in pairs at one
    fraction with different m, which enforces the constraint that keeps theta_2 and theta_3
    identifiable: at least two distinct m values per input fraction. ``prior`` lists the
    (fraction, m) of runs the job already has, whose information the design starts from.
    """
    cost = cost or (lambda fraction, m: max(fraction / m, 1e-3) * m)
    grid = [(f, m) for f in fractions for m in machines]
    scale = np.abs(ernest_features(*np.array(grid + list(prior), float).T, scale=1.0)).max(axis=0)
    width = len(scale)
    chosen: list[tuple[float, int]] = []

    def row(fraction, m):
        return ernest_features(np.array([fraction]), np.array([float(m)]), scale)

    rows = np.vstack([np.zeros((0, width))] + [row(f, m) for f, m in prior])

    while len(chosen) < min_runs:
        best, best_score = None, -np.inf
        # Gain is measured from the current design, ridge included, so it stays positive.
        # A negative gain divided by cost would favor the most expensive candidates.
        base = _log_det(rows)
        for fraction in fractions:
            for a, b in combinations(machines, 2):
                if (fraction, a) in chosen or (fraction, b) in chosen:
                    continue
                gain = _log_det(np.vstack([rows, row(fraction, a), row(fraction, b)])) - base
                score = gain / (cost(fraction, a) + cost(fraction, b))
                if score > best_score:
                    best, best_score = (fraction, a, b), score
        if best is None:
            break
        fraction, a, b = best
        chosen += [(fraction, a), (fraction, b)]
        rows = np.vstack([rows, row(fraction, a), row(fraction, b)])

    used = {fraction for fraction, _ in chosen}
    while len(chosen) < max_runs:
        best, best_score = None, -np.inf
        base = _log_det(rows)
        for fraction in used:
            for m in machines:
                if (fraction, m) in chosen:
                    continue
                score = (_log_det(np.vstack([rows, row(fraction, m)])) - base) / cost(fraction, m)
                if score > best_score:
                    best, best_score = (fraction, m), score
        if best is None or best_score <= 0:
            break
        chosen.append(best)
        rows = np.vstack([rows, row(*best)])
    return [PlannedRun("B", fraction, m, note="D-optimal") for fraction, m in chosen]


def information_gain(
    target_draws: np.ndarray,
    candidate_draws: np.ndarray,
    noise_variance: float,
) -> np.ndarray:
    """Expected drop in target variance from observing each candidate, from posterior draws.

    Shapes are (draws, targets) and (draws, candidates), in log space. Under the Gaussian
    approximation, observing c with noise v removes Cov(y, c)^2 / (Var(c) + v) from Var(y),
    summed here over targets.
    """
    centered_y = target_draws - target_draws.mean(axis=0)
    centered_c = candidate_draws - candidate_draws.mean(axis=0)
    denominator = len(target_draws) - 1
    covariance = centered_y.T @ centered_c / denominator
    variance = np.sum(centered_c**2, axis=0) / denominator
    return np.sum(covariance**2, axis=0) / (variance + noise_variance)


def phase_c_next(
    target_draws: np.ndarray,
    candidate_draws: np.ndarray,
    costs: np.ndarray,
    noise_variance: float,
) -> tuple[int, np.ndarray]:
    """Index of the candidate with the largest expected variance reduction per SU."""
    gain = information_gain(target_draws, candidate_draws, noise_variance)
    per_su = gain / np.maximum(costs, 1e-12)
    return int(np.argmax(per_su)), per_su


def phase_c_done(
    runtime_draws: np.ndarray,
    remaining_budget: float,
    next_cost: float,
    target: float = INTERVAL_TARGET,
) -> tuple[bool, str]:
    """Stop when the 90% interval at the target is within +/-20%, or the budget is spent."""
    low, median, high = np.quantile(runtime_draws, [0.05, 0.5, 0.95])
    half_width = max(median - low, high - median) / median
    if half_width <= target:
        return True, f"90% interval is +/-{half_width:.0%}"
    if next_cost > remaining_budget:
        return True, "budget spent"
    return False, f"90% interval is +/-{half_width:.0%}"


@dataclass(frozen=True)
class PlannedGpuRun:
    phase: str
    gpus_per_machine: int
    machines: int
    batch_size: int
    memory_fraction: float = 1.0  # torch.cuda.set_per_process_memory_fraction
    warmup_steps: int = GPU_WARMUP_STEPS
    measured_steps: int = GPU_MEASURED_STEPS
    note: str = ""


def gpu_phase_a(
    batch_sizes: Sequence[int],
    capped_batch: int | None = None,
    capped_fraction: float = 0.5,
) -> list[PlannedGpuRun]:
    """One GPU at three batch sizes, plus a capped run to locate the OOM boundary."""
    runs = [PlannedGpuRun("A", 1, 1, b, note="fit A_k, G_0, theta_c") for b in batch_sizes]
    runs.append(PlannedGpuRun("A", 1, 1, capped_batch or max(batch_sizes), capped_fraction,
                              note="memory cap, the GPU counterpart of memory shrink"))
    return runs


def gpu_phase_b(
    batch_size: int,
    gpus_per_machine: int,
    machine_counts: Sequence[int] = (2, 4),
) -> list[PlannedGpuRun]:
    """Powers of two up to one machine, then multi-machine, to split PCIe from network."""
    runs, count = [], 2
    while count <= gpus_per_machine:
        runs.append(PlannedGpuRun("B", count, 1, batch_size, note="PCIe all-reduce"))
        count *= 2
    for machines in machine_counts:
        runs.append(PlannedGpuRun("B", gpus_per_machine, machines, batch_size,
                                  note="network all-reduce"))
    return runs
