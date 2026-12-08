"""From store tables to the arrays every fitter reads."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tcpp.collect.store import config_from_row
from tcpp.forms import optypes
from tcpp.mechanisms import tier1, tier2
from tcpp.model import Config, Hardware, Job, Stage, config_arrays, stack_configs

HISTORICAL_WEIGHT = 0.5
MAX_TASKS_PER_STAGE_RUN = 16
ORDER_TOLERANCE = 0.01  # seconds: listener timestamps are in milliseconds
MIN_FREE_SHARE = 0.25  # a waiting stage keeps at least this share of its observed window


def driver_order(stages: pd.DataFrame, signatures: list[str]) -> dict[str, tuple[str, ...]]:
    """Per signature, the earlier signatures that finish before it is submitted.

    Compares first iterations, run by run: A precedes B when B's first iteration was
    submitted after A's first one completed in at least half the runs having both. Only
    signatures earlier in first-submission order are candidates, as with parents. Edges
    implied by others are dropped, so each stage keeps its immediate predecessors.
    """
    first = stages[stages["iteration"] == 0]
    start = first.pivot_table(index="run_id", columns="stage_signature",
                              values="submission_time", aggfunc="min")
    end = (first.assign(end=first["submission_time"] + first["T_k"])
           .pivot_table(index="run_id", columns="stage_signature", values="end", aggfunc="max"))
    direct: dict[str, set[str]] = {}
    for j, later in enumerate(signatures):
        direct[later] = set()
        for earlier in signatures[:j]:
            both = start[later].notna() & end[earlier].notna()
            if not both.any():
                continue
            follows = start[later][both] >= end[earlier][both] - ORDER_TOLERANCE
            if follows.mean() >= 0.5:
                direct[later].add(earlier)
    reach: dict[str, set[str]] = {}
    for signature in signatures:  # first-submission order is a topological order here
        reach[signature] = set().union(*(reach[p] | {p} for p in direct[signature]))
    return {
        signature: tuple(sorted(p for p in preds
                                if not any(p in reach[q] for q in preds if q != p)))
        for signature, preds in direct.items()
    }


def busy_slot_time(stages: pd.DataFrame, tasks: pd.DataFrame | None,
                   slots: pd.Series) -> np.ndarray:
    """Per stage execution, the summed task run time over the run's N slots.

    A stage without task rows is taken to have kept min(n, N) slots busy for its window.
    """
    N = stages["run_id"].map(slots).to_numpy(dtype=float)
    fallback = np.minimum(stages["n"].to_numpy(dtype=float), N) / N * stages["T_k"].to_numpy(
        dtype=float)
    if tasks is None or tasks.empty:
        return fallback
    keys = ["run_id", "stage_signature", "iteration"]
    total = tasks.groupby(keys)["duration"].sum()
    summed = total.reindex(pd.MultiIndex.from_frame(stages[keys])).to_numpy(dtype=float)
    return np.where(np.isnan(summed), fallback, summed / N)


def first_wave(tasks: pd.DataFrame, slots: pd.Series) -> np.ndarray:
    """1 for a task among the first N launched in its stage execution, else 0.

    Spark numbers tasks in launch order, so the N lowest task ids are the first wave.
    """
    launched = tasks.groupby(["run_id", "stage_signature", "iteration"])["task_id"].rank(
        method="first") - 1
    return (launched < tasks["run_id"].map(slots)).to_numpy(dtype=float)


def free_stage_times(stages: pd.DataFrame, busy: np.ndarray) -> np.ndarray:
    """Each stage's window less the time it waited for slots held by an earlier stage.

    Stages submitted together (a join's two scans) overlap, and under FIFO the later one
    gets only the slots the earlier one leaves. Its window then holds the earlier stage's
    work too, which the stage runtime equation does not model: Job.makespan adds it back.
    The wait is the earlier stages' busy slot-time during the overlap: measured from task
    launch and finish times where the listener recorded them (the ``wait`` column), and
    otherwise taken as each earlier stage's busy time spread evenly over its window.
    """
    T_k = stages["T_k"].to_numpy(dtype=float)
    measured = (stages["wait"].to_numpy(dtype=float) if "wait" in stages
                else np.full(T_k.shape, np.nan))
    free = T_k.copy()
    start = stages["submission_time"].to_numpy(dtype=float)
    end = start + T_k
    for indices in stages.groupby("run_id", sort=False).indices.values():
        order = indices[np.argsort(start[indices], kind="stable")]
        for position, later in enumerate(order):
            for earlier in order[:position]:
                overlap = min(end[earlier], end[later]) - start[later]
                if overlap > ORDER_TOLERANCE:
                    free[later] -= busy[earlier] * overlap / max(T_k[earlier], 1e-9)
    known = np.isfinite(measured)
    free[known] = T_k[known] - measured[known]
    return np.maximum(free, MIN_FREE_SHARE * T_k)


def build_job(
    job_id: str,
    family: str,
    runs: pd.DataFrame,
    stages: pd.DataFrame,
    features: tuple[str, ...] = (),
    iteration_param: str | None = None,
) -> Job:
    """Derive the job's stage DAG from observed stages.

    Collapsing iterations onto one signature turns an iterative loop into a cycle, so
    parents are kept only when they come earlier in first-submission order. Spark's
    parents link stages of one Spark job only; ``driver_order`` adds the order in which the
    driver ran its jobs.
    """
    ordered = stages.sort_values(["submission_time", "iteration"], kind="stable")
    signatures = list(dict.fromkeys(ordered["stage_signature"]))
    position = {signature: i for i, signature in enumerate(signatures)}
    follows = driver_order(stages, signatures)
    by_run = runs.set_index("run_id")
    shuffle_partitions = by_run["shuffle_partitions"]
    cfgs = {row["run_id"]: config_from_row(row) for row in runs.to_dict("records")}

    def split_tasks(run_id: str, table: str | None) -> float:
        cfg = cfgs[run_id]
        return float(tier1.input_tasks(*cfg.scan(table), cfg.N, cfg.partition_bytes))

    result = []
    for signature in signatures:
        rows = stages[stages["stage_signature"] == signature]
        parents = {p for listed in rows["parent_signatures"] for p in listed}
        earlier = position[signature]
        parents = tuple(sorted(p for p in parents if position.get(p, earlier) < earlier))
        iterations = rows.groupby("run_id")["iteration"].max() + 1
        # An iteration body runs in every iteration of every run. A stage Spark runs once
        # or twice by its own choice (a shared stage of K-Means, PageRank and logistic
        # regression ran twice in one of 35 runs) is not one: repeating it max_iter times
        # overpredicted every K-Means run by 7 s. It keeps its observed mean count.
        repeated = bool((iterations > 1).all())
        tied = repeated and iteration_param is not None and all(
            cfgs[run_id].p.get(iteration_param) == count
            for run_id, count in iterations.items())

        tables = (rows["scan_table"].dropna() if "scan_table" in rows
                  else pd.Series(dtype=object))
        table = str(tables.mode().iloc[0]) if len(tables) else None
        size_tasks = np.array([split_tasks(run_id, table) for run_id in rows["run_id"]])
        n = rows["n"].to_numpy()
        if (rows["V_shuffle_read"] > 0).all() and np.array_equal(
                n, rows["run_id"].map(shuffle_partitions).to_numpy()):
            kind = "shuffle"
        elif np.array_equal(n, size_tasks):
            kind = "input"
        elif np.unique(n).size == 1:
            kind = "fixed"
        else:
            kind = "input"

        result.append(Stage(
            signature=signature,
            kind=kind,
            parents=parents,
            after=tuple(p for p in follows[signature] if p not in parents),
            stage_type=optypes.with_repetition(str(rows["stage_type"].mode().iloc[0]), repeated),
            writes_shuffle=bool((rows["V_sh"] > 0).any()),
            writes_output=bool((rows["V_out"] > 0).any()),
            reads_cache=bool(rows["reads_cache"].any()),
            repeat_param=iteration_param if tied else None,
            repeat=float(iterations.mean()),
            fixed_tasks=int(n[0]),
            input_table=table if kind == "input" else None,
        ))
    return Job(job_id, family, tuple(result), features, cached=bool((stages["C"] > 0).any()))


@dataclass
class FitData:
    """Observations aligned on run index r and stage index k."""

    job: Job
    hardware: Hardware
    run_ids: list[str]
    cfgs: list[Config]
    x: dict[str, np.ndarray]
    weight: np.ndarray  # per run; historical runs are down-weighted
    T: np.ndarray
    M_peak: np.ndarray
    # One row per stage execution.
    r: np.ndarray
    k: np.ndarray
    V_in: np.ndarray
    V_sh: np.ndarray
    V_out: np.ndarray
    n: np.ndarray
    S: np.ndarray
    g: np.ndarray
    T_k: np.ndarray  # stage windows less FIFO waiting (free_stage_times)
    C: np.ndarray
    busy: np.ndarray  # busy slot-seconds over N (busy_slot_time)
    # One row per sampled task.
    t_r: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    t_k: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    t_row: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    t_duration: np.ndarray = field(default_factory=lambda: np.empty(0))
    t_memory: np.ndarray = field(default_factory=lambda: np.empty(0))
    t_v_in: np.ndarray = field(default_factory=lambda: np.empty(0))
    t_v_sh: np.ndarray = field(default_factory=lambda: np.empty(0))
    t_spill: np.ndarray = field(default_factory=lambda: np.empty(0))
    t_first: np.ndarray = field(default_factory=lambda: np.empty(0))  # 1 in the first wave
    # Per run, M_base as the listener's plugin measured it; NaN where it did not run.
    M_base_measured: np.ndarray = field(default_factory=lambda: np.empty(0))

    @property
    def n_runs(self) -> int:
        return len(self.run_ids)

    def makespans(self) -> np.ndarray:
        """Per run, Job.makespan of the observed stage times (iteration means, repeated)."""
        T_k = np.nan_to_num(self.stage_run_mean(self.T_k)) * self.x["repeats"]
        busy = np.nan_to_num(self.stage_run_mean(self.busy)) * self.x["repeats"]
        return self.job.makespan(T_k, busy)

    def stage_run_mean(self, values: np.ndarray) -> np.ndarray:
        """Mean over iterations, as a (runs, stages) array; NaN where a stage did not run."""
        K = len(self.job.stages)
        total = np.zeros((self.n_runs, K))
        count = np.zeros((self.n_runs, K))
        np.add.at(total, (self.r, self.k), values)
        np.add.at(count, (self.r, self.k), 1.0)
        with np.errstate(invalid="ignore"):
            return total / count


def build_fit_data(
    job: Job,
    runs: pd.DataFrame,
    stages: pd.DataFrame,
    tasks: pd.DataFrame | None = None,
    hardware: Hardware | None = None,
    seed: int = 0,
) -> FitData:
    hardware = hardware or Hardware()
    runs = runs.reset_index(drop=True)
    run_ids = runs["run_id"].tolist()
    run_index = {run_id: i for i, run_id in enumerate(run_ids)}
    cfgs = [config_from_row(row) for row in runs.to_dict("records")]

    stages = stages[stages["run_id"].isin(run_index)
                    & stages["stage_signature"].isin(job.index)].reset_index(drop=True)
    r = stages["run_id"].map(run_index).to_numpy(dtype=int)
    k = stages["stage_signature"].map(job.index).to_numpy(dtype=int)
    weight = np.where(runs["source"].to_numpy() == "historical", HISTORICAL_WEIGHT, 1.0)
    slots = pd.Series({run_id: cfg.N for run_id, cfg in zip(run_ids, cfgs, strict=True)})
    busy = busy_slot_time(stages, tasks, slots)
    data = FitData(
        job=job,
        hardware=hardware,
        run_ids=run_ids,
        cfgs=cfgs,
        x=stack_configs([config_arrays(job, cfg, hardware) for cfg in cfgs]),
        weight=weight,
        T=runs["T"].to_numpy(dtype=float),
        M_peak=runs["M_peak"].to_numpy(dtype=float),
        M_base_measured=(runs["M_base"].to_numpy(dtype=float) if "M_base" in runs
                         else np.full(len(runs), np.nan)),
        r=r,
        k=k,
        V_in=stages["V_in"].to_numpy(dtype=float),
        V_sh=stages["V_sh"].to_numpy(dtype=float),
        V_out=stages["V_out"].to_numpy(dtype=float),
        n=stages["n"].to_numpy(dtype=float),
        S=stages["S"].to_numpy(dtype=float),
        # As the model clips it: a stage of one tiny task can spend all of it in GC
        # (query 25 on compute_zen5_grado), and 1 / (1 - g) would be infinite.
        g=np.clip(stages["g"].to_numpy(dtype=float), 0.0, tier2.MAX_GC_FRACTION),
        T_k=free_stage_times(stages, busy),
        C=stages["C"].to_numpy(dtype=float),
        busy=busy,
    )
    if tasks is None or tasks.empty:
        return data

    # Sampling caps the likelihood size; decision 3 needs tasks as observations, not all of them.
    keep = tasks[tasks["run_id"].isin(run_index) & tasks["stage_signature"].isin(job.index)]
    keys = ["run_id", "stage_signature", "iteration"]
    keep = keep.assign(first=first_wave(keep, slots))
    keep = keep.groupby(keys, group_keys=False).sample(frac=1.0, random_state=seed)
    keep = keep.groupby(["run_id", "stage_signature", "iteration"]).head(MAX_TASKS_PER_STAGE_RUN)
    keep = keep[keep["duration"] > 0]
    row_of = stages.reset_index().set_index(["run_id", "stage_signature", "iteration"])["index"]
    rows = row_of.reindex(
        pd.MultiIndex.from_frame(keep[["run_id", "stage_signature", "iteration"]])).to_numpy()
    matched = ~np.isnan(rows.astype(float))
    keep, rows = keep[matched], rows[matched].astype(int)

    data.t_r = keep["run_id"].map(run_index).to_numpy(dtype=int)
    data.t_k = keep["stage_signature"].map(job.index).to_numpy(dtype=int)
    data.t_row = rows
    data.t_duration = keep["duration"].to_numpy(dtype=float)
    data.t_memory = keep["peak_execution_memory"].to_numpy(dtype=float)
    data.t_v_in = keep["v_in"].to_numpy(dtype=float)
    data.t_v_sh = keep["v_sh"].to_numpy(dtype=float)
    data.t_spill = keep["spill"].to_numpy(dtype=float)
    data.t_first = keep["first"].to_numpy(dtype=float)
    return data
