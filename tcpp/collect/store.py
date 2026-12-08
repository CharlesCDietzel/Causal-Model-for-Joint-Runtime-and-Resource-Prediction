"""The runs / stages / tasks Parquet tables, and ingestion of listener output.

The design names two tables. Task-level likelihoods (decisions 2 and 3) need each task's
peak memory and duration, which a per-stage row cannot hold, so tasks get a third.
"""

from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tcpp.collect import signatures
from tcpp.model import Config, GiB, Machine

RUN_COLUMNS = (
    "run_id", "job_id", "family", "s", "m", "machine_type", "c_h", "R_h", "B_disk", "B_net",
    "rate", "e", "c_e", "M_e", "f_spark", "partition_bytes", "file_bytes", "inputs",
    "shuffle_partitions",
    "start_time", "end_time", "T", "M_peak", "cluster_load", "lease_id", "node_partition",
    "sharing_mode", "co_runners", "co_runner_shuffle_rate", "co_runner_disk_rate",
    "L_node", "L_net", "L_disk", "node_seconds", "source", "phase", "hosts", "executors_lost",
    "dataset", "M_total", "M_driver", "M_base", "M_jvm",
)
STAGE_COLUMNS = (
    "run_id", "stage_signature", "iteration", "parent_signatures", "stage_type", "reads_cache",
    "submission_time", "V_read", "V_shuffle_read", "V_in", "V_sh", "V_out", "remote_shuffle_bytes",
    "n", "S_memory", "S", "g", "compute_time", "W_p95", "T_k", "C", "cpu_util", "wait",
    "scan_table",
)
TASK_COLUMNS = (
    "run_id", "stage_signature", "iteration", "task_id", "duration", "gc_time", "cpu_time",
    "peak_execution_memory", "v_in", "v_sh", "spill", "launch_time", "finish_time", "host",
)
GPU_RUN_COLUMNS = (
    "run_id", "job_id", "family",
    # The configuration (`GpuConfig`); R_gpu is the memory the run could use, after any cap.
    "dataset_size", "epochs", "b", "P", "phi", "n_g", "m", "R_gpu", "F_gpu", "B_mem",
    "precision", "shard", "ckpt", "n_load", "seq_len", "interconnect", "interconnect_uniform",
    "B_ic", "memory_fraction",
    # The model, for rebuilding its graph (`ModelSpec`).
    "model_name", "model_source", "model_revision", "model_config", "sample_shape",
    "optimizer",
    # The GPU and software.
    "node_type", "rate", "gpu_name", "gpu_memory", "sm_count", "compute_capability",
    "torch_version", "cuda_version",
    # Outcomes: per-step means over the measured steps, per-GPU memory peaks.
    "T_step", "t_data_loading", "t_forward_backward", "t_optimizer", "steps_measured",
    "G_peak", "G_allocated", "G_reserved", "oom", "utilization_peak",
    "compute", "communication_exposed", "communication_total", "omega",
    # Bookkeeping, as in the Spark runs table.
    "start_time", "end_time", "T", "node_seconds", "lease_id", "node_partition",
    "sharing_mode", "co_runners", "source", "phase",
)
# Memory over time, one row per executor heartbeat (`memory_rows`): each metric's peak since
# the executor's last heartbeat. The driver's rows have executor_id "driver".
MEMORY_COLUMNS = (
    "run_id", "executor_id", "host", "time", "used", "heap", "rss", "execution", "storage",
    "off_heap_execution", "off_heap_storage",
)
# Garbage collections, one row per collection on an executor (`gc_rows`), from the listener's
# plugin (TcppPlugin). Sizes in bytes; heap sums the JVM's heap pools; execution and
# storage are Spark's on-heap pools in use just after the collection; probe names the
# plugin's forced collections ("start", "idle"), empty for the JVM's own.
GC_COLUMNS = (
    "run_id", "executor_id", "host", "time", "collector", "action", "cause", "probe",
    "duration", "full", "heap_before", "heap_after", "heap_committed", "old_after",
    "execution", "storage", "non_heap",
)
# GPU training runs (`tcpp.collect.gpu_runs`): no stages, and a model instead of an input.
TABLES = {"runs": RUN_COLUMNS, "stages": STAGE_COLUMNS, "tasks": TASK_COLUMNS,
          "memory": MEMORY_COLUMNS, "gc": GC_COLUMNS, "gpu_runs": GPU_RUN_COLUMNS}
# Values of the runs table's source column. Evaluation runs are held-out tests: they are
# stored with the rest so the harness can score against them, but are never used for
# fitting or form selection.
PROFILING, HISTORICAL, EVALUATION = "profiling", "historical", "evaluation"


@dataclass(frozen=True)
class Store:
    """Each append writes one Parquet part, so concurrent runs never rewrite a table."""

    root: Path

    def append(self, table: str, frame: pd.DataFrame) -> None:
        missing = set(TABLES[table]) - set(frame.columns)
        if missing:
            raise ValueError(f"{table} frame is missing columns {sorted(missing)}")
        directory = Path(self.root) / table
        directory.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(directory / f"part-{uuid.uuid4().hex}.parquet", index=False)

    def remove_runs(self, run_ids, backup: Path | None = None) -> dict[str, int]:
        """Delete every row of these runs from every table; return rows removed per table.

        Only the parts holding them are rewritten, and a part left empty is deleted. With
        ``backup``, each affected part is first copied there as <table>/<part>, so the
        removal can be undone by copying them back over.
        """
        run_ids = set(run_ids)
        removed = {}
        for table in TABLES:
            for part in sorted((Path(self.root) / table).glob("*.parquet")):
                frame = pd.read_parquet(part)
                drop = frame["run_id"].isin(run_ids)
                if not drop.any():
                    continue
                if backup is not None:
                    (Path(backup) / table).mkdir(parents=True, exist_ok=True)
                    shutil.copy2(part, Path(backup) / table / part.name)
                if drop.all():
                    part.unlink()
                else:
                    frame[~drop].reset_index(drop=True).to_parquet(part, index=False)
                removed[table] = removed.get(table, 0) + int(drop.sum())
        return removed

    def load(self, table: str, job_id: str | None = None) -> pd.DataFrame:
        parts = sorted((Path(self.root) / table).glob("*.parquet"))
        if not parts:
            return pd.DataFrame(columns=list(TABLES[table]))
        frame = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        if job_id is None:
            return frame
        if table in ("runs", "gpu_runs"):
            return frame[frame["job_id"] == job_id].reset_index(drop=True)
        runs = self.load("runs", job_id)["run_id"]
        return frame[frame["run_id"].isin(runs)].reset_index(drop=True)


# The machine type profiling and evaluation target. compute_cascadelake_r (CHI@UC) until
# 2026-12-07; its runs stay in the store as another type's history (machine transfer).
TARGET_MACHINE_TYPE = "compute_zen5_grado"


def on_machine(runs: pd.DataFrame, machine_type: str | None = TARGET_MACHINE_TYPE) -> pd.DataFrame:
    """The runs on one machine type; ``None`` keeps every type."""
    if machine_type is None:
        return runs.reset_index(drop=True)
    return runs[runs["machine_type"] == machine_type].reset_index(drop=True)


def training_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """The runs a fit or form selection may use: everything but evaluation runs."""
    return runs[runs["source"] != EVALUATION].reset_index(drop=True)


def machine_from_row(row) -> Machine:
    return Machine(
        name=row["machine_type"],
        cores=int(row["c_h"]),
        memory=float(row["R_h"]),
        disk_bw=float(row["B_disk"]),
        net_bw=float(row["B_net"]),
        rate=float(row.get("rate", 1.0)),
    )


def _inputs_from(value) -> dict[str, tuple[float, int]]:
    """The inputs column: JSON of table -> [bytes on disk, files]; empty in older rows."""
    if not isinstance(value, str) or not value:
        return {}
    return {table: (float(size), int(files)) for table, (size, files) in json.loads(value).items()}


def config_from_row(row) -> Config:
    """Rebuild the Config of a run. Job parameters and d features live in p_* and d_* columns."""
    prefixed = lambda prefix: {  # noqa: E731
        key[len(prefix):]: float(value) for key, value in row.items()
        if key.startswith(prefix) and pd.notna(value)
    }
    return Config(
        s=float(row["s"]),
        m=int(row["m"]),
        machine=machine_from_row(row),
        M_e=float(row["M_e"]),
        e=int(row["e"]),
        c_e=int(row["c_e"]),
        p=prefixed("p_"),
        d=prefixed("d_"),
        partition_bytes=float(row["partition_bytes"]),
        # Rows written before file_bytes was a column keep the Config default.
        **({"file_bytes": float(row["file_bytes"])}
           if pd.notna(row.get("file_bytes", np.nan)) else {}),
        inputs=_inputs_from(row.get("inputs")),
        shuffle_partitions=int(row["shuffle_partitions"]),
        f_spark=float(row["f_spark"]),
        L_node=float(row.get("L_node", 0.0)),
        L_net=float(row.get("L_net", 0.0)),
        L_disk=float(row.get("L_disk", 0.0)),
    )


def run_row(cfg: Config, run_id: str, job_id: str, family: str, **fields) -> dict:
    """A runs-table row for a configuration, with defaults for lease bookkeeping."""
    row = {
        "run_id": run_id,
        "job_id": job_id,
        "family": family,
        "s": cfg.s,
        "m": cfg.m,
        "machine_type": cfg.machine.name,
        "c_h": cfg.machine.cores,
        "R_h": cfg.machine.memory,
        "B_disk": cfg.machine.disk_bw,
        "B_net": cfg.machine.net_bw,
        "rate": cfg.machine.rate,
        "e": cfg.e,
        "c_e": cfg.c_e,
        "M_e": cfg.M_e,
        "f_spark": cfg.f_spark,
        "partition_bytes": cfg.partition_bytes,
        "file_bytes": cfg.file_bytes,
        "inputs": json.dumps({t: [float(b), int(f)] for t, (b, f) in sorted(cfg.inputs.items())}),
        "shuffle_partitions": cfg.shuffle_partitions,
        "start_time": np.nan,
        "end_time": np.nan,
        "T": np.nan,
        "M_peak": np.nan,
        "cluster_load": 0.0,
        "lease_id": "",
        "node_partition": "",
        "sharing_mode": "partitioned",
        "co_runners": "[]",
        "co_runner_shuffle_rate": "{}",
        "co_runner_disk_rate": "{}",
        "L_node": cfg.L_node,
        "L_net": cfg.L_net,
        "L_disk": cfg.L_disk,
        "node_seconds": np.nan,
        "source": PROFILING,
        "phase": "",
        "hosts": np.nan,  # hosts whose executors ran tasks, when the events say
        "executors_lost": np.nan,
        "dataset": "",  # the input's name, e.g. rg8 or tpcds; empty when not recorded
        # The sum of the executors' peaks (Ruya's memory need) and the driver's peak, from
        # the listener's executor_peak events; NaN in runs recorded before them.
        "M_total": np.nan,
        "M_driver": np.nan,
        # Executor memory outside Spark's pools after full collections (`base_fields`);
        # NaN in runs recorded without the plugin.
        "M_base": np.nan,
        "M_jvm": np.nan,
        **{f"p_{k}": v for k, v in cfg.p.items()},
        **{f"d_{k}": v for k, v in cfg.d.items()},
    }
    row.update(fields)
    return row


def read_events(path: Path) -> list[dict]:
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def executor_fields(events: list[dict], end: float) -> dict:
    """Hosts that ran tasks, and executors removed before the application ended.

    Listener output from before task hosts were recorded leaves both unknown (NaN).
    """
    hosts = {e["host"] for e in events if e["event"] == "task" and e.get("host")}
    if not hosts:
        return {}
    lost = [e for e in events if e["event"] == "executor_removed" and e["time"] / 1000.0 < end]
    return {"hosts": float(len(hosts)), "executors_lost": float(len(lost))}


_SAMPLED = {"used": "used", "heap": "JVMHeapMemory", "rss": "ProcessTreeJVMRSSMemory",
            "execution": "OnHeapExecutionMemory", "storage": "OnHeapStorageMemory",
            "off_heap_execution": "OffHeapExecutionMemory",
            "off_heap_storage": "OffHeapStorageMemory"}


def memory_rows(events: list[dict], run_id: str) -> pd.DataFrame:
    """The listener's executor_memory samples as memory-table rows; times in seconds."""
    hosts = {e["executor_id"]: e["host"] for e in events if e["event"] == "executor_added"}
    rows = [{"run_id": run_id, "executor_id": e["executor_id"],
             "host": hosts.get(e["executor_id"], ""), "time": e["time"] / 1000.0,
             **{column: float(e.get(name, np.nan)) for column, name in _SAMPLED.items()}}
            for e in events if e["event"] == "executor_memory"]
    return pd.DataFrame(rows, columns=list(MEMORY_COLUMNS))


def memory_fields(events: list[dict]) -> dict:
    """M_total and M_driver from the executor_peak events, when the listener wrote them."""
    peaks = {e["executor_id"]: float(e["memory"]) for e in events
             if e["event"] == "executor_peak"}
    if not peaks:
        return {}
    executors = [v for k, v in peaks.items() if k != "driver"]
    return {"M_total": float(sum(executors)) if executors else np.nan,
            "M_driver": peaks.get("driver", np.nan)}


# HotSpot names a collection of the whole heap (G1's, Parallel's or Serial's full GC) a
# major GC; young and G1's mixed collections are minor and leave old-generation garbage.
FULL_GC = "end of major GC"


def gc_rows(events: list[dict], run_id: str) -> pd.DataFrame:
    """The plugin's garbage collections as gc-table rows; times in seconds."""
    rows = [{"run_id": run_id, "executor_id": e["executor_id"], "host": e.get("host", ""),
             "time": e["time"] / 1000.0, "collector": e["collector"], "action": e["action"],
             "cause": e["cause"], "probe": e.get("probe") or "",
             "duration": e["duration_ms"] / 1000.0, "full": e["action"] == FULL_GC,
             **{k: float(np.nan if e.get(k) is None else e[k])
                for k in ("heap_before", "heap_after", "heap_committed", "old_after",
                          "execution", "storage", "non_heap")}}
            for e in events if e["event"] == "gc"]
    return pd.DataFrame(rows, columns=list(GC_COLUMNS))


def base_fields(events: list[dict]) -> dict:
    """M_base and M_jvm from the plugin's full collections, when it ran.

    Each full collection gives the heap in use outside Spark's pools: what survived it,
    less the execution and storage memory Spark held. M_base is the largest over the
    run's executors and the collections made while it ran: the JVM's own under memory
    pressure, and the plugin's idle probes. M_jvm is the same at executor start-up (the
    start probe), the JVM's and Spark's floor before any task. Driver excluded.
    """
    full = [e for e in events if e["event"] == "gc" and e["action"] == FULL_GC
            and e["executor_id"] != "driver"]
    if not full:
        return {}

    def outside(e):
        return max(float(e["heap_after"]) - float(e["execution"]) - float(e["storage"]), 0.0)

    during = [outside(e) for e in full if e.get("probe") != "start"]
    start = [outside(e) for e in full if e.get("probe") == "start"]
    return {"M_base": max(during) if during else np.nan,
            "M_jvm": max(start) if start else np.nan}


def slot_waits(stages: list[dict], tasks: dict, slots: int) -> dict[int, float]:
    """Per stage, the busy slot-seconds over N of earlier-submitted stages inside its window.

    Stages submitted together (a join's scans) share the slots, and under FIFO the later
    one runs only in the slots the earlier ones leave; this is the time it waited. NaN
    when a task in the comparison has no launch time (listener output from before it
    recorded one), so the fit falls back to inferring the wait.
    """
    def intervals(event):
        rows = tasks.get((event["stage_id"], event["attempt"]), [])
        return [(t.get("launch_time"), t.get("finish_time")) for t in rows]

    waits = {}
    for i, later in enumerate(stages):
        start, end = later["submission_time"], later["completion_time"]
        busy = 0.0
        for earlier in stages[:i]:
            if earlier["completion_time"] <= start:
                continue
            for launch, finish in intervals(earlier):
                if launch is None or finish is None or finish <= 0:
                    busy = np.nan
                    break
                busy += max(min(finish, end) - max(launch, start), 0.0)
        waits[later["stage_id"]] = busy / 1000.0 / slots
    return waits


def ingest_listener(
    events: list[dict],
    cfg: Config,
    run_id: str,
    job_id: str,
    family: str,
    **run_fields,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Turn one application's listener events into (runs, stages, tasks) rows.

    Only each stage's last attempt is kept, and failed attempts are dropped, so the
    tables describe the execution that actually produced the result. ``run_fields`` fill
    or override runs-table columns; start, end and T come from the application's own
    events, and node_seconds defaults to T m unless a batch record gives the slot's.
    """
    plans = {e["execution_id"]: e["physical_plan"] for e in events if e["event"] == "sql"}
    sql_of_stage = {
        stage_id: e.get("sql_execution_id")
        for e in events if e["event"] == "job"
        for stage_id in e["stage_ids"]
    }
    finished = {}
    for event in events:
        if event["event"] == "stage" and not event.get("failed"):
            finished[event["stage_id"]] = event  # later attempts overwrite earlier ones

    # A job's result stage is created after its parents, so it has the job's largest id.
    result_stages = {max(e["stage_ids"]) for e in events
                     if e["event"] == "job" and e["stage_ids"]}

    ordered = sorted(finished.values(), key=lambda e: (e["submission_time"], e["stage_id"]))
    raw_signature = {}
    for event in ordered:
        plan = plans.get(sql_of_stage.get(event["stage_id"]))
        raw_signature[event["stage_id"]] = signatures.stage_signature(
            scopes=event.get("rdd_scopes", []),
            rdd_types=event.get("rdd_types", []),
            sql_plan=plan,
            result_stage=event["stage_id"] in result_stages,
        )
    indexed = signatures.assign_iterations(
        [(event["stage_id"], raw_signature[event["stage_id"]]) for event in ordered])

    tasks_by_stage: dict[tuple[int, int], list[dict]] = {}
    for event in events:
        if event["event"] == "task" and event.get("successful", True):
            key = (event["stage_id"], event["stage_attempt"])
            tasks_by_stage.setdefault(key, []).append(event)

    waits = slot_waits(ordered, tasks_by_stage, cfg.N)
    stage_rows, task_rows = [], []
    peak_memory = 0.0
    for event in ordered:
        stage_id = event["stage_id"]
        signature, iteration = indexed[stage_id]
        tasks = tasks_by_stage.get((stage_id, event["attempt"]), [])
        run_time = sum(t["executor_run_time_ms"] for t in tasks)
        gc = sum(t["jvm_gc_time_ms"] for t in tasks)
        read = sum(t["input_bytes"] for t in tasks)
        shuffle_read = sum(t["shuffle_local_bytes"] + t["shuffle_remote_bytes"] for t in tasks)
        peaks = [t["peak_execution_memory"] for t in tasks]
        window = max((event["completion_time"] - event["submission_time"]) / 1000.0, 1e-3)
        cpu_seconds = sum(t["executor_cpu_time_ns"] for t in tasks) / 1e9
        stage_rows.append({
            "run_id": run_id,
            "stage_signature": signature,
            "iteration": iteration,
            "parent_signatures": [
                indexed[p][0] for p in event.get("parent_ids", []) if p in indexed
            ],
            "stage_type": signatures.classify_stage(
                event.get("rdd_scopes", []), plans.get(sql_of_stage.get(stage_id))),
            "reads_cache": bool(event.get("reads_cache", False)),
            "submission_time": event["submission_time"] / 1000.0,
            "V_read": float(read),
            "V_shuffle_read": float(shuffle_read),
            # V_in counts shuffle reads: a shuffle-reading stage reads no input files, and
            # log V_k would otherwise be undefined for every such stage.
            "V_in": float(read + shuffle_read),
            "V_sh": float(sum(t["shuffle_write_bytes"] for t in tasks)),
            "V_out": float(sum(t["output_bytes"] for t in tasks)),
            "remote_shuffle_bytes": float(sum(t["shuffle_remote_bytes"] for t in tasks)),
            "n": float(event["num_tasks"]),
            "S_memory": float(sum(t["memory_bytes_spilled"] for t in tasks)),
            "S": float(sum(t["disk_bytes_spilled"] for t in tasks)),
            "g": gc / run_time if run_time > 0 else 0.0,
            "compute_time": cpu_seconds,
            "W_p95": float(np.quantile(peaks, 0.95)) if peaks else 0.0,
            "T_k": window,
            "C": float(event.get("storage_memory_max", 0.0)),
            "cpu_util": min(cpu_seconds / (window * cfg.N), 1.0),
            "wait": waits[stage_id],
            "scan_table": signatures.scan_table(
                event.get("rdd_scopes", []), plans.get(sql_of_stage.get(stage_id))),
        })
        peak_memory = max(peak_memory, float(event.get("executor_peak_memory", 0.0)))
        for task in tasks:
            task_rows.append({
                "run_id": run_id,
                "stage_signature": signature,
                "iteration": iteration,
                "task_id": task["task_id"],
                "duration": task["executor_run_time_ms"] / 1000.0,
                "gc_time": task["jvm_gc_time_ms"] / 1000.0,
                "cpu_time": task["executor_cpu_time_ns"] / 1e9,
                "peak_execution_memory": float(task["peak_execution_memory"]),
                "v_in": float(task["input_bytes"] + task["shuffle_local_bytes"]
                              + task["shuffle_remote_bytes"]),
                "v_sh": float(task["shuffle_write_bytes"]),
                "spill": float(task["disk_bytes_spilled"]),
                "launch_time": task.get("launch_time", np.nan) / 1000.0,
                "finish_time": task.get("finish_time", np.nan) / 1000.0,
                "host": task.get("host"),
            })

    span = [e for e in events if e["event"] in ("app_start", "app_end")]
    start = min((e["time"] for e in span), default=float("nan")) / 1000.0
    end = max((e["time"] for e in span), default=float("nan")) / 1000.0
    measured = dict(start_time=start, end_time=end, T=end - start, M_peak=peak_memory,
                    node_seconds=(end - start) * cfg.m, **executor_fields(events, end),
                    **memory_fields(events), **base_fields(events))
    run = run_row(cfg, run_id, job_id, family, **{**measured, **run_fields})
    return (
        pd.DataFrame([run]),
        pd.DataFrame(stage_rows, columns=list(STAGE_COLUMNS)),
        pd.DataFrame(task_rows, columns=list(TASK_COLUMNS)),
    )


def io_rates(runs: pd.DataFrame, stages: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Each run's average (shuffle, disk) rate in bytes/s, the load it puts on co-runners.

    Shuffle counts remote shuffle reads, the bytes that cross the switch. Disk counts input
    read, shuffle written and read, output written, and spill written and read back; the
    page cache absorbs some of this, so it is an upper bound. Rates average over the run's
    runtime ``T``.
    """
    totals = stages.assign(
        disk=stages["V_read"] + stages["V_sh"] + stages["V_shuffle_read"] + stages["V_out"]
        + 2.0 * stages["S"],
    ).groupby("run_id")[["remote_shuffle_bytes", "disk"]].sum()
    rates = {}
    for run_id, T in zip(runs["run_id"], runs["T"], strict=True):
        if run_id in totals.index and T > 0:
            row = totals.loc[run_id]
            rates[run_id] = (float(row["remote_shuffle_bytes"]) / T, float(row["disk"]) / T)
    return rates


def human_bytes(value: float) -> str:
    return f"{value / GiB:.2f} GiB"
