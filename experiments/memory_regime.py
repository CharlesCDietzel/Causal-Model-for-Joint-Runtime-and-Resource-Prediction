"""Phase A step 2 on a cluster: data for the regime functions, and a test of the ratio idea.

Profiling (ARCHITECTURE.md) rests on memory pressure being a ratio: reaching a pressure
rho = (c_e W + C) / U_e at a small input should reproduce the spill, GC and recompute a
larger run shows at the same rho. Functional-form discovery then searches the spill and
GC functions over these runs, which are the only training runs with rho > 1.

The first lease (cdfbe2fe) shrank executor memory M_e, as designed, and 12 of 13 shrunk
runs died of OutOfMemoryError in Spark's Parquet reader. It holds each task's row group
in user memory, outside the unified pool that rho measures, and shrinking M_e shrinks
user memory with it. This run therefore reaches rho mainly by shrinking
spark.memory.fraction f_spark (`profiling.fraction_for_pressure`), and lays the runs out
for discovery:

- Five jobs, three of which spill: K-Means cached MEMORY_ONLY (recomputes) and
  MEMORY_AND_DISK (rereads), Sort, a hash aggregation (on a uniform key, and on a Zipf
  key for skew) and a sort-merge self-join. Selection needs 3 jobs per unit.
- At 2% on one machine, rho in {0.8, 1.25, 1.5, 2, 3, 5} at two executor memories,
  32 GiB and 2 GiB, so rho and the heap ratio M_e/M_base vary independently: shrinking
  M_e alone moves them together, shrinking f_spark alone holds the heap ratio fixed.
- Generous runs at 0.5-8% on one machine and 4% on two (Tier 1, W, C and M_base).
- Evaluation runs, never for training: rho = 1.5 and 3 at 8% on one machine and 16% on
  two, the scale test of the ratio idea; and M_e-shrunk runs at 8%, to see whether
  small row groups alone avoid the first lease's failures.

Every run fixes Spark's page size, so peakExecutionMemory (and the W fitted from it)
does not track the memory settings. It also logs executor GC, and the listener's plugin
reports each collection and forces full ones when an executor starts and when it idles:
the heap left after a full collection, outside Spark's pools, gives M_base.

A sorter cannot spill without one page and its pointer array: with less, Spark fails
the task ("Unable to acquire memory") instead. Runs therefore use 64 shuffle partitions,
which keeps reduce tasks well above a page at 2%, and a shrunk run whose pool share per
task would fall below MIN_TASK_PAGES pages is skipped.

    source <openrc> && uv run python experiments/memory_regime.py run \\
        --key-name NAME --key-file PATH [--floating-ip IP]
    uv run python experiments/memory_regime.py analyze results/memory-regime/<lease id>
    uv run python experiments/memory_regime.py ingest results/memory-regime/<lease id> \\
        [--store results/store]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import tarfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from tcpp.collect import store
from tcpp.design import chameleon, profiling
from tcpp.design.packing import BatchPlan, RunRequest, pack
from tcpp.model import Config, GiB, Machine, MiB

# The target machine type, at its site. Leases 1-3 and the smoke lease ran on
# compute_cascadelake_r at CHI@UC; on 2026-12-07 the target moved to compute_zen5_grado at
# CHI@NCAR (UC rarely had 8 nodes free), and the UC runs became another type's history.
SITE = "CHI@NCAR"
NODE_TYPE = "compute_zen5_grado"
CALIBRATION = "calibration/chi-ncar.json"
NODES = 2
LEASE_HOURS = 4.0  # released as soon as the runs finish
TOTAL_FILES = 400  # s_target: 400 parts of 272 MiB
PART_ROWS, FEATURES = 2**20, 32
PART_BYTES = PART_ROWS * (FEATURES + 2) * 8  # the features and two int64 keys
ROW_GROUP_ROWS = 2**15  # 8.5 MiB row groups; the first lease used one 256 MiB group per part
DATASET = "rg8"
DATA_ROOT = "/home/cc/tcpp-data"
KIT = "/home/cc/tpcds-kit"  # the TPC-DS kit, built on each node by jobs/tpcds_data.py
GRAPH_PART_BYTES = 2**24 * 16  # jobs/graph.py's default part: 2^24 edges of two int64s
GRAPH_SCALE = 26  # jobs/graph.py's default: 2^26 vertices
# TPC-DS: s_target as a scale factor, until the smoke batch sizes it, and query 25's tables
# per scale factor (about 330 MB at SF 1-4 on the local cluster).
TPCDS_TARGET_SCALE = 100
TPCDS_SCALE_BYTES = 330e6
PARTS, SCALES = "parts", "scales"  # how a dataset grows with the input fraction
REMOTE_RESULTS = "/home/cc/tcpp-results"
PYTHON = "/home/cc/tcpp/.venv/bin/python"
# Executors per machine and cores per executor: one task slot per hardware thread on
# compute_zen5_grado (16, SMT off). Leases 1-3, the smoke lease and the first profiling
# run (41f8b5d1, 2026-12-08) used 8 cores per executor; manifests record their layout
# ("e", "c_e"), which ingest reads.
E, C_E = 4, 4
GENEROUS_MIB = 32 * 1024  # at most; less if 4 executors, the driver and the OS would not fit
SMALL_HEAP_MIB = 2 * 1024
DRIVER_MIB = 8 * 1024
PAGE_SIZE, PAGE_BYTES = "1m", MiB  # fixed, or Spark sizes pages from the pool
MIN_TASK_PAGES = 4  # pool share per task below which sorters fail instead of spilling
SHUFFLE_PARTITIONS = 64
GC_LOG = "-Xlog:gc:file=gc.log"  # in each executor's work directory, fetched with its logs
# The plugin's forced full collections (TcppPlugin): at executor start, and after 1 s with
# no task. Generous runs rarely collect the whole heap on their own, so without idle
# probes they would measure no M_base. A probe is a pause the next stage can run into.
GC_PROBE = "idle"
# After a full collection G1 returns free heap to the OS, and the next stage pays to take
# it back: on a local cluster an idle probe cut an executor's committed heap from 1406 to
# 508 MiB, regrown to 1262 within 2 s. With idle probes that would happen at every idle
# spell, and RSS, which M_peak reads, would drop with it. So the heap never shrinks.
NO_SHRINK = "-XX:MaxHeapFreeRatio=100"
MIN_EXECUTOR_MIB = 450  # Spark refuses executors below 1.5 x its 300 MiB reserve
TIMEOUT_FACTOR = 3.0
EXECUTOR, FRACTION = "executor", "fraction"  # what a shrunk run shrinks
RHOS = (0.8, 1.25, 1.5, 2.0, 3.0, 5.0)
TRAIN_FRACTIONS = (0.005, 0.01, 0.02, 0.08)
RESULTS = Path("results/memory-regime")
STORE = Path("results/store")


@dataclass(frozen=True)
class Dataset:
    """Input data, generated identically on every node (decision 5).

    PARTS: a run at input fraction f reads the first f x TOTAL_FILES parts. SCALES (TPC-DS):
    one dataset per scale factor, f x TPCDS_TARGET_SCALE, which must be a whole number.
    ``unit_bytes`` is a part's or a scale factor's size until a lease measures it.
    """

    name: str
    kind: str
    generator: str | None  # points, graph or tpcds; None for data no longer generated
    unit_bytes: float
    keys: tuple[str, ...] = ()  # key columns whose skew is profiled

    @property
    def path(self) -> str:
        return f"{DATA_ROOT}/{self.name}"


DATASETS = {
    DATASET: Dataset(DATASET, PARTS, "points", PART_BYTES, ("key", "zkey")),
    "rg256": Dataset("rg256", PARTS, None, PART_BYTES, ("key", "zkey")),  # lease 1 only
    "rmat": Dataset("rmat", PARTS, "graph", GRAPH_PART_BYTES, ("src",)),
    "tpcds": Dataset("tpcds", SCALES, "tpcds", TPCDS_SCALE_BYTES),
}


@dataclass(frozen=True)
class Job:
    script: str
    args: tuple[str, ...]
    job_id: str
    family: str
    key: str | None = None  # the key column, whose skew is the run's skew feature
    params: dict = field(default_factory=dict)
    dataset: str = DATASET
    query: str | None = None  # a TPC-DS job's query, whose tables are generated
    # Run time per unit of input fraction, relative to K-Means' (`Planned.hours_p75`).
    work: float = 1.0


JOBS = {
    "kmeans": Job("kmeans.py", (), "kmeans", "iterative_ml",
                  params={"k": 8, "max_iter": 10}),
    "kmeans_disk": Job("kmeans.py", ("--storage", "MEMORY_AND_DISK"), "kmeans_disk",
                       "iterative_ml", params={"k": 8, "max_iter": 10}),
    "sort": Job("sort.py", (), "sort", "simple"),
    "aggregate": Job("aggregate.py", ("--key", "key"), "aggregate", "shuffle_heavy", "key"),
    # Its own job: grouping by another column changes the plan, so no stage signature is
    # shared with the uniform-key aggregation, and skew cannot be a feature across the two.
    "aggregate_zipf": Job("aggregate.py", ("--key", "zkey"), "aggregate_zipf", "shuffle_heavy",
                          "zkey"),
    "join": Job("join.py", (), "join", "shuffle_heavy", "key"),
    # The rest of the v1 jobs (ARCHITECTURE.md, Evaluation plan). Their work factors are
    # busy task-seconds per input byte on the local cluster, relative to K-Means', times
    # their full input over the points', rounded up: logistic regression 0.75 per byte;
    # PageRank 2.1 per byte over 0.8 of the bytes; query 25 at most 0.25 per byte over a
    # quarter of the bytes. Until a Chameleon run measures them.
    "logreg": Job("logreg.py", (), "logreg", "iterative_ml",
                  params={"max_iter": 10, "classes": 10}),
    "pagerank": Job("pagerank.py", (), "pagerank", "shuffle_heavy", "src",
                    params={"iterations": 10}, dataset="rmat", work=2.0),
    "tpcds_q25": Job("tpcds.py", ("--query", "q25"), "tpcds_q25", "shuffle_heavy",
                     dataset="tpcds", query="q25", work=0.25),
}
V1_JOBS = ("kmeans", "logreg", "tpcds_q25", "pagerank", "sort")
LEASE2_JOBS = ("kmeans", "kmeans_disk", "sort", "aggregate", "aggregate_zipf", "join")
SCALE_JOBS = ("kmeans", "sort", "aggregate", "join")


def scale_factor(fraction: float) -> int:
    """The TPC-DS scale factor of an input fraction; dsdgen generates whole ones only."""
    scale = fraction * TPCDS_TARGET_SCALE
    if scale < 1 or abs(scale - round(scale)) > 1e-9:
        raise ValueError(f"fraction {fraction:g} is scale factor {scale:g} of "
                         f"{TPCDS_TARGET_SCALE}: TPC-DS needs a whole scale factor >= 1")
    return round(scale)


@dataclass
class Planned:
    job: str
    fraction: float
    m: int
    rho: float | None = None  # None: generous memory
    shrink: str = FRACTION
    heap_mib: int | None = None  # executor memory of a fraction-shrunk run; None: generous
    evaluation: bool = False  # a test run: never used for fitting or form selection
    dataset: str | None = None  # None: the job's
    M_e_mib: int | None = None  # None: generous
    f_spark: float | None = None  # None: Spark's default, 0.6
    W: float | None = None
    C: float | None = None
    clamped: bool = False
    hours: float | None = None  # planned run time, when known better than `hours_p75`'s rule
    replicate: int = 0  # a repeat of the same configuration in one lease, from 1
    # spark.tcpp.gcProbe. Without idle probes the heap may shrink again (no NO_SHRINK), as
    # in leases 1-3: the setting the probe check compares against.
    probe: str = GC_PROBE

    def __post_init__(self) -> None:
        if self.dataset is None:
            self.dataset = JOBS[self.job].dataset

    @property
    def files(self) -> int:
        """Input units: parts read, or the scale factor of a SCALES dataset."""
        if DATASETS[self.dataset].kind == SCALES:
            return scale_factor(self.fraction)
        return round(self.fraction * TOTAL_FILES)

    @property
    def run_id(self) -> str:
        # A run at a set M_e and Spark's default f_spark, as the memory sweep's are.
        memory = (f"rho{self.rho:g}" if self.rho is not None
                  else f"me{self.M_e_mib}m" if self.M_e_mib else "gen")
        how = "-exec" if self.rho is not None and self.shrink == EXECUTOR else ""
        heap = f"-h{self.heap_mib / 1024:g}g" if self.heap_mib else ""
        again = f"-r{self.replicate + 1}" if self.replicate else ""
        probe = f"-{self.probe}probe" if self.probe != GC_PROBE else ""
        return (f"{self.job}-{self.fraction * 100:g}pct-m{self.m}-{memory}{how}{heap}"
                f"{probe}{again}")

    @property
    def basis(self) -> str:
        """The generous run of the same configuration, which measures W and C."""
        return Planned(self.job, self.fraction, self.m).run_id

    @property
    def phase(self) -> str:
        return "A" if self.m == 1 and self.fraction <= 0.02 else "B"

    @property
    def hours_p75(self) -> float:
        # From the first lease's generous runs: about 35 s plus 15 min per unit of input
        # fraction per machine (kmeans 2% on one machine: 49 s; 8%: 67 s; sort less),
        # scaled by the job's work factor. Shrunk runs may recompute or spill, so allow
        # three times as long.
        if self.hours is not None:
            return self.hours
        hours = 0.01 + 0.25 * JOBS[self.job].work * self.fraction / self.m
        return hours * (3.0 if self.rho else 1.0)


def waves() -> list[list[Planned]]:
    """Generous runs measure W and C before the shrunk runs that depend on them.

    In each wave the packer places two-machine and evaluation runs first and fills gaps
    with the one-machine Phase A runs, so if the lease runs short, grid runs are lost
    before the scale test.
    """
    grid = [Planned(j, 0.02, 1, rho, FRACTION, heap) for j in LEASE2_JOBS
            for heap in (None, SMALL_HEAP_MIB) for rho in RHOS
            if not (heap and j == "aggregate_zipf")]
    scale = [Planned(j, 0.08, 1, rho, FRACTION, evaluation=True)
             for j in SCALE_JOBS for rho in (1.5, 3.0)]
    executor = [Planned(j, 0.08, 1, rho, EXECUTOR, evaluation=True)
                for j in ("kmeans", "sort") for rho in (1.5, 3.0)]
    two_machines = [Planned(j, 0.16, 2, rho, FRACTION, evaluation=True)
                    for j in SCALE_JOBS for rho in (1.5, 3.0)]
    return [
        [Planned(j, f, 1) for j in LEASE2_JOBS for f in TRAIN_FRACTIONS]
        + [Planned(j, f, 2, evaluation=f > 0.08) for j in SCALE_JOBS for f in (0.04, 0.16)],
        two_machines + scale + executor + grid,
    ]


def generous_mib(machine: Machine) -> int:
    """Executor memory with room to spare: 4 executors, the driver and 16 GiB for the OS."""
    spare = machine.memory / MiB - DRIVER_MIB - 16 * 1024
    return int(min(GENEROUS_MIB, spare / E))


def as_sizes(value: dict | float | None) -> dict:
    """Measured input sizes per dataset (`measure_inputs`).

    Leases 1-3 recorded one number, the points' file size, which this turns into the same
    form. None: nothing measured, so every dataset falls back to its ``unit_bytes``.
    """
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    return {name: {"file_bytes": float(value)} for name in (DATASET, "rg256")}


def input_size(p: Planned, sizes: dict) -> tuple[float, float, dict]:
    """(s, file_bytes, inputs): the bytes on disk p reads, its input files' size, and its
    tables.

    Spark splits input by bytes on disk, so s and the task-count rule need the files'
    measured size. A TPC-DS run reads several tables, each scan splitting its own files,
    so ``inputs`` gives each table's bytes and file count (Config.inputs), and file_bytes
    is the largest part's. Before a lease measures them, a scale factor is
    TPCDS_SCALE_BYTES with no tables, and every scan falls back to the whole input.
    """
    data = DATASETS[p.dataset]
    measured = sizes.get(p.dataset, {})
    if data.kind == SCALES:
        at = measured.get("scales", {}).get(str(p.files), {}).get(JOBS[p.job].query)
        if at:
            inputs = {t: (float(b), int(f)) for t, (b, f) in at.get("tables", {}).items()}
            return float(at["bytes"]), float(at["largest"]), inputs
        s = p.files * data.unit_bytes
        return s, s / 2, {}  # store_sales is about half of query 25's bytes
    file_bytes = float(measured.get("file_bytes", data.unit_bytes))
    return p.files * file_bytes, file_bytes, {}


def _jobs_module(name: str):
    """A module of jobs/, which is not a package."""
    import importlib
    import sys

    jobs = str(Path(__file__).resolve().parents[1] / "jobs")
    if jobs not in sys.path:
        sys.path.insert(0, jobs)
    return importlib.import_module(name)


def characteristics(p: Planned) -> dict[str, float]:
    """What p's input is, beyond its size: the generator's fixed settings.

    Recorded as d_* columns for the baselines that describe a run by its data (C3O,
    Bellamy, the black box). Each is constant within a job, so the model's own fit, which
    takes only the d_* columns that vary (experiments/fit_store.py), leaves them out. Counts
    that grow with the input (rows, edges, scale factor) are left out too: s carries them.
    The names avoid distinct_keys and mean_record_size, which together would switch on the
    model's saturating aggregation candidate.
    """
    data = DATASETS[p.dataset]
    if data.generator in ("points", None):  # rg256: lease 1's points, larger row groups
        points = _jobs_module("points")
        return {"columns": float(FEATURES), "record_bytes": float((FEATURES + 2) * 8),
                "key_domain": float(points.KEY_DOMAIN), "zipf": float(points.ZIPF)}
    if data.generator == "graph":
        graph = _jobs_module("graph")
        a, b, c = graph.QUADRANTS
        return {"vertices": float(2**GRAPH_SCALE), "record_bytes": 16.0,
                "rmat_a": a, "rmat_b": b, "rmat_c": c}
    tpcds = _jobs_module("tpcds_data")
    tables = tpcds.query_tables(JOBS[p.job].query)
    return {"tables": float(len(tables)),
            "fact_tables": float(sum(t in tpcds.FACT_TABLES for t in tables))}


def config(p: Planned, machine: Machine, generous: int, skew: dict,
           sizes: dict | float | None = None, layout: tuple[int, int] = (E, C_E)) -> Config:
    """p's configuration. s is the bytes on disk p reads (`input_size`).

    Until a lease measures the files, each dataset's uncompressed estimate stands in.
    """
    job = JOBS[p.job]
    extra = {"f_spark": p.f_spark} if p.f_spark else {}
    d = characteristics(p)
    if job.key and job.key in skew:
        d["skew"] = skew[job.key]
    s, file_bytes, inputs = input_size(p, as_sizes(sizes))
    return Config(s=s, file_bytes=file_bytes, inputs=inputs, m=p.m, machine=machine,
                  M_e=(p.M_e_mib or generous) * MiB, e=layout[0], c_e=layout[1],
                  p=job.params, d=d,
                  shuffle_partitions=SHUFFLE_PARTITIONS, **extra)


def input_args(p: Planned) -> list[str]:
    """Where p's job reads its input: a prefix of parts, or one TPC-DS scale factor."""
    data = DATASETS[p.dataset]
    unit = "--scale" if data.kind == SCALES else "--files"
    return ["--input", data.path, unit, str(p.files)]


def java_options(p: Planned) -> str:
    """Executor JVM options: the GC log, and a heap kept from shrinking under idle probes."""
    return f"{GC_LOG} {NO_SHRINK}" if p.probe == "idle" else GC_LOG


def submit_command(p: Planned, hosts: list[str], generous: int) -> str:
    """The run, on the partition's first host; executor logs are fetched afterwards."""
    job = JOBS[p.job]
    results = f"{REMOTE_RESULTS}/{p.run_id}"
    limit = int(chameleon.run_limit(p.hours_p75, TIMEOUT_FACTOR)) - 30
    fraction = ["--conf", f"spark.memory.fraction={p.f_spark:.5f}"] if p.f_spark else []
    submit = shlex.join([
        "timeout", str(limit), f"{chameleon.SPARK_HOME}/bin/spark-submit",
        "--conf", f"spark.executor.memory={p.M_e_mib or generous}m",
        "--conf", f"spark.executor.cores={C_E}",
        "--conf", f"spark.cores.max={p.m * E * C_E}",
        "--conf", f"spark.driver.memory={DRIVER_MIB}m",
        "--conf", f"spark.buffer.pageSize={PAGE_SIZE}",
        "--conf", f"spark.sql.shuffle.partitions={SHUFFLE_PARTITIONS}",
        "--conf", f"spark.executor.extraJavaOptions={java_options(p)}",
        "--conf", f"spark.tcpp.gcProbe={p.probe}",
        "--conf", f"spark.tcpp.output={results}/events",
        "--conf", f"spark.pyspark.python={PYTHON}",
        "--conf", f"spark.pyspark.driver.python={PYTHON}", *fraction,
        f"jobs/{job.script}", *job.args, *input_args(p),
    ])
    fetch = "; ".join(
        f'ssh {h} "tar czf - -C {chameleon.SPARK_HOME}/work $app" > {results}/work-{h}.tgz '
        "2>/dev/null || true" for h in hosts)
    return "\n".join([
        "set -uo pipefail",
        f"rm -rf {results} && mkdir -p {results}/events && cd ~/tcpp",
        f"{submit} > {results}/driver.log 2>&1; rc=$?",
        f'app=$(basename "$(ls {results}/events/*.jsonl 2>/dev/null | head -1)" .jsonl)',
        f'if [ -n "$app" ]; then {fetch}; fi',
        "exit $rc",
    ])


def worker_memory_mib(planned: list[Planned], generous: int) -> int:
    largest = max(p.M_e_mib or generous for p in planned)
    return E * largest + 1024


def ingest(out: Path, p: Planned, machine: Machine, generous: int, skew: dict,
           run_id: str | None = None, sizes: dict | float | None = None,
           layout: tuple[int, int] = (E, C_E)):
    events = sorted((out / (run_id or p.run_id) / "events").glob("*.jsonl"))
    if not events:
        return None
    job = JOBS[p.job]
    return store.ingest_listener(store.read_events(events[0]),
                                 config(p, machine, generous, skew, sizes, layout),
                                 run_id or p.run_id, job.job_id, job.family, dataset=p.dataset)


def working_set(stages: pd.DataFrame) -> float:
    """The largest per-task working set over the job's stages.

    peakExecutionMemory counts whole Tungsten pages. The first lease left Spark to size
    them from the pool (64 MiB at 32 GiB executors), so a sort task holding 10 MiB
    reported 66 MiB. With the page size fixed, the page is a real minimum: a sorter
    needs one to run at all, so W is taken as measured.
    """
    return float(stages["W_p95"].max())


def set_memory(p: Planned, out: Path, machine: Machine, generous: int, skew: dict,
               measured: dict, sizes: dict | None = None) -> None:
    """M_e or f_spark for p's target rho, from the generous run of the same configuration."""
    if p.basis not in measured:
        tables = ingest(out, Planned(p.job, p.fraction, p.m), machine, generous, skew,
                        sizes=sizes)
        if tables is None:
            raise RuntimeError(f"no events from {p.basis}, so no W and C for {p.run_id}")
        measured[p.basis] = working_set(tables[1]), float(tables[1]["C"].max())
    p.W, p.C = measured[p.basis]
    if p.shrink == FRACTION:
        p.M_e_mib = p.heap_mib
        p.f_spark = profiling.fraction_for_pressure(p.rho, p.W, p.C, C_E,
                                                    (p.heap_mib or generous) * MiB)
    else:
        wanted = profiling.memory_for_pressure(p.rho, p.W, p.C, C_E) / MiB
        p.M_e_mib = max(math.ceil(wanted), MIN_EXECUTOR_MIB)
        p.clamped = wanted < MIN_EXECUTOR_MIB
    if p.shrink == FRACTION:
        # Both floors: the pool share per task, and the job's user memory per task.
        reason = profiling.step2_floor(p.f_spark, (p.M_e_mib or generous) * MiB, C_E,
                                       PAGE_BYTES, MIN_TASK_PAGES,
                                       profiling.user_memory_floor(p.job))
        if reason:
            raise ValueError(reason)
        return
    share = (p.f_spark or 0.6) * ((p.M_e_mib or generous) - 300) * MiB / C_E
    if share < MIN_TASK_PAGES * PAGE_BYTES:
        raise ValueError(f"pool share per task {share / MiB:.1f} MiB is under "
                         f"{MIN_TASK_PAGES} pages, where sorters fail instead of spilling")


def batch_plan(wave: list[Planned], nodes: int = NODES, scale: float = 1.0) -> BatchPlan:
    """The wave packed onto ``nodes`` nodes, each run taking ``scale`` times its p75."""
    requests = [RunRequest(p.run_id, JOBS[p.job].job_id, p.m, p.hours_p75 * scale, NODE_TYPE,
                           phase=p.phase, evaluation=p.evaluation) for p in wave]
    return BatchPlan(NODE_TYPE, nodes, chameleon.CPU_RATE, pack(requests, nodes))


def run_wave(cluster, wave: list[Planned], out: Path, generous: int,
             deadline: float | None = None) -> list[chameleon.RunRecord]:
    plan = batch_plan(wave, len(cluster.hosts))
    by_id = {p.run_id: p for p in wave}
    worker_mib = worker_memory_mib(wave, generous)

    def commands(slot, hosts):
        p = by_id[slot.run.run_id]
        setup = chameleon.spark_partition_script(hosts, worker_cores=E * C_E,
                                                 worker_memory_mib=worker_mib)
        teardown = chameleon.spark_teardown_script(hosts)
        return chameleon.RunCommand(submit_command(p, hosts, generous),
                                    f"{REMOTE_RESULTS}/{p.run_id}",
                                    setup=f"bash -c {shlex.quote(setup)}",
                                    teardown=f"bash -c {shlex.quote(teardown)}")

    return chameleon.run_batch(plan, cluster, commands, out, timeout_factor=TIMEOUT_FACTOR,
                               deadline=deadline)


def save(out: Path, planned: list[Planned], records: list, extra: dict) -> None:
    rows = {r.run_id: {**asdict(r), "ok": r.ok} for r in records}
    manifest = {
        **extra,
        "runs": [{**asdict(p), "run_id": p.run_id, "basis": p.basis, "files": p.files,
                  "phase": p.phase, "record": rows.get(p.run_id)} for p in planned],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))


# Input data: what a plan reads, generated on every node before the first run.


def data_needs(planned: list[Planned]) -> dict[str, list[int]]:
    """Dataset -> input units to generate: the largest part count, or every scale factor."""
    units: dict[str, set[int]] = {}
    for p in planned:
        units.setdefault(p.dataset, set()).add(p.files)
    return {name: sorted(found) if DATASETS[name].kind == SCALES else [max(found)]
            for name, found in units.items()}


def data_queries(planned: list[Planned]) -> dict[str, list[str]]:
    """SCALES dataset -> the queries whose tables it needs."""
    queries: dict[str, set[str]] = {}
    for p in planned:
        if DATASETS[p.dataset].kind == SCALES:
            queries.setdefault(p.dataset, set()).add(JOBS[p.job].query)
    return {name: sorted(found) for name, found in queries.items()}


def disk_needed(needs: dict[str, list[int]]) -> float:
    """Bytes the generated data takes on each node, with 20% to spare."""
    return 1.2 * sum(DATASETS[name].unit_bytes * (sum(units) if DATASETS[name].kind == SCALES
                                                  else units[-1])
                     for name, units in needs.items())


def data_commands(needs: dict[str, list[int]], queries: dict[str, list[str]],
                  root: str = DATA_ROOT, kit: str = KIT,
                  python: str = ".venv/bin/python") -> list[str]:
    """Shell commands, run from the repository on every node, that write the data.

    Each generator skips parts that already exist, so a node keeps data across leases
    only if the node does, and rerunning a command costs little.
    """
    commands = []
    for name, units in needs.items():
        data = DATASETS[name]
        path = f"{root}/{name}"
        if data.generator == "points":
            commands.append(f"{python} jobs/points.py {path} --files {units[-1]} "
                            f"--rows {PART_ROWS} --features {FEATURES} "
                            f"--row-group-rows {ROW_GROUP_ROWS}")
        elif data.generator == "graph":
            commands.append(f"{python} jobs/graph.py {path} --files {units[-1]} "
                            f"--scale {GRAPH_SCALE}")
        elif data.generator == "tpcds":
            build = f"{python} jobs/tpcds_data.py build {kit} >/dev/null"
            commands.append(" && ".join(
                [build] + [f"{python} jobs/tpcds_data.py generate {path} --kit {kit} "
                           f"--scale {scale} --query {query} >/dev/null"
                           for scale in units for query in queries.get(name, [])]))
        else:
            raise ValueError(f"dataset {name} has no generator")
    return commands


def measure_inputs(needs: dict[str, list[int]], queries: dict[str, list[str]],
                   root: str = DATA_ROOT) -> dict:
    """The skew of each key column and the input sizes the runs table needs.

    PARTS: the first part's size and its key columns' skew. SCALES: per scale factor and
    query, the bytes of the query's tables, their largest part, and each table's bytes and
    part count.
    """
    import sys  # jobs/ is not a package
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jobs"))
    import tpcds_data

    from tcpp.collect.data_profile import profile_parquet

    skew, sizes = {}, {}
    for name, units in needs.items():
        data, path = DATASETS[name], Path(root) / name
        if data.kind == PARTS:
            part = path / "part-00000.parquet"
            sizes[name] = {"file_bytes": part.stat().st_size}
            for key in data.keys:
                skew[key] = profile_parquet(str(part), key=key, sample_rate=1.0)["skew"]
            continue
        scales = {}
        for scale in units:
            dataset = tpcds_data.dataset(path, scale)
            scales[str(scale)] = {}
            for query in queries.get(name, []):
                tables = {table: [part.stat().st_size for part in tpcds_data.parts(dataset, table)]
                          for table in tpcds_data.query_tables(query)}
                bytes_ = [size for parts in tables.values() for size in parts]
                scales[str(scale)][query] = {
                    "bytes": sum(bytes_), "largest": max(bytes_),
                    "tables": {t: [sum(parts), len(parts)] for t, parts in tables.items()}}
        sizes[name] = {"scales": scales}
    return {"skew": skew, "inputs": sizes}


def measure_command(needs: dict[str, list[int]], queries: dict[str, list[str]]) -> str:
    """`measure_inputs` on a node, printing JSON."""
    return ("cd ~/tcpp && .venv/bin/python experiments/memory_regime.py measure "
            f"--needs {shlex.quote(json.dumps(needs))} "
            f"--queries {shlex.quote(json.dumps(queries))}")


def merge_needs(*needs: dict[str, list[int]]) -> dict[str, list[int]]:
    """Needs of several plans together (`data_needs`)."""
    units: dict[str, set[int]] = {}
    for need in needs:
        for name, found in need.items():
            units.setdefault(name, set()).update(found)
    return {name: sorted(found) if DATASETS[name].kind == SCALES else [max(found)]
            for name, found in units.items()}


def new_bytes(needs: dict[str, list[int]], present: dict[str, list[int]]) -> float:
    """Bytes ``needs`` adds on each node to the data ``present`` (`disk_needed`)."""
    return disk_needed(merge_needs(needs, present)) - disk_needed(present)


def merge_inputs(old: dict, new: dict) -> dict:
    """`measure_inputs` results of two waves together; the newer wins where both measured."""
    skew = {**old.get("skew", {}), **new.get("skew", {})}
    inputs = {name: dict(sizes) for name, sizes in old.get("inputs", {}).items()}
    for name, sizes in new.get("inputs", {}).items():
        merged = {**inputs.get(name, {}), **sizes}
        if "scales" in sizes:
            merged["scales"] = {**inputs.get(name, {}).get("scales", {}), **sizes["scales"]}
        inputs[name] = merged
    return {"skew": skew, "inputs": inputs}


def free_disk(cluster) -> float:
    """Bytes free in the home directory of the fullest node."""
    return min(float(r.stdout) for r in cluster.run_all("df --output=avail -B1 $HOME | tail -1"))


def prepare_data(cluster, planned: list[Planned],
                 present: dict[str, list[int]] | None = None) -> dict:
    """Generate the data ``planned`` reads on every node; return what `measure_inputs` finds.

    ``present`` is what earlier waves generated: generators skip existing parts, so only
    the rest needs room.
    """
    needs, queries = data_needs(planned), data_queries(planned)
    need, free = new_bytes(needs, present or {}), free_disk(cluster)
    if free < need:
        raise RuntimeError(f"only {free / GiB:.0f} GiB free, need {need / GiB:.0f}")
    for command in data_commands(needs, queries):
        cluster.run_all(f"cd ~/tcpp && {command}")
    return json.loads(cluster.run(cluster.head, measure_command(needs, queries)).stdout)


@dataclass
class Progress:
    """What a lease has done so far, for waves planned from earlier ones (`run`)."""

    out: Path
    records: list
    free_bytes: float  # on the fullest node, before this wave's data
    present: dict[str, list[int]]  # data generated so far (`data_needs`)
    inputs: dict  # `measure_inputs` so far
    hours_left: float  # until the lease ends
    machine: Machine | None = None  # as calibrated on the lease
    generous: int | None = None  # executor memory of a generous run, MiB


def run(args, plan=waves, name: str = "tcpp-memregime", results: Path = RESULTS,
        hours: float = LEASE_HOURS, gate=None, nodes: int = NODES,
        stop_by: float | None = None) -> None:
    """Lease ``nodes`` nodes, run ``plan()``'s waves in order, release.

    A wave is a list of runs, or a function of the lease's `Progress` returning one, for
    runs planned from earlier waves' results. Each wave's data is generated just before
    it, so a lease stopped early never writes the larger inputs. ``gate(out,
    wave_records)``, if given, runs after each wave and returns a reason to stop the
    remaining waves, or None to go on. ``stop_by`` (epoch seconds) is a hard stop: no wave
    starts after it, and runs are cut off by it (`chameleon.run_batch`'s deadline).
    """
    # The listener jar and the Spark tarball, checked (and Spark fetched) before paying.
    chameleon.spark_inputs(".")
    started = time.time()
    cluster = chameleon.provision(
        name, NODE_TYPE, nodes, hours, key_name=args.key_name,
        key_file=str(Path(args.key_file).expanduser()), floating_ip=args.floating_ip,
        rate=chameleon.CPU_RATE, site=SITE, lease_id=getattr(args, "lease_id", None))
    out = results / cluster.lease_id
    out.mkdir(parents=True, exist_ok=True)
    print(f"lease {cluster.lease_id}: hosts {cluster.hosts}", flush=True)
    planned: list[Planned] = []
    records: list[chameleon.RunRecord] = []
    extra = {"lease_id": cluster.lease_id, "node_type": NODE_TYPE, "hosts": cluster.hosts,
             "e": E, "c_e": C_E, "total_files": TOTAL_FILES, "part_bytes": PART_BYTES,
             "row_group_rows": ROW_GROUP_ROWS, "page_size": PAGE_SIZE,
             "shuffle_partitions": SHUFFLE_PARTITIONS, "skipped": [], "data_minutes": []}
    try:
        chameleon.prepare_nodes(cluster, ".", gpu=False, spark=True)
        print(f"prepared after {(time.time() - started) / 60:.0f} min", flush=True)
        try:
            calibration = chameleon.calibrate(cluster, CALIBRATION)
            machine = calibration.to_machine()
            extra["calibration"] = calibration.to_json()
        except Exception as error:  # noqa: BLE001 - the runs need cores and memory only
            print(f"calibration failed: {error}", flush=True)
            cores = int(cluster.run(cluster.head, "nproc").stdout)
            memory = int(cluster.run(cluster.head, "free -b | awk '/Mem:/ {print $2}'").stdout)
            machine = Machine(NODE_TYPE, cores, memory, 0.0, 0.0)
        generous = extra["generous_mib"] = generous_mib(machine)
        if generous < 4 * 1024:
            raise RuntimeError(f"{machine.memory / GiB:.0f} GiB per node is too little")
        extra["disk_free_bytes"] = free_disk(cluster)
        present: dict[str, list[int]] = {}
        measured_inputs: dict = {}
        measured: dict = {}
        # run_batch keeps 5 minutes before its deadline to copy results back.
        deadline = stop_by + 300.0 if stop_by else None
        for number, wave in enumerate(plan(), 1):
            if stop_by and time.time() >= stop_by - 300.0:
                extra["stopped"] = f"hard stop before wave {number}"
                print(f"hard stop: wave {number} and later not run", flush=True)
                break
            if callable(wave):
                end = cluster.deadline or started + hours * 3600.0
                if stop_by:
                    end = min(end, stop_by)
                wave = wave(Progress(out, records, free_disk(cluster), present,
                                     measured_inputs, (end - time.time()) / 3600.0,
                                     machine, generous))
            if not wave:
                continue
            ready = time.time()
            measured_inputs = merge_inputs(measured_inputs, prepare_data(cluster, wave, present))
            present = merge_needs(present, data_needs(wave))
            extra["data_minutes"].append((time.time() - ready) / 60)
            skew = extra["skew"] = measured_inputs["skew"]
            sizes = extra["inputs"] = measured_inputs["inputs"]
            # Leases 1-3 recorded the points' file size alone; ingest still reads it here.
            extra["file_bytes"] = sizes.get(DATASET, {}).get("file_bytes")
            print(f"wave {number} data ready after {(time.time() - started) / 60:.0f} min "
                  f"({extra['data_minutes'][-1]:.1f} min); skew {skew}", flush=True)
            # Runs whose memory is set already (retries of failed runs) keep it.
            for p in [p for p in wave if p.rho is not None and not (p.f_spark or p.M_e_mib)]:
                try:
                    set_memory(p, out, machine, generous, skew, measured, sizes)
                except (RuntimeError, ValueError, KeyError) as error:
                    print(f"skipping {p.run_id}: {error}", flush=True)
                    extra["skipped"].append({"run_id": p.run_id, "reason": str(error)})
                    wave.remove(p)
            planned += wave
            save(out, planned, records, extra)
            done = run_wave(cluster, wave, out, generous, deadline)
            records += done
            save(out, planned, records, extra)
            for record in done:
                print(f"wave {number} {record.run_id}: rc={record.returncode} "
                      f"{record.end_time - record.start_time:.0f}s {record.note}", flush=True)
            stop = gate(out, done) if gate else None
            if stop:
                extra["stopped"] = stop
                print(f"stopping after wave {number}: {stop}", flush=True)
                break
    finally:
        su = cluster.release()
        extra["su"] = su
        save(out, planned, records, extra)
        kept = " (lease and servers kept)" if cluster.attached else ""
        print(f"released{kept} after {(time.time() - started) / 60:.0f} min, {su:.2f} SU; "
              f"results in {out}", flush=True)


def spread(out: Path, record, machines: int) -> str | None:
    """Why ``record``'s run did not use ``machines`` machines, or None if it did.

    It must have succeeded, run tasks on every host, and read shuffle data remotely.
    Until spark.driver.host was set, runs planned on two machines ran on one.
    """
    if not record.ok:
        return f"{record.run_id} failed (rc={record.returncode}) {record.note}"
    hosts = task_hosts(out / record.run_id)
    if len(hosts) < machines:
        return f"{record.run_id}: tasks ran on {len(hosts)} host(s): {sorted(hosts)}"
    remote = sum(t["shuffle_remote_bytes"] for t in _task_events(out / record.run_id))
    if remote <= 0:
        return f"{record.run_id}: no shuffle bytes were read from another machine"
    print(f"{record.run_id}: tasks on {len(hosts)} hosts, {remote / GiB:.2f} GiB read "
          "remotely", flush=True)
    return None


# Analysis.


def _log_counts(path: Path) -> dict:
    text = path.read_text(errors="replace") if path.exists() else ""
    iterations = re.search(r"iterations=(\d+)", text)
    return {
        "oom": text.count("OutOfMemoryError"),
        "executor_lost": text.count("ExecutorLostFailure"),
        "iterations": int(iterations.group(1)) if iterations else None,
    }


def _events(run_dir: Path) -> list[dict]:
    paths = sorted((run_dir / "events").glob("*.jsonl"))
    return store.read_events(paths[0]) if paths else []


def _task_events(run_dir: Path) -> list[dict]:
    return [e for e in _events(run_dir) if e["event"] == "task"]


def probe_fields(events: list[dict], T: float) -> dict:
    """What the plugin's forced collections cost a run (`GC_PROBE`).

    The idle probes, the longest pause of any probe, and the largest share of T one
    executor spent paused in probes. A pause only delays the job when a stage starts
    during it, so the share is an upper bound on the slowdown.
    """
    gc = store.gc_rows(events, "")
    gc = gc[(gc["probe"] != "") & (gc["executor_id"] != "driver")]
    if gc.empty:
        return {"probes_idle": 0, "probe_pause_max_ms": np.nan, "probe_pause_share": np.nan}
    paused = gc.groupby("executor_id")["duration"].sum().max()
    return {"probes_idle": int((gc["probe"] == "idle").sum()),
            "probe_pause_max_ms": 1000.0 * float(gc["duration"].max()),
            "probe_pause_share": float(paused / T) if T > 0 else np.nan}


_GC_PAUSE = re.compile(r"(\d+)([KMG])->(\d+)([KMG])\(\d+[KMG]\)")
_UNIT = {"K": 1 / 1024, "M": 1.0, "G": 1024.0}


def live_heap_mib(run_dir: Path) -> list[float]:
    """Heap in use after each GC pause, in MiB, from every executor's GC log."""
    after = []
    for archive in run_dir.glob("work-*.tgz"):
        try:
            with tarfile.open(archive) as tar:
                for member in tar.getmembers():
                    if not member.name.endswith("gc.log"):
                        continue
                    text = tar.extractfile(member).read().decode(errors="replace")
                    after += [float(m.group(3)) * _UNIT[m.group(4)]
                              for m in _GC_PAUSE.finditer(text)]
        except (tarfile.TarError, OSError, EOFError):
            continue
    return after


_PLANNED_FIELDS = ("job", "fraction", "m", "rho", "shrink", "heap_mib", "evaluation",
                   "dataset", "M_e_mib", "f_spark", "W", "C", "clamped", "hours", "replicate",
                   "probe")
# The first lease's manifest predates these fields; replicates came with the profiling lease.
_FIRST_LEASE = {"shrink": EXECUTOR, "dataset": "rg256", "f_spark": None, "heap_mib": None,
                "evaluation": False, "replicate": 0, "probe": GC_PROBE}


def planned_from(entry: dict) -> Planned:
    return Planned(**{k: entry.get(k, _FIRST_LEASE.get(k)) for k in _PLANNED_FIELDS})


def summarize(out: Path) -> pd.DataFrame:
    manifest = json.loads((out / "manifest.json").read_text())
    machine = Machine(manifest["node_type"], 0, 0.0, 0.0, 0.0)
    generous = manifest.get("generous_mib", GENEROUS_MIB)
    skew = manifest.get("skew", {})
    sizes = as_sizes(manifest.get("inputs") or manifest.get("part_bytes", PART_BYTES))
    rows = []
    for entry in manifest["runs"]:
        p, run_id = planned_from(entry), entry["run_id"]
        fields = {k: getattr(p, k) for k in _PLANNED_FIELDS}
        record = entry.get("record") or {}
        row = {"run_id": run_id, **fields, "phase": p.phase, "ok": record.get("ok"),
               "note": record.get("note", ""), **_log_counts(out / run_id / "driver.log")}
        tables = (ingest(out, p, machine, generous, skew, run_id, sizes, layout(manifest))
                  if record else None)
        if tables is not None:
            runs, stages, tasks = tables
            everything = _events(out / run_id)
            events = [e for e in everything if e["event"] == "task"]
            live = live_heap_mib(out / run_id)
            row.update(
                T=float(runs["T"].iloc[0]),
                spill_disk=float(stages["S"].sum()),
                spill_memory=float(stages["S_memory"].sum()),
                spilled_stages=int((stages["S"] > 0).sum()),
                gc=float(tasks["gc_time"].sum() / max(tasks["duration"].sum(), 1e-9)),
                input_bytes=input_size(p, sizes)[0],
                executors=len({e["executor_id"] for e in events}),
                failed_tasks=sum(not e.get("successful", True) for e in events),
                live_heap_max_mib=max(live) if live else np.nan,
                gc_pauses=len(live),
                M_base_mib=float(runs["M_base"].iloc[0]) / MiB,  # the plugin's; NaN without it
                M_jvm_mib=float(runs["M_jvm"].iloc[0]) / MiB,
                **probe_fields(everything, float(runs["T"].iloc[0])),
            )
        rows.append(row)
    frame = pd.DataFrame(rows)
    if "T" in frame:
        base = frame[frame["rho"].isna()].set_index(["job", "dataset", "fraction", "m"])["T"]
        frame["slowdown"] = [
            row.T / base.get((row.job, row.dataset, row.fraction, row.m), np.nan)
            for row in frame.itertuples()]
        frame["spill_per_byte"] = frame["spill_disk"] / frame["input_bytes"]
        U_e = frame["f_spark"].fillna(0.6) * (frame["M_e_mib"].fillna(generous) * MiB
                                               - 300 * MiB)
        frame["rho_achieved"] = (layout(manifest)[1] * frame["W"] + frame["C"]) / U_e
    return frame


def analyze(args) -> None:
    frame = summarize(Path(args.out))
    columns = [c for c in ("run_id", "ok", "evaluation", "M_e_mib", "f_spark", "rho",
                           "rho_achieved", "clamped", "T", "slowdown", "spill_per_byte",
                           "spilled_stages", "gc", "live_heap_max_mib", "M_base_mib",
                           "probes_idle", "probe_pause_max_ms", "probe_pause_share", "executors",
                           "failed_tasks", "oom", "executor_lost", "iterations", "note")
               if c in frame]
    with pd.option_context("display.width", 250, "display.max_columns", None,
                           "display.max_rows", None, "display.float_format", "{:.3g}".format):
        print(frame[columns].to_string(index=False))
    frame.to_csv(Path(args.out) / "summary.csv", index=False)


# Ingestion into the runs / stages / tasks store.


_GRANT = re.compile(r"Granted executor ID \S+/(\d+) on hostPort ([^\s:]+):")


def task_hosts(run_dir: Path) -> set[str]:
    """Hosts whose executors ran at least one task.

    From the task events where the listener records hosts, else from the driver log's
    executor grants. Until spark.driver.host was set, executors on every host but the
    driver's failed to resolve the driver and died, so runs planned on two machines ran
    on one.
    """
    recorded = {e["host"] for e in _task_events(run_dir) if e.get("host")}
    if recorded:
        return recorded
    log = run_dir / "driver.log"
    granted = dict(_GRANT.findall(log.read_text(errors="replace"))) if log.exists() else {}
    return {granted[e["executor_id"]] for e in _task_events(run_dir)
            if e["executor_id"] in granted}


def store_phase(p: Planned) -> str:
    """A1 and A2 for Phase A steps 1 and 2, as the evaluation harness names them; else B."""
    if p.m == 1 and p.fraction <= 0.02 and not p.evaluation:
        return "A1" if p.rho is None else "A2"
    return "B"


def file_bytes_from_reads(out: Path, manifest: dict, machine: Machine) -> float:
    """Bytes per input file on disk, for leases that did not record it, from Sort's scans.

    Sort reads every column, so its scan's input bytes are the files' size plus the
    Parquet footers each task reads again; the run with the fewest tasks per file is the
    least inflated (332.05 MiB per file in lease 2, against 333.64 MiB at 2 files).
    """
    sizes = []
    for entry in manifest["runs"]:
        if entry["job"] != "sort" or not (entry.get("record") or {}).get("ok"):
            continue
        p = planned_from(entry)
        tables = ingest(out, p, machine, manifest.get("generous_mib", GENEROUS_MIB),
                        manifest.get("skew", {}), entry["run_id"], layout=layout(manifest))
        if tables is not None and p.files:
            sizes.append(float(tables[1]["V_read"].max()) / p.files)
    if not sizes:
        raise SystemExit(f"{out} has no file size and no Sort run to infer it from")
    return min(sizes)


def layout(manifest: dict) -> tuple[int, int]:
    """(executors per machine, cores per executor) a lease ran with."""
    return int(manifest.get("e", 4)), int(manifest.get("c_e", 8))


def ingest_store(args) -> None:
    """Append a lease's successful runs to the store, evaluation runs marked as such.

    Run ids get the lease id's first 8 characters as a prefix, since every lease reuses
    the plan's names. Ingesting a lease twice adds nothing. A run is recorded with the
    machines that ran its tasks, which for the first two leases' two-machine runs is one.
    """
    out = Path(args.out)
    manifest = json.loads((out / "manifest.json").read_text())
    if "calibration" not in manifest:
        raise SystemExit(f"{out} has no calibration, so no machine for the runs table")
    machine = chameleon.NodeTypeCalibration.from_json(manifest["calibration"]).to_machine(
        rate=chameleon.CPU_RATE)
    generous = manifest.get("generous_mib", GENEROUS_MIB)
    skew = manifest.get("skew", {})
    sizes = as_sizes(manifest.get("inputs")
                     or manifest.get("file_bytes") or file_bytes_from_reads(out, manifest, machine))
    used = {planned_from(entry).dataset for entry in manifest["runs"]}
    for name, measured in sizes.items():
        if name in used and "file_bytes" in measured:
            print(f"{name}: input files of {measured['file_bytes'] / MiB:.2f} MiB on disk")
    records, sources = [], {}
    for entry in manifest["runs"]:
        record = entry.get("record")
        if not record:
            continue
        p = planned_from(entry)
        record = {k: v for k, v in record.items() if k != "ok"}
        records.append(chameleon.RunRecord(**{
            **record, "hosts": tuple(record["hosts"]), "co_runners": tuple(record["co_runners"])}))
        job = JOBS[p.job]
        events = sorted((out / entry["run_id"] / "events").glob("*.jsonl"))
        cfg = config(p, machine, generous, skew, sizes, layout(manifest))
        used = len(task_hosts(out / entry["run_id"]))
        if used > p.m:
            # Workers outside the partition joined it (the smoke lease's one-machine runs
            # got an 8-machine cluster's idle workers), on hosts other runs may have used.
            print(f"  {entry['run_id']}: planned on {p.m} machines, ran on {used}; skipped")
            continue
        if 0 < used < p.m:
            print(f"  {entry['run_id']}: planned on {p.m} machines, ran on {used}")
            cfg = cfg.with_(m=used)
        sources[entry["run_id"]] = chameleon.RunSource(
            cfg, job.job_id, job.family,
            events[0] if events else out / entry["run_id"] / "events" / "missing.jsonl",
            {"source": store.EVALUATION if p.evaluation else store.PROFILING,
             "phase": store_phase(p), "dataset": p.dataset})
    ingested, skipped = chameleon.ingest_batch(
        records, sources, store.Store(Path(args.store)),
        id_prefix=getattr(args, "prefix", None) or manifest["lease_id"][:8] + "-")
    print(f"ingested {len(ingested)} runs into {args.store}")
    for run_id, reason in sorted(skipped.items()):
        print(f"  skipped {run_id}: {reason}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    go = sub.add_parser("run")
    go.add_argument("--key-name", required=True)
    go.add_argument("--key-file", required=True)
    go.add_argument("--floating-ip")
    look = sub.add_parser("analyze")
    look.add_argument("out")
    load = sub.add_parser("ingest")
    load.add_argument("out")
    load.add_argument("--store", default=str(STORE))
    gauge = sub.add_parser("measure", help="run on a node by `prepare_data`")
    gauge.add_argument("--needs", required=True)
    gauge.add_argument("--queries", default="{}")
    gauge.add_argument("--root", default=DATA_ROOT)
    args = parser.parse_args()
    if args.command == "measure":
        print(json.dumps(measure_inputs(json.loads(args.needs), json.loads(args.queries),
                                        args.root)))
        return
    {"run": run, "analyze": analyze, "ingest": ingest_store}[args.command](args)


if __name__ == "__main__":
    main()
