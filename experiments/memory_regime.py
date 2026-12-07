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
does not track the memory settings, and logs executor GC, whose live heap after
collection gives M_base. A sorter cannot spill without one page and its pointer array:
with less, Spark fails the task ("Unable to acquire memory") instead. Runs therefore use
64 shuffle partitions, which keeps reduce tasks well above a page at 2%, and a shrunk
run whose pool share per task would fall below MIN_TASK_PAGES pages is skipped.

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

from tscm.collect import store
from tscm.design import chameleon, profiling
from tscm.design.packing import BatchPlan, RunRequest, pack
from tscm.model import Config, GiB, Machine, MiB

NODE_TYPE = "compute_cascadelake_r"
NODES = 2
LEASE_HOURS = 4.0  # released as soon as the runs finish
TOTAL_FILES = 400  # s_target: 400 parts of 272 MiB
PART_ROWS, FEATURES = 2**20, 32
PART_BYTES = PART_ROWS * (FEATURES + 2) * 8  # the features and two int64 keys
ROW_GROUP_ROWS = 2**15  # 8.5 MiB row groups; the first lease used one 256 MiB group per part
DATASET = "rg8"
DATA = f"/home/cc/tscm-data/{DATASET}"
REMOTE_RESULTS = "/home/cc/tscm-results"
PYTHON = "/home/cc/tscm/.venv/bin/python"
E, C_E = 4, 8  # executors per machine and cores per executor: 32 of the node's cores
GENEROUS_MIB = 32 * 1024  # at most; less if 4 executors, the driver and the OS would not fit
SMALL_HEAP_MIB = 2 * 1024
DRIVER_MIB = 8 * 1024
PAGE_SIZE, PAGE_BYTES = "1m", MiB  # fixed, or Spark sizes pages from the pool
MIN_TASK_PAGES = 4  # pool share per task below which sorters fail instead of spilling
SHUFFLE_PARTITIONS = 64
GC_LOG = "-Xlog:gc:file=gc.log"  # in each executor's work directory, fetched with its logs
MIN_EXECUTOR_MIB = 450  # Spark refuses executors below 1.5 x its 300 MiB reserve
TIMEOUT_FACTOR = 3.0
EXECUTOR, FRACTION = "executor", "fraction"  # what a shrunk run shrinks
RHOS = (0.8, 1.25, 1.5, 2.0, 3.0, 5.0)
TRAIN_FRACTIONS = (0.005, 0.01, 0.02, 0.08)
RESULTS = Path("results/memory-regime")
STORE = Path("results/store")


@dataclass(frozen=True)
class Job:
    script: str
    args: tuple[str, ...]
    job_id: str
    family: str
    key: str | None = None  # the key column, whose skew is the run's skew feature
    params: dict = field(default_factory=dict)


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
}
SCALE_JOBS = ("kmeans", "sort", "aggregate", "join")


@dataclass
class Planned:
    job: str
    fraction: float
    m: int
    rho: float | None = None  # None: generous memory
    shrink: str = FRACTION
    heap_mib: int | None = None  # executor memory of a fraction-shrunk run; None: generous
    evaluation: bool = False  # a test run: never used for fitting or form selection
    dataset: str = DATASET
    M_e_mib: int | None = None  # None: generous
    f_spark: float | None = None  # None: Spark's default, 0.6
    W: float | None = None
    C: float | None = None
    clamped: bool = False

    @property
    def files(self) -> int:
        return round(self.fraction * TOTAL_FILES)

    @property
    def run_id(self) -> str:
        memory = "gen" if self.rho is None else f"rho{self.rho:g}"
        how = "-exec" if self.rho is not None and self.shrink == EXECUTOR else ""
        heap = f"-h{self.heap_mib / 1024:g}g" if self.heap_mib else ""
        return f"{self.job}-{self.fraction * 100:g}pct-m{self.m}-{memory}{how}{heap}"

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
        # fraction per machine (kmeans 2% on one machine: 49 s; 8%: 67 s; sort less).
        # Shrunk runs may recompute or spill, so allow three times as long.
        hours = 0.01 + 0.25 * self.fraction / self.m
        return hours * (3.0 if self.rho else 1.0)


def waves() -> list[list[Planned]]:
    """Generous runs measure W and C before the shrunk runs that depend on them.

    In each wave the packer places two-machine and evaluation runs first and fills gaps
    with the one-machine Phase A runs, so if the lease runs short, grid runs are lost
    before the scale test.
    """
    grid = [Planned(j, 0.02, 1, rho, FRACTION, heap) for j in JOBS
            for heap in (None, SMALL_HEAP_MIB) for rho in RHOS
            if not (heap and j == "aggregate_zipf")]
    scale = [Planned(j, 0.08, 1, rho, FRACTION, evaluation=True)
             for j in SCALE_JOBS for rho in (1.5, 3.0)]
    executor = [Planned(j, 0.08, 1, rho, EXECUTOR, evaluation=True)
                for j in ("kmeans", "sort") for rho in (1.5, 3.0)]
    two_machines = [Planned(j, 0.16, 2, rho, FRACTION, evaluation=True)
                    for j in SCALE_JOBS for rho in (1.5, 3.0)]
    return [
        [Planned(j, f, 1) for j in JOBS for f in TRAIN_FRACTIONS]
        + [Planned(j, f, 2, evaluation=f > 0.08) for j in SCALE_JOBS for f in (0.04, 0.16)],
        two_machines + scale + executor + grid,
    ]


def generous_mib(machine: Machine) -> int:
    """Executor memory with room to spare: 4 executors, the driver and 16 GiB for the OS."""
    spare = machine.memory / MiB - DRIVER_MIB - 16 * 1024
    return int(min(GENEROUS_MIB, spare / E))


def config(p: Planned, machine: Machine, generous: int, skew: dict,
           file_bytes: float = PART_BYTES) -> Config:
    """p's configuration. s is bytes on disk: p.files Parquet parts of ``file_bytes`` each.

    The default, the parts' uncompressed size, stands in until a lease measures the file.
    """
    job = JOBS[p.job]
    extra = {"f_spark": p.f_spark} if p.f_spark else {}
    d = {"skew": skew[job.key]} if job.key and job.key in skew else {}
    return Config(s=p.files * file_bytes, file_bytes=file_bytes, m=p.m, machine=machine,
                  M_e=(p.M_e_mib or generous) * MiB, e=E, c_e=C_E, p=job.params, d=d,
                  shuffle_partitions=SHUFFLE_PARTITIONS, **extra)


def submit_command(p: Planned, hosts: list[str], generous: int) -> str:
    """The run, on the partition's first host; executor logs are fetched afterwards."""
    job = JOBS[p.job]
    results = f"{REMOTE_RESULTS}/{p.run_id}"
    limit = int(max(p.hours_p75 * 3600.0 * TIMEOUT_FACTOR, 60.0)) - 30
    fraction = ["--conf", f"spark.memory.fraction={p.f_spark:.5f}"] if p.f_spark else []
    submit = shlex.join([
        "timeout", str(limit), f"{chameleon.SPARK_HOME}/bin/spark-submit",
        "--conf", f"spark.executor.memory={p.M_e_mib or generous}m",
        "--conf", f"spark.executor.cores={C_E}",
        "--conf", f"spark.cores.max={p.m * E * C_E}",
        "--conf", f"spark.driver.memory={DRIVER_MIB}m",
        "--conf", f"spark.buffer.pageSize={PAGE_SIZE}",
        "--conf", f"spark.sql.shuffle.partitions={SHUFFLE_PARTITIONS}",
        "--conf", f"spark.executor.extraJavaOptions={GC_LOG}",
        "--conf", f"spark.tscm.output={results}/events",
        "--conf", f"spark.pyspark.python={PYTHON}",
        "--conf", f"spark.pyspark.driver.python={PYTHON}", *fraction,
        f"jobs/{job.script}", *job.args, "--input", DATA, "--files", str(p.files),
    ])
    fetch = "; ".join(
        f'ssh {h} "tar czf - -C {chameleon.SPARK_HOME}/work $app" > {results}/work-{h}.tgz '
        "2>/dev/null || true" for h in hosts)
    return "\n".join([
        "set -uo pipefail",
        f"rm -rf {results} && mkdir -p {results}/events && cd ~/tscm",
        f"{submit} > {results}/driver.log 2>&1; rc=$?",
        f'app=$(basename "$(ls {results}/events/*.jsonl 2>/dev/null | head -1)" .jsonl)',
        f'if [ -n "$app" ]; then {fetch}; fi',
        "exit $rc",
    ])


def worker_memory_mib(planned: list[Planned], generous: int) -> int:
    largest = max(p.M_e_mib or generous for p in planned)
    return E * largest + 1024


def ingest(out: Path, p: Planned, machine: Machine, generous: int, skew: dict,
           run_id: str | None = None, file_bytes: float = PART_BYTES):
    events = sorted((out / (run_id or p.run_id) / "events").glob("*.jsonl"))
    if not events:
        return None
    job = JOBS[p.job]
    return store.ingest_listener(store.read_events(events[0]),
                                 config(p, machine, generous, skew, file_bytes),
                                 run_id or p.run_id, job.job_id, job.family)


def working_set(stages: pd.DataFrame) -> float:
    """The largest per-task working set over the job's stages.

    peakExecutionMemory counts whole Tungsten pages. The first lease left Spark to size
    them from the pool (64 MiB at 32 GiB executors), so a sort task holding 10 MiB
    reported 66 MiB. With the page size fixed, the page is a real minimum: a sorter
    needs one to run at all, so W is taken as measured.
    """
    return float(stages["W_p95"].max())


def set_memory(p: Planned, out: Path, machine: Machine, generous: int, skew: dict,
               measured: dict) -> None:
    """M_e or f_spark for p's target rho, from the generous run of the same configuration."""
    if p.basis not in measured:
        tables = ingest(out, Planned(p.job, p.fraction, p.m), machine, generous, skew)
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
    share = (p.f_spark or 0.6) * ((p.M_e_mib or generous) - 300) * MiB / C_E
    if share < MIN_TASK_PAGES * PAGE_BYTES:
        raise ValueError(f"pool share per task {share / MiB:.1f} MiB is under "
                         f"{MIN_TASK_PAGES} pages, where sorters fail instead of spilling")


def batch_plan(wave: list[Planned]) -> BatchPlan:
    requests = [RunRequest(p.run_id, JOBS[p.job].job_id, p.m, p.hours_p75, NODE_TYPE,
                           phase=p.phase, evaluation=p.evaluation) for p in wave]
    return BatchPlan(NODE_TYPE, NODES, chameleon.CPU_RATE, pack(requests, NODES))


def run_wave(cluster, wave: list[Planned], out: Path,
             generous: int) -> list[chameleon.RunRecord]:
    plan = batch_plan(wave)
    by_id = {p.run_id: p for p in wave}
    worker_mib = worker_memory_mib(wave, generous)

    def commands(slot, hosts):
        p = by_id[slot.run.run_id]
        setup = chameleon.spark_partition_script(hosts, worker_cores=E * C_E,
                                                 worker_memory_mib=worker_mib)
        return chameleon.RunCommand(submit_command(p, hosts, generous),
                                    f"{REMOTE_RESULTS}/{p.run_id}",
                                    setup=f"bash -c {shlex.quote(setup)}")

    return chameleon.run_batch(plan, cluster, commands, out, timeout_factor=TIMEOUT_FACTOR)


def save(out: Path, planned: list[Planned], records: list, extra: dict) -> None:
    rows = {r.run_id: {**asdict(r), "ok": r.ok} for r in records}
    manifest = {
        **extra,
        "runs": [{**asdict(p), "run_id": p.run_id, "basis": p.basis, "files": p.files,
                  "phase": p.phase, "record": rows.get(p.run_id)} for p in planned],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))


def skew_script(path: str) -> str:
    """Prints the skew feature of each key column, from one part."""
    code = ("import json; from tscm.collect.data_profile import profile_parquet as p; "
            f"print(json.dumps({{k: p({path!r}, key=k, sample_rate=1.0)['skew'] "
            "for k in ('key', 'zkey')}))")
    return f"cd ~/tscm && .venv/bin/python -c {shlex.quote(code)}"


def run(args, plan=waves, name: str = "tscm-memregime", results: Path = RESULTS,
        hours: float = LEASE_HOURS, gate=None) -> None:
    """Lease, prepare, run ``plan()``'s waves in order, release.

    ``gate(out, wave_records)``, if given, runs after each wave and returns a reason to
    stop the remaining waves, or None to go on.
    """
    started = time.time()
    cluster = chameleon.provision(
        name, NODE_TYPE, NODES, hours, key_name=args.key_name,
        key_file=str(Path(args.key_file).expanduser()), floating_ip=args.floating_ip,
        rate=chameleon.CPU_RATE)
    out = results / cluster.lease_id
    out.mkdir(parents=True, exist_ok=True)
    print(f"lease {cluster.lease_id}: hosts {cluster.hosts}", flush=True)
    planned: list[Planned] = []
    records: list[chameleon.RunRecord] = []
    extra = {"lease_id": cluster.lease_id, "node_type": NODE_TYPE, "hosts": cluster.hosts,
             "e": E, "c_e": C_E, "total_files": TOTAL_FILES, "part_bytes": PART_BYTES,
             "row_group_rows": ROW_GROUP_ROWS, "page_size": PAGE_SIZE,
             "shuffle_partitions": SHUFFLE_PARTITIONS, "skipped": []}
    try:
        chameleon.prepare_nodes(cluster, ".", gpu=False, spark=True)
        print(f"prepared after {(time.time() - started) / 60:.0f} min", flush=True)
        try:
            calibration = chameleon.calibrate(cluster, "calibration/chi-uc.json")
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
        largest = max(p.files for wave in plan() for p in wave)
        need = largest * PART_BYTES * 1.2
        for result in cluster.run_all("df --output=avail -B1 $HOME | tail -1"):
            if int(result.stdout) < need:
                raise RuntimeError(f"only {int(result.stdout) / GiB:.0f} GiB free, "
                                   f"need {need / GiB:.0f}")
        cluster.run_all(f"cd ~/tscm && .venv/bin/python jobs/points.py {DATA} "
                        f"--files {largest} --rows {PART_ROWS} --features {FEATURES} "
                        f"--row-group-rows {ROW_GROUP_ROWS}")
        skew = extra["skew"] = json.loads(
            cluster.run(cluster.head, skew_script(f"{DATA}/part-00000.parquet")).stdout)
        # Spark splits input by bytes on disk, so s and the task-count rule need the file size.
        extra["file_bytes"] = int(
            cluster.run(cluster.head, f"stat -c %s {DATA}/part-00000.parquet").stdout)
        print(f"data ready after {(time.time() - started) / 60:.0f} min; skew {skew}",
              flush=True)
        measured: dict = {}
        for number, wave in enumerate(plan(), 1):
            for p in [p for p in wave if p.rho is not None]:
                try:
                    set_memory(p, out, machine, generous, skew, measured)
                except (RuntimeError, ValueError, KeyError) as error:
                    print(f"skipping {p.run_id}: {error}", flush=True)
                    extra["skipped"].append({"run_id": p.run_id, "reason": str(error)})
                    wave.remove(p)
            planned += wave
            save(out, planned, records, extra)
            done = run_wave(cluster, wave, out, generous)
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
        print(f"released after {(time.time() - started) / 60:.0f} min, {su:.2f} SU; "
              f"results in {out}", flush=True)


# Analysis.


def _log_counts(path: Path) -> dict:
    text = path.read_text(errors="replace") if path.exists() else ""
    iterations = re.search(r"iterations=(\d+)", text)
    return {
        "oom": text.count("OutOfMemoryError"),
        "executor_lost": text.count("ExecutorLostFailure"),
        "iterations": int(iterations.group(1)) if iterations else None,
    }


def _task_events(run_dir: Path) -> list[dict]:
    paths = sorted((run_dir / "events").glob("*.jsonl"))
    return [e for e in store.read_events(paths[0]) if e["event"] == "task"] if paths else []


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
                   "dataset", "M_e_mib", "f_spark", "W", "C", "clamped")
# The first lease's manifest predates these fields.
_FIRST_LEASE = {"shrink": EXECUTOR, "dataset": "rg256", "f_spark": None, "heap_mib": None,
                "evaluation": False}


def planned_from(entry: dict) -> Planned:
    return Planned(**{k: entry.get(k, _FIRST_LEASE.get(k)) for k in _PLANNED_FIELDS})


def summarize(out: Path) -> pd.DataFrame:
    manifest = json.loads((out / "manifest.json").read_text())
    machine = Machine(manifest["node_type"], 0, 0.0, 0.0, 0.0)
    generous = manifest.get("generous_mib", GENEROUS_MIB)
    skew = manifest.get("skew", {})
    part_bytes = manifest.get("part_bytes", PART_BYTES)
    rows = []
    for entry in manifest["runs"]:
        p, run_id = planned_from(entry), entry["run_id"]
        fields = {k: getattr(p, k) for k in _PLANNED_FIELDS}
        record = entry.get("record") or {}
        row = {"run_id": run_id, **fields, "phase": p.phase, "ok": record.get("ok"),
               "note": record.get("note", ""), **_log_counts(out / run_id / "driver.log")}
        tables = (ingest(out, p, machine, generous, skew, run_id, part_bytes)
                  if record else None)
        if tables is not None:
            runs, stages, tasks = tables
            events = _task_events(out / run_id)
            live = live_heap_mib(out / run_id)
            row.update(
                T=float(runs["T"].iloc[0]),
                spill_disk=float(stages["S"].sum()),
                spill_memory=float(stages["S_memory"].sum()),
                spilled_stages=int((stages["S"] > 0).sum()),
                gc=float(tasks["gc_time"].sum() / max(tasks["duration"].sum(), 1e-9)),
                input_bytes=p.files * part_bytes,
                executors=len({e["executor_id"] for e in events}),
                failed_tasks=sum(not e.get("successful", True) for e in events),
                live_heap_max_mib=max(live) if live else np.nan,
                gc_pauses=len(live),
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
        frame["rho_achieved"] = (C_E * frame["W"] + frame["C"]) / U_e
    return frame


def analyze(args) -> None:
    frame = summarize(Path(args.out))
    columns = [c for c in ("run_id", "ok", "evaluation", "M_e_mib", "f_spark", "rho",
                           "rho_achieved", "clamped", "T", "slowdown", "spill_per_byte",
                           "spilled_stages", "gc", "live_heap_max_mib", "executors",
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
                        manifest.get("skew", {}), entry["run_id"])
        if tables is not None and p.files:
            sizes.append(float(tables[1]["V_read"].max()) / p.files)
    if not sizes:
        raise SystemExit(f"{out} has no file size and no Sort run to infer it from")
    return min(sizes)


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
    file_bytes = manifest.get("file_bytes") or file_bytes_from_reads(out, manifest, machine)
    print(f"input files of {file_bytes / MiB:.2f} MiB on disk")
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
        cfg = config(p, machine, generous, skew, file_bytes)
        used = len(task_hosts(out / entry["run_id"]))
        if 0 < used != p.m:
            print(f"  {entry['run_id']}: planned on {p.m} machines, ran on {used}")
            cfg = cfg.with_(m=used)
        sources[entry["run_id"]] = chameleon.RunSource(
            cfg, job.job_id, job.family,
            events[0] if events else out / entry["run_id"] / "events" / "missing.jsonl",
            {"source": store.EVALUATION if p.evaluation else store.PROFILING,
             "phase": store_phase(p)})
    ingested, skipped = chameleon.ingest_batch(
        records, sources, store.Store(Path(args.store)), id_prefix=manifest["lease_id"][:8] + "-")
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
    args = parser.parse_args()
    {"run": run, "analyze": analyze, "ingest": ingest_store}[args.command](args)


if __name__ == "__main__":
    main()
