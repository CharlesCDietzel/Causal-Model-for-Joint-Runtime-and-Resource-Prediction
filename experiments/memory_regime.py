"""Does shrinking memory reproduce the memory regime? Phase A step 2 on a cluster.

Profiling (ARCHITECTURE.md) rests on memory pressure being a ratio: shrinking executor
memory at a small input should reach the spill, GC and recompute behavior a larger run
shows at the same rho = (c_e W + C) / U_e. Local-mode runs died of OutOfMemoryError
instead (README, Status). This runs two jobs on a two-node Chameleon lease:

- K-Means caches its input (storage memory, recompute when evicted); Sort spills its
  shuffle (execution memory).
- Generous memory at input fractions 0.5, 1, 2 and 8% on one machine (Phase A step 1,
  plus a larger scale), then 4 and 16% on two machines.
- The 2%, 8% and 16% configurations again at rho = 1.5 and 3 (and 6 for K-Means at 2%),
  reached two ways: shrinking executor memory M_e, as ARCHITECTURE.md designs it, or
  shrinking spark.memory.fraction f_spark at generous M_e. W and C come from the generous
  run of the same configuration.
- Two datasets: Parquet row groups of 8 MiB, and of 256 MiB (one per part). The first
  lease used only the second, and every M_e-shrunk run but one died of OutOfMemoryError
  in Spark's Parquet reader: it holds each task's row group in user memory, outside the
  unified pool that rho measures, and shrinking M_e shrinks user memory with it.

If the ratio holds, every shrunk run completes, and slowdown, spill per input byte and
GC fraction at a given rho agree across the three scales: 2% on one machine is Phase A
step 2 as designed; 8% has 4 times the data per executor, and 16% on two machines adds
the network.

    source <openrc> && uv run python experiments/memory_regime.py run \\
        --key-name NAME --key-file PATH [--floating-ip IP]
    uv run python experiments/memory_regime.py analyze results/memory-regime/<lease id>
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import time
from dataclasses import asdict, dataclass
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
TOTAL_FILES = 400  # s_target: 400 parts of 256 MiB, 100 GiB
PART_ROWS, FEATURES = 2**20, 32
PART_BYTES = PART_ROWS * FEATURES * 8
DATA = "/home/cc/tscm-data"
DATASETS = {"rg8": 2**15, "rg256": 2**20}  # rows per Parquet row group: 8 MiB and 256 MiB
EXECUTOR, FRACTION = "executor", "fraction"  # what Phase A step 2 shrinks
REMOTE_RESULTS = "/home/cc/tscm-results"
PYTHON = "/home/cc/tscm/.venv/bin/python"
E, C_E = 4, 8  # executors per machine and cores per executor: 32 of the node's cores
GENEROUS_MIB = 32 * 1024  # at most; less if 4 executors, the driver and the OS would not fit
DRIVER_MIB = 8 * 1024
MIN_EXECUTOR_MIB = 450  # Spark refuses executors below 1.5 x its 300 MiB reserve
TIMEOUT_FACTOR = 3.0
JOBS = ("kmeans", "sort")
FAMILIES = {"kmeans": "iterative_ml", "sort": "simple"}
RESULTS = Path("results/memory-regime")


@dataclass
class Planned:
    job: str
    fraction: float
    m: int
    rho: float | None = None  # None: generous memory
    shrink: str = EXECUTOR
    dataset: str = "rg8"
    M_e_mib: int | None = None
    f_spark: float | None = None
    W: float | None = None
    C: float | None = None
    clamped: bool = False

    @property
    def files(self) -> int:
        return round(self.fraction * TOTAL_FILES)

    @property
    def run_id(self) -> str:
        memory = "gen" if self.rho is None else f"rho{self.rho:g}"
        how = "-frac" if self.rho is not None and self.shrink == FRACTION else ""
        return f"{self.job}-{self.dataset}-{self.fraction * 100:g}pct-m{self.m}-{memory}{how}"

    @property
    def basis(self) -> str:
        """The generous run of the same configuration, which measures W and C."""
        return Planned(self.job, self.fraction, self.m, dataset=self.dataset).run_id

    @property
    def hours_p75(self) -> float:
        # From the first lease: generous runs took 25 s plus about 12 min per input
        # fraction per machine (kmeans 8% on one machine: 2 min). Shrunk runs may
        # recompute or spill, so allow three times as long.
        hours = 0.02 + 0.3 * self.fraction / self.m
        return hours * (3.0 if self.rho else 1.0)


def waves() -> list[list[Planned]]:
    shrinks = (EXECUTOR, FRACTION)
    return [
        [Planned(j, f, 1) for j in JOBS for f in (0.005, 0.01, 0.02, 0.08)]
        + [Planned(j, 0.08, 1, dataset="rg256") for j in JOBS],
        [Planned(j, f, 1, rho, how) for j in JOBS for f in (0.02, 0.08) for rho in (1.5, 3.0)
         for how in shrinks]
        + [Planned("kmeans", 0.02, 1, 6.0)]
        + [Planned(j, 0.08, 1, 3.0, FRACTION, "rg256") for j in JOBS],
        [Planned(j, f, 2) for j in JOBS for f in (0.04, 0.16)],
        [Planned(j, 0.16, 2, rho, how) for j in JOBS for rho in (1.5, 3.0) for how in shrinks],
    ]


def generous_mib(machine: Machine) -> int:
    """Executor memory with room to spare: 4 executors, the driver and 16 GiB for the OS."""
    spare = machine.memory / MiB - DRIVER_MIB - 16 * 1024
    return int(min(GENEROUS_MIB, spare / E))


def config(p: Planned, machine: Machine, generous: int) -> Config:
    extra = {"f_spark": p.f_spark} if p.f_spark else {}
    return Config(s=p.files * PART_BYTES, m=p.m, machine=machine,
                  M_e=(p.M_e_mib or generous) * MiB, e=E, c_e=C_E, **extra)


def submit_command(p: Planned, hosts: list[str], generous: int) -> str:
    """The run, on the partition's first host; executor logs are fetched afterwards."""
    results = f"{REMOTE_RESULTS}/{p.run_id}"
    limit = int(max(p.hours_p75 * 3600.0 * TIMEOUT_FACTOR, 60.0)) - 30
    fraction = ["--conf", f"spark.memory.fraction={p.f_spark:.4f}"] if p.f_spark else []
    submit = shlex.join([
        "timeout", str(limit), f"{chameleon.SPARK_HOME}/bin/spark-submit",
        "--conf", f"spark.executor.memory={p.M_e_mib or generous}m",
        "--conf", f"spark.executor.cores={C_E}",
        "--conf", f"spark.cores.max={p.m * E * C_E}",
        "--conf", f"spark.driver.memory={DRIVER_MIB}m",
        "--conf", f"spark.tscm.output={results}/events",
        "--conf", f"spark.pyspark.python={PYTHON}",
        "--conf", f"spark.pyspark.driver.python={PYTHON}", *fraction,
        f"jobs/{p.job}.py", "--input", f"{DATA}/{p.dataset}", "--files", str(p.files),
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


def ingest(out: Path, p: Planned, machine: Machine, generous: int, run_id: str | None = None):
    events = sorted((out / (run_id or p.run_id) / "events").glob("*.jsonl"))
    if not events:
        return None
    return store.ingest_listener(store.read_events(events[0]), config(p, machine, generous),
                                 p.run_id, p.job, FAMILIES[p.job])


def working_set(stages: pd.DataFrame, tasks: pd.DataFrame) -> float:
    """The largest per-task working set, each stage's capped at twice its task input.

    peakExecutionMemory counts whole Tungsten pages, and Spark sizes pages from the memory
    available: with 32 GiB executors a page is 64 MiB, so a sort task holding 10 MiB
    reports 64 MiB. Memory set from that never makes small tasks spill.
    """
    keys = ["stage_signature", "iteration"]
    task_input = tasks.groupby(keys)["v_in"].quantile(0.95).rename("v_in_p95")
    joined = stages.join(task_input, on=keys)
    capped = np.minimum(joined["W_p95"], 2.0 * joined["v_in_p95"].fillna(np.inf))
    return float(capped.max())


def set_memory(p: Planned, out: Path, machine: Machine, generous: int,
               measured: dict) -> None:
    """M_e or f_spark for p's target rho, from the generous run of the same configuration."""
    if p.basis not in measured:
        tables = ingest(out, Planned(p.job, p.fraction, p.m, dataset=p.dataset), machine,
                        generous)
        if tables is None:
            raise RuntimeError(f"no events from {p.basis}, so no W and C for {p.run_id}")
        measured[p.basis] = working_set(tables[1], tables[2]), float(tables[1]["C"].max())
    p.W, p.C = measured[p.basis]
    if p.shrink == FRACTION:
        p.f_spark = profiling.fraction_for_pressure(p.rho, p.W, p.C, C_E, generous * MiB)
        return
    wanted = profiling.memory_for_pressure(p.rho, p.W, p.C, C_E) / MiB
    p.M_e_mib = max(math.ceil(wanted), MIN_EXECUTOR_MIB)
    p.clamped = wanted < MIN_EXECUTOR_MIB


def run_wave(cluster, wave: list[Planned], out: Path,
             generous: int) -> list[chameleon.RunRecord]:
    requests = [RunRequest(p.run_id, p.job, p.m, p.hours_p75, NODE_TYPE,
                           phase="A" if p.m == 1 else "B") for p in wave]
    plan = BatchPlan(NODE_TYPE, NODES, chameleon.CPU_RATE, pack(requests, NODES))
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
                  "record": rows.get(p.run_id)} for p in planned],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))


def run(args) -> None:
    started = time.time()
    cluster = chameleon.provision(
        "tscm-memregime", NODE_TYPE, NODES, LEASE_HOURS, key_name=args.key_name,
        key_file=str(Path(args.key_file).expanduser()), floating_ip=args.floating_ip,
        rate=chameleon.CPU_RATE)
    out = RESULTS / cluster.lease_id
    out.mkdir(parents=True, exist_ok=True)
    print(f"lease {cluster.lease_id}: hosts {cluster.hosts}", flush=True)
    planned: list[Planned] = []
    records: list[chameleon.RunRecord] = []
    extra = {"lease_id": cluster.lease_id, "node_type": NODE_TYPE, "hosts": cluster.hosts,
             "e": E, "c_e": C_E, "total_files": TOTAL_FILES,
             "part_bytes": PART_BYTES}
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
        largest = {name: max(p.files for wave in waves() for p in wave if p.dataset == name)
                   for name in DATASETS}
        need = sum(largest.values()) * PART_BYTES * 1.2
        for result in cluster.run_all("df --output=avail -B1 $HOME | tail -1"):
            if int(result.stdout) < need:
                raise RuntimeError(f"only {int(result.stdout) / GiB:.0f} GiB free, "
                                   f"need {need / GiB:.0f}")
        cluster.run_all(" && ".join(
            f"cd ~/tscm && .venv/bin/python jobs/points.py {DATA}/{name} --files {files} "
            f"--rows {PART_ROWS} --features {FEATURES} --row-group-rows {DATASETS[name]}"
            for name, files in largest.items()))
        print(f"data ready after {(time.time() - started) / 60:.0f} min", flush=True)
        measured: dict = {}
        for number, wave in enumerate(waves(), 1):
            for p in [p for p in wave if p.rho is not None]:
                try:
                    set_memory(p, out, machine, generous, measured)
                except (RuntimeError, ValueError, KeyError) as error:
                    print(f"skipping {p.run_id}: {error}", flush=True)
                    wave.remove(p)
            planned += wave
            save(out, planned, records, extra)
            done = run_wave(cluster, wave, out, generous)
            records += done
            save(out, planned, records, extra)
            for record in done:
                print(f"wave {number} {record.run_id}: rc={record.returncode} "
                      f"{record.end_time - record.start_time:.0f}s {record.note}", flush=True)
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


def _executors(run_dir: Path) -> int:
    """Executors that ran tasks: m x E unless one was lost and replaced."""
    return len({e["executor_id"] for e in _task_events(run_dir)})


def _failed_tasks(run_dir: Path) -> int:
    return sum(not e.get("successful", True) for e in _task_events(run_dir))


def summarize(out: Path) -> pd.DataFrame:
    manifest = json.loads((out / "manifest.json").read_text())
    machine = Machine(manifest["node_type"], 0, 0.0, 0.0, 0.0)
    generous = manifest.get("generous_mib", GENEROUS_MIB)
    rows = []
    for entry in manifest["runs"]:
        # The first lease's manifest predates the shrink and dataset fields.
        defaults = {"shrink": EXECUTOR, "dataset": "rg256", "f_spark": None}
        fields = {k: entry.get(k, defaults.get(k)) for k in (
            "job", "fraction", "m", "rho", "shrink", "dataset", "M_e_mib", "f_spark", "W", "C",
            "clamped")}
        p, run_id = Planned(**fields), entry["run_id"]
        record = entry.get("record") or {}
        row = {"run_id": run_id, **fields, "ok": record.get("ok"),
               "note": record.get("note", ""), **_log_counts(out / run_id / "driver.log")}
        tables = ingest(out, p, machine, generous, run_id) if record else None
        if tables is not None:
            runs, stages, tasks = tables
            row.update(
                T=float(runs["T"].iloc[0]),
                spill_disk=float(stages["S"].sum()),
                spill_memory=float(stages["S_memory"].sum()),
                gc=float(tasks["gc_time"].sum() / max(tasks["duration"].sum(), 1e-9)),
                input_bytes=p.files * PART_BYTES,
                executors=_executors(out / run_id),
                failed_tasks=_failed_tasks(out / run_id),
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
    columns = [c for c in ("run_id", "ok", "M_e_mib", "f_spark", "rho", "rho_achieved",
                           "clamped", "T",
                           "slowdown", "spill_per_byte", "gc", "executors", "failed_tasks",
                           "oom", "executor_lost", "iterations", "note") if c in frame]
    with pd.option_context("display.width", 200, "display.max_columns", None,
                           "display.float_format", "{:.3g}".format):
        print(frame[columns].to_string(index=False))
    frame.to_csv(Path(args.out) / "summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    go = sub.add_parser("run")
    go.add_argument("--key-name", required=True)
    go.add_argument("--key-file", required=True)
    go.add_argument("--floating-ip")
    look = sub.add_parser("analyze")
    look.add_argument("out")
    args = parser.parse_args()
    {"run": run, "analyze": analyze}[args.command](args)


if __name__ == "__main__":
    main()
