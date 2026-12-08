"""The profiling lease: Phase A for the three new v1 jobs, GC heap levels, and Phase B.

Milestone 1 needs every v1 job profiled as ARCHITECTURE.md's Profiling section describes.
K-Means and Sort have Phase A from leases 2 and 3; logistic regression, PageRank and
TPC-DS query 25 have one run each at most. One 8-node lease, two waves:

1. Generous runs, which need nothing measured first:
   - Phase A step 1 for the new jobs: 0.5, 1 and 2% of s_target on one machine (query
     25 at scale factors 1 and 2: dsdgen writes whole scale factors of S = 100).
   - K-Means and Sort at 2% on one machine, the basis of their step 2 runs below.
   - Phase B for all five jobs: a cost-weighted D-optimal design over {1, 2, 4, 8}% x
     {2, 4, 8} machines (`profiling.phase_b`), starting from the configurations the
     store already has, each configuration run twice. Machine counts 2, 4 and 8 let the
     coordination forms be selected, and test the concurrency rule at 4 tasks per
     executor (64 shuffle partitions over 16 executors).
   - The probe check: K-Means and Sort at 4% on two machines without the idle full-GC
     probes, beside the same runs with them, to tell whether the probes (with the heap
     kept from shrinking) or the machine count lowered the smoke lease's peaks.
2. Phase A step 2 at 2% on one machine, at rho in {0.8, 1.25, 2, 4}, reached by shrinking
   spark.memory.fraction, with W and C from wave 1's generous run of the same job:
   - the new jobs at executor memories of 32 (generous), 8, 4 and 2 GiB, less the levels
     their user-memory floor rules out (2 GiB, at the default floor of 256 MiB per task);
   - K-Means and Sort at 8 and 4 GiB, besides lease 2's 32 and 2 GiB.
   Four heap levels let GC's rho and heap terms separate: with two, the selected GC form
   kept only the heap term. A run below the page floor or its job's user-memory floor
   (`profiling.user_memory_floor`) is skipped, not run.

Run times are planned from the smoke lease (7f97c133): T = a + b f 8/m minutes, with each
job's a and b fitted on 8 machines, plus a minute of start-up and log fetching, and 1.75
times that for runs past rho = 1 (the Budget plan's costing). One-machine runs took about
half of that rule's time there, so the estimate is an upper bound.

    uv run python experiments/profiling_lease.py plan
    source <openrc> && uv run python experiments/profiling_lease.py run \\
        --key-name NAME --key-file PATH [--floating-ip IP]
    uv run python experiments/profiling_lease.py ingest results/profiling/<lease id> \\
        [--store results/store]
"""

from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path

import memory_regime as mr

from tcpp.collect import store
from tcpp.design import chameleon, profiling
from tcpp.model import GiB, MiB

RESULTS = Path("results/profiling")
NODES = 8
NEW_JOBS = ("logreg", "pagerank", "tpcds_q25")
HEAP_JOBS = ("kmeans", "sort")  # step 2 at 32 and 2 GiB in lease de0a4ca6
STEP1_FRACTIONS = {"tpcds_q25": (0.01, 0.02)}  # else profiling.DEFAULT_FRACTIONS
STEP2_FRACTION = 0.02
NEW_JOB_HEAPS_MIB = (None, 8 * 1024, 4 * 1024, 2 * 1024)  # None: generous
HEAP_JOB_HEAPS_MIB = (8 * 1024, 4 * 1024)
PHASE_B_FRACTIONS = (0.01, 0.02, 0.04, 0.08)
PHASE_B_MACHINES = (2, 4, 8)
REPLICATES = 2
PROBE_CHECK = (("kmeans", 0.04, 2), ("sort", 0.04, 2))
# Minutes on 8 machines, T = a + b f, from the smoke lease's sizing (results/smoke/
# 7f97c133.../sizing.csv).
SIZING = {
    "kmeans": (0.370, 1.141),
    "logreg": (0.342, 1.204),
    "pagerank": (0.552, 13.647),
    "sort": (0.185, 1.153),
    "tpcds_q25": (0.291, 0.071),
}
START_MINUTES = 1.0  # cluster start-up and log fetching per run (measured median 0.7)
SPILL_FACTOR = 1.75
LEASE_HOURS = 3.0  # a cap: the lease is released as soon as the runs finish
# Provisioning, setup and calibration. The smoke lease took 70 minutes: about 30 to
# provision 8 nodes and 40 to download Spark, which is now uploaded instead.
SETUP_HOURS = 0.6
DATA_BYTES_PER_HOUR = 0.5 * 378e6 * 3600  # as in experiments/smoke.py
KIT_HOURS = 0.05  # building the TPC-DS kit on each node; the smoke lease's wave 2 took 3.6 min
_RUN_ID = re.compile(r"-(?P<pct>[\d.]+)pct-m(?P<m>\d+)-gen(-r\d+)?$")


def minutes(job: str, fraction: float, m: int, rho: float | None = None) -> float:
    """Planned wall-clock minutes of one run (see the module docstring)."""
    a, b = SIZING[job]
    planned = START_MINUTES + a + b * fraction * 8 / m
    return planned * (SPILL_FACTOR if rho is not None and rho >= 1 else 1.0)


def planned(job: str, fraction: float, m: int, rho: float | None = None,
            heap_mib: int | None = None, **fields) -> mr.Planned:
    return mr.Planned(job, fraction, m, rho, mr.FRACTION, heap_mib,
                      hours=minutes(job, fraction, m, rho) / 60, **fields)


def step1() -> list[mr.Planned]:
    runs = [planned(job, f, 1) for job in NEW_JOBS
            for f in STEP1_FRACTIONS.get(job, profiling.DEFAULT_FRACTIONS)]
    return runs + [planned(job, STEP2_FRACTION, 1) for job in HEAP_JOBS]


def heap_allowed(job: str, heap_mib: int | None) -> bool:
    """Whether any f_spark leaves the job its user memory per task at this heap.

    At f_spark -> 0 every byte past Spark's reserve is user memory, so a heap whose
    (M_e - 300 MB) / c_e is under the job's floor can never run step 2.
    """
    return heap_mib is None or (heap_mib - 300) * MiB / mr.C_E >= profiling.user_memory_floor(job)


def step2() -> list[mr.Planned]:
    """Step 2 runs; their f_spark is set on the lease from wave 1 (`mr.set_memory`)."""
    heaps = {**{job: NEW_JOB_HEAPS_MIB for job in NEW_JOBS},
             **{job: HEAP_JOB_HEAPS_MIB for job in HEAP_JOBS}}
    return [planned(job, STEP2_FRACTION, 1, rho, heap)
            for job, levels in heaps.items() for heap in levels if heap_allowed(job, heap)
            for rho in profiling.PRESSURE_TARGETS]


def prior_configurations(runs, job: str) -> list[tuple[float, int]]:
    """(fraction, m) of the job's generous multi-machine runs in the store, up to 8%.

    Larger runs are outside the size split's training range, so the design ignores them.
    """
    found = []
    for run_id in runs.loc[runs["job_id"] == job, "run_id"]:
        match = _RUN_ID.search(run_id)
        if match and int(match["m"]) > 1 and float(match["pct"]) <= 100 * max(PHASE_B_FRACTIONS):
            found.append((float(match["pct"]) / 100, int(match["m"])))
    return found


def phase_b(runs=None) -> list[mr.Planned]:
    """Each job's D-optimal Phase B configurations, each REPLICATES times, and the probe check."""
    chosen = []
    for job in mr.V1_JOBS:
        prior = prior_configurations(runs, job) if runs is not None else []
        design = profiling.phase_b(
            PHASE_B_FRACTIONS, PHASE_B_MACHINES, prior=prior,
            cost=lambda f, m, job=job: minutes(job, f, m) * m / 60)
        chosen += [planned(job, r.input_fraction, r.machines, replicate=k)
                   for r in design for k in range(REPLICATES)]
    have = {p.run_id for p in chosen}
    for job, f, m in PROBE_CHECK:
        chosen += [p for k in range(REPLICATES)
                   if (p := planned(job, f, m, replicate=k)).run_id not in have]
        chosen += [planned(job, f, m, replicate=k, probe="start") for k in range(REPLICATES)]
    return chosen


def store_runs(path: Path = mr.STORE):
    try:
        return store.Store(path).load("runs")
    except (FileNotFoundError, ValueError):
        return None


def waves() -> list[list[mr.Planned]]:
    return [step1() + phase_b(store_runs()), step2()]


def basis_measurements(path: Path = mr.STORE) -> dict[str, tuple[float, float]]:
    """Job -> (W, C) from its latest generous 2% one-machine run in the store, if any.

    For the plan only: the lease measures W and C again in wave 1.
    """
    try:
        runs, stages = store.Store(path).load("runs"), store.Store(path).load("stages")
    except (FileNotFoundError, ValueError):
        return {}
    found = {}
    for run_id in sorted(runs["run_id"]):
        for job in (*NEW_JOBS, *HEAP_JOBS):
            if run_id.endswith(f"-{job}-{STEP2_FRACTION * 100:g}pct-m1-gen"):
                rows = stages[stages["run_id"] == run_id]
                found[job] = mr.working_set(rows), float(rows["C"].max())
    return found


def preview_step2(generous_mib: int = mr.GENEROUS_MIB) -> tuple[list, list]:
    """Step 2 runs as the store's W and C predict them: (kept, skipped with reasons)."""
    measured, kept, skipped = basis_measurements(), [], []
    for p in step2():
        if p.job not in measured:
            kept.append(p)
            continue
        M_e = (p.heap_mib or generous_mib) * MiB
        W, C = measured[p.job]
        try:
            f_spark = profiling.fraction_for_pressure(p.rho, W, C, mr.C_E, M_e)
        except ValueError as error:
            skipped.append((p, str(error)))
            continue
        reason = profiling.step2_floor(f_spark, M_e, mr.C_E, mr.PAGE_BYTES, mr.MIN_TASK_PAGES,
                                       profiling.user_memory_floor(p.job))
        if reason:
            skipped.append((p, reason))
        else:
            p.f_spark = f_spark
            kept.append(p)
    return kept, skipped


def estimate(plan: list[list[mr.Planned]]) -> dict:
    """Lease hours and SU: setup, data at the disk's rate, and each wave packed."""
    everything = [p for wave in plan for p in wave]
    data = mr.disk_needed(mr.data_needs(everything)) / 1.2
    runs = sum(mr.batch_plan(wave, NODES).makespan for wave in plan)
    node_hours = sum(p.hours_p75 * p.m for p in everything)
    writing = KIT_HOURS + data / DATA_BYTES_PER_HOUR
    hours = SETUP_HOURS + writing + runs
    return {"setup": SETUP_HOURS, "data": writing, "runs": runs,
            "hours": hours, "su": hours * NODES * chameleon.CPU_RATE, "data_bytes": data,
            "node_hours": node_hours}


def show(args) -> None:
    first = waves()[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        second, skipped = preview_step2()
    for number, wave in enumerate([first, second], 1):
        print(f"wave {number}: {len(wave)} runs, "
              f"{sum(p.hours_p75 * p.m for p in wave):.2f} node-hours")
        for p in wave:
            memory = f"f_spark {p.f_spark:.3f}" if p.f_spark else ""
            print(f"  {p.run_id:38s} m={p.m}  {p.hours_p75 * 60:5.1f} min  {memory}")
    print(f"step 2 runs the store's W and C predict will be skipped: {len(skipped)}")
    for p, reason in skipped:
        print(f"  {p.run_id:38s} {reason}")
    cost = estimate([first, second])
    print(f"data on each node: {cost['data_bytes'] / GiB:.0f} GiB, about "
          f"{cost['data'] * 60:.0f} min to write")
    print(f"runs: {cost['node_hours']:.1f} node-hours of work, packed into "
          f"{cost['runs']:.2f} h on {NODES} nodes")
    print(f"lease: {cost['setup']:.2f} h setup + {cost['data']:.2f} h data + "
          f"{cost['runs']:.2f} h runs = {cost['hours']:.2f} h, {cost['su']:.1f} SU "
          f"(cap {LEASE_HOURS:.1f} h, {LEASE_HOURS * NODES * chameleon.CPU_RATE:.0f} SU)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    go = sub.add_parser("run")
    go.add_argument("--key-name", required=True)
    go.add_argument("--key-file", required=True)
    go.add_argument("--floating-ip")
    load = sub.add_parser("ingest")
    load.add_argument("out")
    load.add_argument("--store", default=str(mr.STORE))
    args = parser.parse_args()
    if args.command == "plan":
        show(args)
    elif args.command == "run":
        mr.run(args, plan=waves, name="tcpp-profiling", results=RESULTS, hours=LEASE_HOURS,
               nodes=NODES)
    else:
        mr.ingest_store(args)


if __name__ == "__main__":
    main()
