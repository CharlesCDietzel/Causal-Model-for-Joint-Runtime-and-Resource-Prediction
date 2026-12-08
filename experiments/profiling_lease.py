"""The profiling lease: Phase A and B for every v1 job on the target, compute_zen5_grado.

On 2026-12-07 the target machine type moved from compute_cascadelake_r at CHI@UC, which
rarely had 8 nodes free, to compute_zen5_grado at CHI@NCAR (AMD EPYC 4545P, 16 cores and
32 threads, 64 GiB, 960 GB NVMe). Profiling must run on the target type, so every v1 job
is profiled again here, and the UC runs become another machine type's history. The
executor layout stays 4 executors of 8 cores (32 task slots, one per hardware thread);
generous executor memory falls from 32 GiB to about 10 GiB (`mr.generous_mib`). One
8-node lease, three waves:

1. Generous runs, which need nothing measured first:
   - Phase A step 1 for the five jobs: 0.5, 1 and 2% of s_target on one machine (query
     25 at scale factors 1 and 2: dsdgen writes whole scale factors of S = 100).
   - Phase B: a cost-weighted D-optimal design over {1, 2, 4, 8}% x {2, 4, 8} machines
     (`profiling.phase_b`), each configuration run twice. Machine counts 2, 4 and 8 let
     the coordination forms be selected, and test the concurrency rule at 4 tasks per
     executor (64 shuffle partitions over 16 executors).
   - Sizing, as the smoke lease did on UC: each job at 8% and 25% on 8 machines, which
     time this machine type and plan wave 3.
   - The probe check: K-Means and Sort at 4% on two machines without the idle full-GC
     probes, beside the same runs with them, to tell whether the probes (with the heap
     kept from shrinking) lower peak memory.
2. Phase A step 2 at 2% on one machine, at rho in {0.8, 1.25, 2, 4}, reached by shrinking
   spark.memory.fraction, with W and C from wave 1's generous run of the same job, at
   executor memories of about 10 (generous), 6, 4 and 2 GiB, less the levels the job's
   user-memory floor rules out (`profiling.user_memory_floor`). Four heap levels let
   GC's rho and heap terms separate. A run below the page or user-memory floor is
   skipped, not run.
3. Full size (`smoke.full_size`): each job at 100% on 8 machines if the line through its
   8% and 25% times predicts at most 40 minutes and its data fits. None of waves 1-3 is
   an evaluation run; the size split trains on inputs up to 8% and leaves out the rest.

Run times are planned from the UC smoke lease (T = a + b f 8/m minutes per job, plus a
minute of start-up, 1.75 times past rho = 1), times ZEN5_SLOWDOWN for half the physical
cores. They set the time limits (3 times the plan, at least 5 minutes) and the packing.

The lease may be made beforehand and given with --lease-id: the script then reuses its
servers if they are up, and leaves the lease and its servers running at the end.

    uv run python experiments/profiling_lease.py plan
    source <ncar openrc> && uv run python experiments/profiling_lease.py run \\
        --key-name NAME --key-file PATH [--floating-ip IP] [--lease-id ID]
    uv run python experiments/profiling_lease.py ingest results/profiling/<lease id> \\
        [--store results/store]
"""

from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path

import memory_regime as mr
import smoke

from tcpp.collect import store
from tcpp.design import chameleon, profiling
from tcpp.model import GiB, MiB

RESULTS = Path("results/profiling")
NODES = 8
STEP1_FRACTIONS = {"tpcds_q25": (0.01, 0.02)}  # else profiling.DEFAULT_FRACTIONS
STEP2_FRACTION = 0.02
HEAPS_MIB = (None, 6 * 1024, 4 * 1024, 2 * 1024)  # None: generous, about 10 GiB
PHASE_B_FRACTIONS = (0.01, 0.02, 0.04, 0.08)
PHASE_B_MACHINES = (2, 4, 8)
REPLICATES = 2
PROBE_CHECK = (("kmeans", 0.04, 2), ("sort", 0.04, 2))
SIZING_FRACTIONS = smoke.SIZING_FRACTIONS  # 8% and 25% on 8 machines
# Minutes on 8 UC machines, T = a + b f, from the smoke lease's sizing (results/smoke/
# 7f97c133.../sizing.csv).
SIZING = {
    "kmeans": (0.370, 1.141),
    "logreg": (0.342, 1.204),
    "pagerank": (0.552, 13.647),
    "sort": (0.185, 1.153),
    "tpcds_q25": (0.291, 0.071),
}
ZEN5_SLOWDOWN = 2.0  # 16 cores against the UC node's 32 in use, until this lease times it
START_MINUTES = 1.0  # cluster start-up and log fetching per run (measured median 0.7)
SPILL_FACTOR = 1.75
LEASE_HOURS = 6.0  # a cap, when the script makes its own lease
# Provisioning, setup and calibration. The smoke lease took 70 minutes: about 30 to
# provision 8 nodes and 40 to download Spark, which is now uploaded instead.
SETUP_HOURS = 0.6
DATA_BYTES_PER_HOUR = 0.5 * 378e6 * 3600  # as in experiments/smoke.py
KIT_HOURS = 0.05  # building the TPC-DS kit on each node; the smoke lease's wave 2 took 3.6 min
_RUN_ID = re.compile(r"-(?P<pct>[\d.]+)pct-m(?P<m>\d+)-gen(-r\d+)?$")


def minutes(job: str, fraction: float, m: int, rho: float | None = None) -> float:
    """Planned wall-clock minutes of one run (see the module docstring)."""
    a, b = SIZING[job]
    planned = START_MINUTES + ZEN5_SLOWDOWN * (a + b * fraction * 8 / m)
    return planned * (SPILL_FACTOR if rho is not None and rho >= 1 else 1.0)


def planned(job: str, fraction: float, m: int, rho: float | None = None,
            heap_mib: int | None = None, **fields) -> mr.Planned:
    return mr.Planned(job, fraction, m, rho, mr.FRACTION, heap_mib,
                      hours=minutes(job, fraction, m, rho) / 60, **fields)


def step1() -> list[mr.Planned]:
    return [planned(job, f, 1) for job in mr.V1_JOBS
            for f in STEP1_FRACTIONS.get(job, profiling.DEFAULT_FRACTIONS)]


def heap_allowed(job: str, heap_mib: int | None) -> bool:
    """Whether any f_spark leaves the job its user memory per task at this heap.

    At f_spark -> 0 every byte past Spark's reserve is user memory, so a heap whose
    (M_e - 300 MB) / c_e is under the job's floor can never run step 2.
    """
    return heap_mib is None or (heap_mib - 300) * MiB / mr.C_E >= profiling.user_memory_floor(job)


def step2() -> list[mr.Planned]:
    """Step 2 runs; their f_spark is set on the lease from wave 1 (`mr.set_memory`)."""
    return [planned(job, STEP2_FRACTION, 1, rho, heap)
            for job in mr.V1_JOBS for heap in HEAPS_MIB if heap_allowed(job, heap)
            for rho in profiling.PRESSURE_TARGETS]


def prior_configurations(runs, job: str) -> list[tuple[float, int]]:
    """(fraction, m) of the job's generous multi-machine runs on the target, up to 8%.

    Runs on other machine types and runs outside the size split's training range do not
    count toward the design.
    """
    found = []
    mine = runs["job_id"] == job
    if "machine_type" in runs:
        mine &= runs["machine_type"] == mr.NODE_TYPE
    for run_id in runs.loc[mine, "run_id"]:
        match = _RUN_ID.search(run_id)
        if match and int(match["m"]) > 1 and float(match["pct"]) <= 100 * max(PHASE_B_FRACTIONS):
            found.append((float(match["pct"]) / 100, int(match["m"])))
    return found


def phase_b(runs=None) -> list[mr.Planned]:
    """Each job's D-optimal Phase B configurations, each REPLICATES times."""
    chosen = []
    for job in mr.V1_JOBS:
        prior = prior_configurations(runs, job) if runs is not None else []
        design = profiling.phase_b(
            PHASE_B_FRACTIONS, PHASE_B_MACHINES, prior=prior,
            cost=lambda f, m, job=job: minutes(job, f, m) * m / 60)
        chosen += [planned(job, r.input_fraction, r.machines, replicate=k)
                   for r in design for k in range(REPLICATES)]
    return chosen


def sizing(have: set[str]) -> list[mr.Planned]:
    """Each job at SIZING_FRACTIONS on 8 machines, unless Phase B already runs it."""
    return [p for job in mr.V1_JOBS for f in SIZING_FRACTIONS
            if (p := planned(job, f, NODES)).run_id not in have]


def probe_check(have: set[str]) -> list[mr.Planned]:
    """PROBE_CHECK's runs with idle probes (unless planned already) and without them."""
    runs = []
    for job, f, m in PROBE_CHECK:
        runs += [p for k in range(REPLICATES)
                 if (p := planned(job, f, m, replicate=k)).run_id not in have]
        runs += [planned(job, f, m, replicate=k, probe="start") for k in range(REPLICATES)]
    return runs


def first_wave(runs=None) -> list[mr.Planned]:
    wave = step1() + phase_b(runs)
    wave += sizing({p.run_id for p in wave})
    return wave + probe_check({p.run_id for p in wave})


def full_size(progress: mr.Progress) -> list[mr.Planned]:
    """Wave 3, planned on the lease from the sizing runs, with this type's time limits."""
    chosen = smoke.full_size(progress)
    for p in chosen:
        p.hours = max(p.hours or 0.0, minutes(p.job, p.fraction, p.m) / 60)
    return chosen


def store_runs(path: Path = mr.STORE):
    try:
        return store.Store(path).load("runs")
    except (FileNotFoundError, ValueError):
        return None


def waves() -> list:
    return [first_wave(store_runs()), step2(), full_size]


def basis_measurements(path: Path = mr.STORE) -> dict[str, tuple[float, float]]:
    """Job -> (W, C) from its latest generous 2% one-machine run on the target, if any.

    For the plan only: the lease measures W and C again in wave 1.
    """
    try:
        runs, stages = store.Store(path).load("runs"), store.Store(path).load("stages")
    except (FileNotFoundError, ValueError):
        return {}
    runs = runs[runs["machine_type"] == mr.NODE_TYPE]
    found = {}
    for run_id in sorted(runs["run_id"]):
        for job in mr.V1_JOBS:
            if run_id.endswith(f"-{job}-{STEP2_FRACTION * 100:g}pct-m1-gen"):
                rows = stages[stages["run_id"] == run_id]
                found[job] = mr.working_set(rows), float(rows["C"].max())
    return found


def preview_step2(generous_mib: int) -> tuple[list, list]:
    """Step 2 runs as stored W and C predict them: (kept, skipped with reasons)."""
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


def full_size_planned() -> list[mr.Planned]:
    """Wave 3 if every job qualifies, for the estimate before the lease."""
    return [planned(job, smoke.FULL, NODES) for job in mr.V1_JOBS]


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
    first = first_wave(store_runs())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        second, skipped = preview_step2(10 * 1024)
    third = full_size_planned()
    for number, wave in enumerate([first, second, third], 1):
        label = " (planned on the lease from the sizing runs)" if number == 3 else ""
        print(f"wave {number}: {len(wave)} runs, "
              f"{sum(p.hours_p75 * p.m for p in wave):.2f} node-hours{label}")
        for p in wave:
            memory = f"f_spark {p.f_spark:.3f}" if p.f_spark else ""
            print(f"  {p.run_id:38s} m={p.m}  {p.hours_p75 * 60:5.1f} min  {memory}")
    print(f"step 2 runs stored W and C predict will be skipped: {len(skipped)}")
    for p, reason in skipped:
        print(f"  {p.run_id:38s} {reason}")
    cost = estimate([first, second, third])
    print(f"data on each node: {cost['data_bytes'] / GiB:.0f} GiB, about "
          f"{cost['data'] * 60:.0f} min to write")
    print(f"runs: {cost['node_hours']:.1f} node-hours of work, packed into "
          f"{cost['runs']:.2f} h on {NODES} nodes")
    print(f"lease: {cost['setup']:.2f} h setup + {cost['data']:.2f} h data + "
          f"{cost['runs']:.2f} h runs = {cost['hours']:.2f} h, {cost['su']:.1f} SU")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    go = sub.add_parser("run")
    go.add_argument("--key-name", required=True)
    go.add_argument("--key-file", required=True)
    go.add_argument("--floating-ip")
    go.add_argument("--lease-id", help="attach to this active lease and keep it afterwards")
    load = sub.add_parser("ingest")
    load.add_argument("out")
    load.add_argument("--store", default=str(mr.STORE))
    args = parser.parse_args()
    if args.command == "plan":
        show(args)
    elif args.command == "run":
        mr.run(args, plan=waves, name="tcpp-zen5", results=RESULTS, hours=LEASE_HOURS,
               nodes=NODES)
    else:
        mr.ingest_store(args)


if __name__ == "__main__":
    main()
