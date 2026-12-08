"""The evaluation lease: the test runs of milestones 2-4 on the target, compute_zen5_grado.

Every run here is an evaluation run (`store.EVALUATION`), collected after the freeze, so
`frozen.check_test_runs` accepts it for final scoring, and no fit, PySR search or form
selection ever sees it. One 8-node lease, in waves:

1. Generous runs, which need nothing measured first:
   - Interpolation: every point of the Phase B grid, {1, 2, 4, 8}% x {2, 4, 8} machines,
     at which the job has no profiling run on the target (5 or 6 per job).
   - Size extrapolation: 16%, 40% and 100% on 8 machines, and 100% on 4. The size split
     trains on inputs up to 8%, so these are 2 to 12.5 times its largest input.
   - Replicates (milestone 4): a second run of three of those configurations per job, the
     largest interpolation point and 40% and 100% on 8 machines. The last two also time
     the memory sweep's reference, and are the bases of waves 2 and 3.
2. Regime extrapolation: 40% and 100% on 8 machines at rho 1.5 and 3, less PageRank at
   100%, whose generous full-size runs already spill (`REGIME_SKIP`). As in Phase A step
   2, rho is reached by shrinking spark.memory.fraction at a fixed heap, with W and C from
   wave 1's generous run of the same configuration, each stage's W counted for the tasks
   it runs at once per executor (`demand`): 4 GiB, or 6 GiB or generous where
   the page and user-memory floors rule the smaller heap out. Shrinking M_e would shrink
   user memory with it, and M_e-shrunk runs died of OutOfMemoryError on the first lease.
3. The memory sweep (milestone 3), one bisection step per wave, SWEEP_RUNS waves. Each
   job runs at full size on 8 machines, or at 40% if its generous full-size run spilled
   (PageRank did on the profiling lease), since its knee would then lie above the
   largest M_e a node allows. M_e is set directly, at Spark's default f_spark, as
   `queries.memory_requirement` varies it: first the lowest M_e whose user memory meets
   the job's floor (`profiling.user_memory_floor`), then halving the bracket in log M_e
   between the largest M_e too slow and the smallest within 5% (`DEFAULT_TOLERANCE`) of
   the median of the generous runs of the same configuration. A failed run counts as too
   slow. A job stops when its floor run is within tolerance (its knee is at or below the
   floor). `sweep.json` holds each job's runs and bracket.

Run times are planned from this type's 8-machine runs on the profiling lease (T = a +
b f 8/m minutes per job, plus a minute of start-up), 1.75 times where generous runs
spilled and 3 times for shrunk runs, which may recompute or spill. They set the time
limits (3 times the plan, at least 5 minutes) and the packing.

    uv run python experiments/evaluation_lease.py plan
    source <ncar openrc> && uv run python experiments/evaluation_lease.py run \\
        --key-name NAME --key-file PATH --lease-id ID [--stop-by 10:45]
    uv run python experiments/evaluation_lease.py ingest results/evaluation/<lease id>
    source <ncar openrc> && uv run python experiments/evaluation_lease.py retry \\
        results/evaluation/<lease id> --key-name NAME --key-file PATH --lease-id ID
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import memory_regime as mr
import numpy as np
import profiling_lease as pl

from tcpp.collect import store
from tcpp.design import profiling
from tcpp.mechanisms import tier2
from tcpp.model import SPARK_RESERVED, GiB, MiB

RESULTS = Path("results/evaluation")
RETRIES = Path("results/evaluation-retry")
NODES = 8
GRID_FRACTIONS = pl.PHASE_B_FRACTIONS
GRID_MACHINES = pl.PHASE_B_MACHINES
SIZE_POINTS = ((0.16, 8), (0.40, 8), (1.0, 8), (1.0, 4))
REPLICATED = ((0.40, 8), (1.0, 8))  # with each job's largest interpolation point
REGIME_FRACTIONS = (0.40, 1.0)
REGIME_RHOS = (1.5, 3.0)
# PageRank's generous full-size runs spill already (rho about 1.0 on the profiling lease),
# so they test the regime themselves; shrunk, each would take 30-50 minutes.
REGIME_SKIP = {("pagerank", 1.0)}
REGIME_HEAPS_MIB = (4 * 1024, 6 * 1024, None)  # the first the floors allow; None: generous
SWEEP_FRACTIONS = (1.0, 0.40)  # the first whose generous run did not spill
SWEEP_RUNS = 5
DEFAULT_F_SPARK = 0.6
# queries.DEFAULT_TOLERANCE, which `frozen` pins; not imported, to keep JAX out of the plan.
DEFAULT_TOLERANCE = 0.05
# Minutes on 8 zen5 machines, T = a + b f, fitted to the generous 8, 25 and 100% runs of
# the profiling lease (41f8b5d1, 4 executors of 4 cores).
SIZING = {
    "kmeans": (0.144, 1.375),
    "logreg": (0.149, 0.782),
    "pagerank": (0.155, 8.356),
    "sort": (0.092, 0.355),
    "tpcds_q25": (0.135, 0.112),
}
# Input fraction per 8 machines from which generous runs spilled on the profiling lease.
SPILLS_FROM = {"pagerank": 1.0}
START_MINUTES = pl.START_MINUTES
SPILL_FACTOR = pl.SPILL_FACTOR
SHRUNK_FACTOR = 3.0
ZONE = ZoneInfo("America/Chicago")  # --stop-by is local time there
LEASE_HOURS = 20.0  # a cap, if the script makes its own lease; meant for --lease-id


def minutes(job: str, fraction: float, m: int, shrunk: bool = False) -> float:
    """Planned wall-clock minutes of one run (see the module docstring)."""
    a, b = SIZING[job]
    planned = START_MINUTES + a + b * fraction * 8 / m
    if fraction * 8 / m >= SPILLS_FROM.get(job, math.inf):
        planned *= SPILL_FACTOR
    return planned * (SHRUNK_FACTOR if shrunk else 1.0)


def planned(job: str, fraction: float, m: int, shrunk: bool = False, **fields) -> mr.Planned:
    return mr.Planned(job, fraction, m, evaluation=True,
                      hours=minutes(job, fraction, m, shrunk) / 60, **fields)


# Wave 1


def held_out_points(runs, job: str) -> list[tuple[float, int]]:
    """Grid points without a generous profiling run of the job on the target."""
    if runs is not None and "source" in runs:
        runs = runs[runs["source"] == store.PROFILING]
    profiled = set(pl.prior_configurations(runs, job)) if runs is not None else set()
    profiled = {(round(f, 4), m) for f, m in profiled}
    return [(f, m) for f, m in itertools.product(GRID_FRACTIONS, GRID_MACHINES)
            if (round(f, 4), m) not in profiled]


def interpolation(runs) -> list[mr.Planned]:
    return [planned(job, f, m) for job in mr.V1_JOBS for f, m in held_out_points(runs, job)]


def size_runs() -> list[mr.Planned]:
    return [planned(job, f, m) for job in mr.V1_JOBS for f, m in SIZE_POINTS]


def replicates(interpolated: list[mr.Planned]) -> list[mr.Planned]:
    """A second run of each job's largest interpolation point and of REPLICATED."""
    runs = []
    for job in mr.V1_JOBS:
        mine = [p for p in interpolated if p.job == job]
        points = [max((p.fraction, p.m) for p in mine)] if mine else []
        runs += [planned(job, f, m, replicate=1) for f, m in points + list(REPLICATED)]
    return runs


def first_wave(runs=None) -> list[mr.Planned]:
    interpolated = interpolation(runs)
    return interpolated + size_runs() + replicates(interpolated)


# Wave 2


def demand(stages, m: int = NODES) -> float:
    """The largest per-executor memory demand over a run's stages, concurrent W + C.

    A stage with fewer tasks than slots runs fewer than c_e at once per executor
    (`tier2.concurrent_tasks`): on 8 machines, a 64-partition shuffle runs 2, and counting
    c_e = 4 there would double Sort's and PageRank's rho, whose W is about 2 GiB at 100%.
    """
    concurrent = tier2.concurrent_tasks(stages["n"].to_numpy(float), mr.C_E, m, mr.E)
    W = np.nan_to_num(stages["W_p95"].to_numpy(float))
    C = np.nan_to_num(stages["C"].to_numpy(float))
    return float(np.max(concurrent * W + C))


def regime_memory(job: str, rho: float, need: float,
                  generous_mib: int) -> tuple[int | None, float]:
    """(heap MiB, f_spark) for rho at demand ``need``: the first heap the floors allow.

    The floors count c_e tasks per executor, as the scan stages run. Raises ValueError,
    with each heap's reason, if no heap of REGIME_HEAPS_MIB passes.
    """
    reasons = []
    for heap in REGIME_HEAPS_MIB:
        M_e = (heap or generous_mib) * MiB
        try:
            f_spark = profiling.fraction_for_pressure(rho, need, 0.0, 1, M_e)
        except ValueError as error:
            reasons.append(f"{heap or 'generous'}: {error}")
            continue
        if f_spark > DEFAULT_F_SPARK:
            # More pool than Spark's default leaves less user memory than a generous run
            # has: on 2026-12-08, K-Means and Sort at 100% died of OutOfMemoryError at
            # f_spark 0.62 and 0.77 on 4 GiB heaps, above the floors measured at 2%.
            reasons.append(f"{heap or 'generous'} MiB: f_spark {f_spark:.2f} > "
                           f"{DEFAULT_F_SPARK}")
            continue
        reason = profiling.step2_floor(f_spark, M_e, mr.C_E, mr.PAGE_BYTES,
                                       mr.MIN_TASK_PAGES, profiling.user_memory_floor(job))
        if reason is None:
            return heap, f_spark
        reasons.append(f"{heap or 'generous'} MiB: {reason}")
    raise ValueError("; ".join(reasons))


def basis_tables(progress: mr.Progress, job: str, fraction: float):
    """Stages of the generous 8-machine run of (job, fraction) on this lease, or None."""
    p = mr.Planned(job, fraction, NODES)
    inputs = progress.inputs or {}
    tables = mr.ingest(progress.out, p, progress.machine, progress.generous,
                       inputs.get("skew", {}), sizes=inputs.get("inputs"))
    return None if tables is None else tables[1]


def regime_points() -> list[tuple[str, float]]:
    return [(job, f) for job, f in itertools.product(mr.V1_JOBS, REGIME_FRACTIONS)
            if (job, f) not in REGIME_SKIP]


def regime(progress: mr.Progress) -> list[mr.Planned]:
    """Wave 2, with f_spark set from wave 1's generous runs (`regime_memory`)."""
    runs, skipped = [], {}
    for job, fraction in regime_points():
        stages = basis_tables(progress, job, fraction)
        if stages is None or stages.empty:
            for rho in REGIME_RHOS:
                skipped[planned(job, fraction, NODES, True, rho=rho).run_id] = "no basis run"
            continue
        W, C, need = mr.working_set(stages), float(stages["C"].max()), demand(stages)
        for rho in REGIME_RHOS:
            try:
                heap, f_spark = regime_memory(job, rho, need, progress.generous)
            except ValueError as error:
                skipped[planned(job, fraction, NODES, True, rho=rho).run_id] = str(error)
                continue
            runs.append(planned(job, fraction, NODES, True, rho=rho, heap_mib=heap,
                                M_e_mib=heap, f_spark=f_spark, W=W, C=C))
    (progress.out / "regime.json").write_text(json.dumps(
        {"planned": [p.run_id for p in runs], "skipped": skipped}, indent=2))
    for run_id, reason in skipped.items():
        print(f"regime: skipping {run_id}: {reason}", flush=True)
    return runs


# Wave 3: the memory sweep


def floor_mib(job: str) -> int:
    """The lowest M_e at the default f_spark whose user memory meets the job's floor."""
    user = mr.C_E * profiling.user_memory_floor(job) / (1.0 - DEFAULT_F_SPARK)
    return max(math.ceil((SPARK_RESERVED + user) / MiB), mr.MIN_EXECUTOR_MIB)


def app_seconds(out: Path, run_id: str) -> float | None:
    """The application's time from its own events, as `store.ingest_listener` takes it."""
    events = sorted((Path(out) / run_id / "events").glob("*.jsonl"))
    if not events:
        return None
    span = [e["time"] for e in store.read_events(events[0])
            if e["event"] in ("app_start", "app_end")]
    return (max(span) - min(span)) / 1000.0 if len(span) >= 2 else None


def sweep_run(job: str, fraction: float, M_e_mib: int) -> mr.Planned:
    return planned(job, fraction, NODES, True, M_e_mib=M_e_mib)


def start_sweep(progress: mr.Progress) -> dict:
    """Each job's sweep size and reference time, from wave 1's generous runs."""
    state = {}
    for job in mr.V1_JOBS:
        entry = {"floor_mib": floor_mib(job), "generous_mib": progress.generous, "runs": [],
                 "low_mib": None, "high_mib": progress.generous, "done": None}
        for fraction in SWEEP_FRACTIONS:
            stages = basis_tables(progress, job, fraction)
            if stages is None or stages.empty:
                entry["done"] = f"no generous run at {fraction:.0%}"
                continue
            if float(stages["S"].sum()) > 0:
                entry["done"] = f"the generous run at {fraction:.0%} spilled"
                continue
            base = mr.Planned(job, fraction, NODES)
            times = [t for k in range(len(REPLICATED) + 1)
                     if (t := app_seconds(progress.out, replace(base, replicate=k).run_id))]
            entry.update(fraction=fraction, reference_s=float(np.median(times)),
                         reference_runs=len(times), done=None)
            break
        state[job] = entry
    return state


def record_result(entry: dict, M_e_mib: int, seconds: float | None,
                  tolerance: float = DEFAULT_TOLERANCE) -> None:
    """Add one sweep run's outcome to a job's bracket; None: the run failed."""
    slow = seconds is None or seconds > (1.0 + tolerance) * entry["reference_s"]
    entry["runs"].append({"M_e_mib": M_e_mib, "seconds": seconds, "slow": slow})
    if slow:
        entry["low_mib"] = max(entry["low_mib"] or 0, M_e_mib)
    else:
        entry["high_mib"] = min(entry["high_mib"], M_e_mib)
    if not slow and M_e_mib <= entry["floor_mib"]:
        entry["done"] = "within tolerance at the floor: the knee is at or below it"


def next_memory(entry: dict, runs: int = SWEEP_RUNS) -> int | None:
    """The job's next sweep M_e in MiB, or None once it is done."""
    if entry["done"]:
        return None
    if len(entry["runs"]) >= runs:
        entry["done"] = f"bisected {runs} times"
        return None
    if entry["low_mib"] is None:
        return entry["floor_mib"]
    return round(math.sqrt(entry["low_mib"] * entry["high_mib"]))


def sweep_step(progress: mr.Progress) -> list[mr.Planned]:
    """One bisection step for every job still sweeping; state in sweep.json."""
    path = progress.out / "sweep.json"
    state = json.loads(path.read_text()) if path.exists() else start_sweep(progress)
    done = {r.run_id: r for r in progress.records}
    for entry in state.values():
        pending = entry.pop("pending", None)
        if pending is None:
            continue
        record = done.get(pending["run_id"])
        ok = record is not None and record.ok
        seconds = app_seconds(progress.out, pending["run_id"]) if ok else None
        record_result(entry, pending["M_e_mib"], seconds)
    runs = []
    for job, entry in state.items():
        M_e_mib = next_memory(entry)
        if M_e_mib is None:
            continue
        p = sweep_run(job, entry["fraction"], M_e_mib)
        entry["pending"] = {"run_id": p.run_id, "M_e_mib": M_e_mib}
        runs.append(p)
    path.write_text(json.dumps(state, indent=2))
    for job, entry in state.items():
        bracket = f"{entry['low_mib']}-{entry['high_mib']} MiB"
        print(f"sweep {job}: {len(entry['runs'])} runs, bracket {bracket}, "
              f"{entry['done'] or 'next ' + entry['pending']['run_id']}", flush=True)
    return runs


def waves(runs=None) -> list:
    return [first_wave(runs if runs is not None else pl.store_runs()), regime,
            *[sweep_step] * (SWEEP_RUNS + 1)]  # the last records the fifth step's results


# Planning


def preview_regime() -> list[mr.Planned]:
    """Wave 2 at the 4 GiB heap, f_spark unset: the lease sets it from wave 1."""
    return [planned(job, f, NODES, True, rho=rho, heap_mib=REGIME_HEAPS_MIB[0])
            for job, f in regime_points() for rho in REGIME_RHOS]


def preview_sweep() -> list[list[mr.Planned]]:
    """SWEEP_RUNS steps per job at the floor's M_e, at the size the profiling lease suggests."""
    steps = []
    for _ in range(SWEEP_RUNS):
        steps.append([sweep_run(job, next(f for f in SWEEP_FRACTIONS
                                          if f * 8 / NODES < SPILLS_FROM.get(job, math.inf)),
                                floor_mib(job)) for job in mr.V1_JOBS])
    return steps


def profiled_data() -> dict[str, list[int]]:
    """Data the profiling lease left on each node (`mr.data_needs`)."""
    plan = pl.first_wave(pl.store_runs()) + pl.step2() + pl.full_size_planned()
    return mr.data_needs(plan)


def estimate(plan: list[list[mr.Planned]], present: dict) -> dict:
    """Lease hours: the new data at the disk's rate, and each wave packed."""
    everything = [p for wave in plan for p in wave]
    new = mr.new_bytes(mr.data_needs(everything), present) / 1.2
    writing = new / pl.DATA_BYTES_PER_HOUR
    runs = sum(mr.batch_plan(wave, NODES).makespan for wave in plan if wave)
    node_hours = sum(p.hours_p75 * p.m for p in everything)
    return {"data_bytes": new, "data": writing, "runs": runs, "hours": writing + runs,
            "node_hours": node_hours}


def show(args) -> None:
    runs = pl.store_runs()
    first, second, sweep = first_wave(runs), preview_regime(), preview_sweep()
    kinds = {"interpolation": interpolation(runs), "size": size_runs(),
             "replicates": replicates(interpolation(runs))}
    for name, chosen in kinds.items():
        print(f"wave 1 {name}: {len(chosen)} runs")
        for p in chosen:
            print(f"  {p.run_id:34s} m={p.m}  {p.hours_p75 * 60:5.1f} min")
    print(f"wave 2 regime: {len(second)} runs, f_spark set on the lease from wave 1")
    for p in second:
        print(f"  {p.run_id:34s} m={p.m}  {p.hours_p75 * 60:5.1f} min")
    print(f"wave 3 memory sweep: up to {SWEEP_RUNS} steps of {len(sweep[0])} runs, the first "
          "at each job's floor:")
    for p in sweep[0]:
        print(f"  {p.run_id:34s} m={p.m}  {p.hours_p75 * 60:5.1f} min  "
              f"floor {floor_mib(p.job)} MiB")
    plan = [first, second, *sweep]
    cost = estimate(plan, profiled_data())
    print(f"evaluation runs: {sum(len(w) for w in plan)} at most; the regime split gets "
          f"{len(second)} regime runs and the sweep runs past rho = 1")
    print(f"new data on each node: {cost['data_bytes'] / GiB:.0f} GiB, about "
          f"{cost['data'] * 60:.0f} min to write")
    print(f"runs: {cost['node_hours']:.1f} node-hours of work, packed into "
          f"{cost['runs']:.2f} h on {NODES} nodes; lease time {cost['hours']:.2f} h "
          "(time limits assume every run takes its plan)")


# Retries


def stop_time(clock: str | None, now: datetime | None = None) -> float | None:
    """Epoch seconds of the next HH:MM in ZONE, or None."""
    if not clock:
        return None
    now = now or datetime.now(ZONE)
    hour, minute = (int(part) for part in clock.split(":"))
    at = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return (at if at > now else at + timedelta(days=1)).timestamp()


def larger_heap(p: mr.Planned, generous_mib: int) -> mr.Planned:
    """A regime run whose f_spark exceeds the default, moved to the first larger heap of
    REGIME_HEAPS_MIB at which the same pool, so the same rho, needs at most the default."""
    if p.rho is None or not p.f_spark or p.f_spark <= DEFAULT_F_SPARK:
        return p
    pool = p.f_spark * ((p.heap_mib or generous_mib) - SPARK_RESERVED / MiB)
    for heap in REGIME_HEAPS_MIB:
        size = heap or generous_mib
        if size <= (p.heap_mib or generous_mib):
            continue
        f_spark = pool / (size - SPARK_RESERVED / MiB)
        if f_spark <= DEFAULT_F_SPARK:
            return replace(p, heap_mib=heap, M_e_mib=heap, f_spark=f_spark)
    return p


def retryable(out: Path) -> list[mr.Planned]:
    """Failed runs to run again, less the sweep's: a failed sweep run is a result.

    Regime runs planned above the default f_spark move to a larger heap (`larger_heap`).
    """
    generous = json.loads((Path(out) / "manifest.json").read_text())["generous_mib"]
    return [larger_heap(p, generous) for p in pl.failed_runs(out)
            if not (p.rho is None and p.M_e_mib)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    go = sub.add_parser("run")
    go.add_argument("--key-name", required=True)
    go.add_argument("--key-file", required=True)
    go.add_argument("--floating-ip")
    go.add_argument("--lease-id", help="attach to this active lease and keep it afterwards")
    go.add_argument("--stop-by", help="hard stop, HH:MM America/Chicago: no run after it")
    again = sub.add_parser("retry", help="rerun a lease's failed runs on the same lease")
    again.add_argument("out", help="the lease's results directory")
    again.add_argument("--key-name", required=True)
    again.add_argument("--key-file", required=True)
    again.add_argument("--floating-ip")
    again.add_argument("--lease-id", required=True)
    again.add_argument("--rerun", nargs="*", default=[],
                       help="run ids to run again under the same ids, replacing them")
    load = sub.add_parser("ingest")
    load.add_argument("out")
    load.add_argument("--store", default=str(mr.STORE))
    args = parser.parse_args()
    if args.command == "plan":
        show(args)
    elif args.command == "run":
        stop_by = stop_time(args.stop_by)
        if stop_by:
            print(f"hard stop at {datetime.fromtimestamp(stop_by, ZONE):%Y-%m-%d %H:%M %Z}",
                  flush=True)
        mr.run(args, plan=waves, name="tcpp-zen5", results=RESULTS, hours=LEASE_HOURS,
               nodes=NODES, stop_by=stop_by)
    elif args.command == "retry":
        out = Path(args.out)
        failed = retryable(out) + pl.reruns(out, args.rerun)
        print(f"retrying {len(failed)} runs: {[p.run_id for p in failed]}", flush=True)
        results = RETRIES / datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        mr.run(args, plan=lambda: [failed], name="tcpp-zen5", results=results,
               hours=LEASE_HOURS, nodes=NODES)
    else:
        # The profiling lease ran on the same lease and used the same names for its
        # full-size runs, so evaluation runs get a prefix of their own.
        lease = json.loads((Path(args.out) / "manifest.json").read_text())["lease_id"]
        args.prefix = f"{lease[:8]}-eval-"
        mr.ingest_store(args)


if __name__ == "__main__":
    main()
