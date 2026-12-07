"""The first Spark runs on two machines: a check that they work, then Phase B's first data.

Every run planned on two machines in the first two leases ran on one. Executors on the
second node could not resolve the driver's hostname and died at start-up, and nothing
noticed. `chameleon.spark_partition_script` now sets spark.driver.host to the driver's
address, and the listener records each task's host, so this lease checks the fix before
anything else:

1. Gate: one generous Sort run at 4% on both machines. Unless its tasks ran on both hosts
   and read shuffle data remotely, the lease is released without running the rest.
2. Generous runs of the four scale jobs at 2%, 4% and 8% on one and on two machines
   (training), and at 16% on each (held out: size and machine count together).
3. Memory-shrunk runs on two machines, rho = 1.5 and 3 (by spark.memory.fraction, as in
   the memory-regime lease): at 4% for training and at 16% held out. The 16% runs are the
   scale test the memory-regime lease planned on two machines but ran on one.

Selection judges the coordination and remote-shuffle terms only once 3 jobs have runs on
3 machine counts (ARCHITECTURE.md, Term libraries), so these runs fit the terms but leave
their forms at the reference; Phase B's 4 and 8 machines are needed to judge them.

    uv run python experiments/two_machines.py plan
    source <openrc> && uv run python experiments/two_machines.py run \\
        --key-name NAME --key-file PATH [--floating-ip IP]
    uv run python experiments/two_machines.py ingest results/two-machines/<lease id> \\
        [--store results/store]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import memory_regime as mr

from tscm.design import chameleon
from tscm.design.packing import BatchPlan, RunRequest, pack

RESULTS = Path("results/two-machines")
LEASE_HOURS = 3.0  # a cap: the lease is released as soon as the runs finish
GATE = mr.Planned("sort", 0.04, 2)
TRAIN_FRACTIONS = (0.02, 0.04, 0.08)
HELD_OUT_FRACTION = 0.16
RHOS = (1.5, 3.0)
# Lease 2 (de0a4ca6): actual run time over the planned p75, median, and the time outside
# runs (provisioning, node setup, calibration, data generation, release).
ACTUAL_OVER_P75 = {False: 0.53, True: 0.16}  # keyed by memory-shrunk
SETUP_HOURS = 0.25


def waves() -> list[list[mr.Planned]]:
    generous = [mr.Planned(job, f, m) for job in mr.SCALE_JOBS for f in TRAIN_FRACTIONS
                for m in (1, 2)]
    generous += [mr.Planned(job, HELD_OUT_FRACTION, m, evaluation=True)
                 for job in mr.SCALE_JOBS for m in (1, 2)]
    shrunk = [mr.Planned(job, f, 2, rho, mr.FRACTION, evaluation=f == HELD_OUT_FRACTION)
              for job in mr.SCALE_JOBS for f in (0.04, HELD_OUT_FRACTION) for rho in RHOS]
    return [[GATE], [p for p in generous if p.run_id != GATE.run_id], shrunk]


def gate(out: Path, records: list[chameleon.RunRecord]) -> str | None:
    """Why the remaining waves should not run, or None when two machines worked."""
    record = next((r for r in records if r.run_id == GATE.run_id), None)
    if record is None:
        return None
    if not record.ok:
        return f"the gate run failed (rc={record.returncode}) {record.note}"
    hosts = mr.task_hosts(out / GATE.run_id)
    if len(hosts) < 2:
        return f"tasks ran on {len(hosts)} host(s): {sorted(hosts)}"
    tasks = mr._task_events(out / GATE.run_id)
    remote = sum(t["shuffle_remote_bytes"] for t in tasks)
    if remote <= 0:
        return "no shuffle bytes were read from the other machine"
    print(f"gate passed: tasks on {sorted(hosts)}, {remote / 2**30:.2f} GiB read remotely",
          flush=True)
    return None


def estimate(plan: list[list[mr.Planned]]) -> dict:
    """Lease hours and SU, from the planned p75 times and from lease 2's actual ratios."""
    def packed(wave, scale):
        requests = [RunRequest(p.run_id, mr.JOBS[p.job].job_id, p.m,
                               p.hours_p75 * (ACTUAL_OVER_P75[p.rho is not None] if scale
                                              else 1.0),
                               mr.NODE_TYPE, phase=p.phase, evaluation=p.evaluation)
                    for p in wave]
        return BatchPlan(mr.NODE_TYPE, mr.NODES, chameleon.CPU_RATE,
                         pack(requests, mr.NODES))

    result = {}
    for label, scale in (("p75", False), ("expected", True)):
        hours = SETUP_HOURS + sum(packed(wave, scale).makespan for wave in plan)
        result[label] = (hours, hours * mr.NODES * chameleon.CPU_RATE)
    return result


def show(args) -> None:
    plan = waves()
    for number, wave in enumerate(plan, 1):
        print(f"wave {number}: {len(wave)} runs")
        for p in wave:
            memory = "generous" if p.rho is None else f"rho={p.rho:g}"
            role = "held out" if p.evaluation else "training"
            print(f"  {p.run_id:32s} {p.files:3d} files  m={p.m}  {memory:9s} {role:8s} "
                  f"p75 {p.hours_p75 * 60:5.1f} min")
    runs = [p for wave in plan for p in wave]
    print(f"{len(runs)} runs: {sum(not p.evaluation for p in runs)} training, "
          f"{sum(p.evaluation for p in runs)} held out; "
          f"{sum(p.m == 2 for p in runs)} on two machines")
    for label, (hours, su) in estimate(plan).items():
        print(f"{label:9s} {hours:.2f} h lease, {su:.1f} SU "
              f"(including {SETUP_HOURS:.2f} h of setup)")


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
        mr.run(args, plan=waves, name="tscm-twomachines", results=RESULTS,
               hours=LEASE_HOURS, gate=gate)
    else:
        mr.ingest_store(args)


if __name__ == "__main__":
    main()
