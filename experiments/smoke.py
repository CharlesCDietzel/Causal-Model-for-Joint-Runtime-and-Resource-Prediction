"""The first 8-node lease: does Spark run on 8 machines, and how long do the v1 jobs take?

The Budget plan (ARCHITECTURE.md) sizes each job's s_target so that a full-size run on 8
machines takes about 30 minutes, measured in a smoke batch rather than assumed, and
re-costs the plan from the measured times. Leases 2 and 3 suggest the provisional
s_target (400 parts of 332 MiB) is much smaller than that: K-Means read 16% of it in
104 s on one machine, so a full-size run on 8 machines would take a few minutes. Every
node holds a copy of every input (decision 5), so a node's disk may bound s_target
before run time does. This lease measures both:

1. Gate: Sort at 8% on all 8 machines. Unless its tasks ran on all 8 hosts and read
   shuffle data remotely, the lease is released before any larger data is written.
2. Sizing: the five v1 jobs at 8% and 25% of the provisional s_target on 8 machines, and
   logistic regression, PageRank and query 25 at 2% and 8% on one machine, their first
   runs on Chameleon (TPC-DS at SF 2, 8 and 25 of S = 100).
3. Full size, planned from wave 2: each job at 100% on 8 machines if the line through
   its two 8-machine times predicts at most MAX_FULL_MINUTES, its data fits on the disk
   left, and the predicted times fit in the lease. Cheapest first.

Every run has generous memory and 64 shuffle partitions, as in Phase A and B, and
measures M_base with the listener's plugin (idle probes, `memory_regime.GC_PROBE`). None is an
evaluation run: they are stored as profiling runs, and the size split, which trains on
inputs up to 8% of s_target by bytes, leaves out the larger ones.

    uv run python experiments/smoke.py plan
    source <openrc> && uv run python experiments/smoke.py run \\
        --key-name NAME --key-file PATH [--floating-ip IP]
    uv run python experiments/smoke.py size results/smoke/<lease id>
    uv run python experiments/smoke.py ingest results/smoke/<lease id> [--store results/store]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import memory_regime as mr
import numpy as np
import pandas as pd

from tcpp.design import chameleon
from tcpp.model import GiB

RESULTS = Path("results/smoke")
NODES = 8
LEASE_HOURS = 3.0  # a cap: the lease is released as soon as the runs finish
GATE = mr.Planned("sort", 0.08, NODES)
SIZING_FRACTIONS = (0.08, 0.25)
SINGLE_FRACTIONS = (0.02, 0.08)
NEW_JOBS = ("logreg", "pagerank", "tpcds_q25")  # no Chameleon run yet
FULL = 1.0
MAX_FULL_MINUTES = 40.0
TARGET_MINUTES = 30.0  # a full-size run on 8 machines (Budget plan, Sizing rule)
PLANNED_OVER_PREDICTED = 1.3  # a full-size run's planned hours over its predicted time
RELEASE_MARGIN_HOURS = 0.5  # left in the lease for full-size data and release
SETUP_HOURS = 0.35  # provisioning, setup and calibration: lease 3 took 0.25 on 2 nodes
# Writing data is bounded by the disk: 378 MB/s on compute_cascadelake_r (calibration),
# half of it after Parquet encoding and dsdgen.
DATA_BYTES_PER_HOUR = 0.5 * 378e6 * 3600


def sizing_runs() -> list[mr.Planned]:
    runs = [mr.Planned(job, f, NODES) for job in mr.V1_JOBS for f in SIZING_FRACTIONS]
    runs += [mr.Planned(job, f, 1) for job in NEW_JOBS for f in SINGLE_FRACTIONS]
    return [p for p in runs if p.run_id != GATE.run_id]


def wall_minutes(records) -> dict[str, float]:
    """Run id -> minutes from start to end, for the runs that succeeded."""
    return {r.run_id: (r.end_time - r.start_time) / 60 for r in records if r.ok}


def predicted_full_minutes(job: str, minutes: dict[str, float]) -> float | None:
    """A full-size run's minutes on 8 machines, on the line through the sizing runs."""
    points = [(f, minutes[run_id]) for f in SIZING_FRACTIONS
              if (run_id := mr.Planned(job, f, NODES).run_id) in minutes]
    if len(points) < 2:
        return None
    (f0, t0), (f1, t1) = points
    slope = max((t1 - t0) / (f1 - f0), 0.0)
    return t1 + slope * (FULL - f1)


def full_size(progress: mr.Progress) -> list[mr.Planned]:
    """Wave 3: the full-size runs wave 2 predicts the lease and the disk can afford."""
    minutes = wall_minutes(progress.records)
    predicted = {job: predicted_full_minutes(job, minutes) for job in mr.V1_JOBS}
    chosen, reasons = [], {}
    present, room = dict(progress.present), progress.free_bytes
    hours = progress.hours_left - RELEASE_MARGIN_HOURS
    for job in sorted(mr.V1_JOBS, key=lambda j: predicted[j] or np.inf):
        if predicted[job] is None:
            reasons[job] = "no time from both sizing runs"
            continue
        if predicted[job] > MAX_FULL_MINUTES:
            reasons[job] = f"predicted {predicted[job]:.0f} min > {MAX_FULL_MINUTES:.0f}"
            continue
        p = mr.Planned(job, FULL, NODES, hours=PLANNED_OVER_PREDICTED * predicted[job] / 60)
        need = mr.new_bytes(mr.data_needs([p]), present)
        if need > room:
            reasons[job] = f"needs {need / GiB:.0f} GiB more disk, {room / GiB:.0f} free"
            continue
        if p.hours_p75 + need / DATA_BYTES_PER_HOUR > hours:
            reasons[job] = f"{p.hours_p75:.2f} h does not fit in the {hours:.2f} h left"
            continue
        room -= need
        hours -= p.hours_p75 + need / DATA_BYTES_PER_HOUR
        present = mr.merge_needs(present, mr.data_needs([p]))
        chosen.append(p)
    plan = {"predicted_minutes": predicted, "chosen": [p.run_id for p in chosen],
            "skipped": reasons}
    (progress.out / "full_size.json").write_text(json.dumps(plan, indent=2))
    for job, reason in reasons.items():
        print(f"full size: skipping {job}: {reason}", flush=True)
    return chosen


def waves() -> list:
    return [[GATE], sizing_runs(), full_size]


def gate(out: Path, records: list[chameleon.RunRecord]) -> str | None:
    """Why the remaining waves should not run, or None when 8 machines worked."""
    record = next((r for r in records if r.run_id == GATE.run_id), None)
    return mr.spread(out, record, NODES) if record else None


def full_size_p75() -> list[mr.Planned]:
    """Wave 3 as the p75 rule would plan it, for the estimate before the lease."""
    return [mr.Planned(job, FULL, NODES) for job in mr.V1_JOBS]


def estimate() -> dict:
    """Lease hours and SU: setup, data at the disk's rate, and each wave packed at p75."""
    plan = [[GATE], sizing_runs(), full_size_p75()]
    everything = [p for wave in plan for p in wave]
    data = mr.disk_needed(mr.data_needs(everything)) / 1.2
    runs = sum(mr.batch_plan(wave, NODES).makespan for wave in plan)
    hours = SETUP_HOURS + data / DATA_BYTES_PER_HOUR + runs
    return {"setup": SETUP_HOURS, "data": data / DATA_BYTES_PER_HOUR, "runs": runs,
            "hours": hours, "su": hours * NODES * chameleon.CPU_RATE,
            "disk": mr.disk_needed(mr.data_needs(everything)),
            "data_bytes": data}


def show(args) -> None:
    for number, wave in enumerate([[GATE], sizing_runs(), full_size_p75()], 1):
        label = " (planned on the lease from wave 2; p75 rule shown)" if number == 3 else ""
        print(f"wave {number}: {len(wave)} runs{label}")
        for p in wave:
            unit = "SF" if mr.DATASETS[p.dataset].kind == mr.SCALES else "parts"
            print(f"  {p.run_id:30s} {p.files:4d} {unit:5s} m={p.m}  "
                  f"p75 {p.hours_p75 * 60:5.1f} min")
    cost = estimate()
    print(f"data on each node: {cost['data_bytes'] / GiB:.0f} GiB "
          f"({cost['disk'] / GiB:.0f} GiB with 20% to spare), "
          f"about {cost['data'] * 60:.0f} min to write")
    print(f"lease: {cost['setup']:.2f} h setup + {cost['data']:.2f} h data + "
          f"{cost['runs']:.2f} h runs = {cost['hours']:.2f} h, {cost['su']:.1f} SU "
          f"(cap {LEASE_HOURS:.1f} h, {LEASE_HOURS * NODES * chameleon.CPU_RATE:.0f} SU)")


def size(args) -> None:
    """Per job: run times on 8 machines, and the s_target where a run takes 30 minutes.

    T is the application's time from its events, fitted as a + b f over the generous
    8-machine runs. The s_target at TARGET_MINUTES is in bytes on disk and in units of the
    provisional one; the disk bound is what one node had free before any data, for that
    job's dataset alone (TPC-DS needs about 1.7 S for its fractions).
    """
    out = Path(args.out)
    frame = mr.summarize(out)
    manifest = json.loads((out / "manifest.json").read_text())
    free = manifest.get("disk_free_bytes")
    sizes = mr.as_sizes(manifest.get("inputs"))
    ok = frame[frame["ok"].fillna(False).astype(bool) & frame["T"].notna()]
    print(ok[["run_id", "m", "fraction", "T", "input_bytes"]].to_string(index=False))
    rows = []
    for job, runs in ok[(ok["m"] == NODES) & ok["rho"].isna()].groupby("job"):
        if runs["fraction"].nunique() < 2:
            continue
        b, a = np.polyfit(runs["fraction"], runs["T"] / 60, 1)
        fraction = (TARGET_MINUTES - a) / b if b > 0 else np.inf
        full = mr.input_size(mr.Planned(job, FULL, NODES), sizes)[0]
        held = 1.7 if mr.DATASETS[mr.JOBS[job].dataset].kind == mr.SCALES else 1.0
        disk = free / (held * full * 1.2) if free else np.nan
        rows.append({"job": job, "fixed_min": a, "min_per_full": b,
                     "full_min": a + b, "s_target_30min": fraction,
                     "s_target_30min_GiB": fraction * full / GiB, "disk_bound": disk,
                     "su_full_run": (a + b) / 60 * NODES * chameleon.CPU_RATE})
    table = pd.DataFrame(rows)
    with pd.option_context("display.float_format", "{:.3g}".format, "display.width", 200):
        print(table.to_string(index=False))
        # Whether the idle probes are cheap enough at generous memory, or a second batch
        # should run without them.
        probes = ["run_id", "M_base_mib", "M_jvm_mib", "probes_idle", "probe_pause_max_ms",
                  "probe_pause_share"]
        print(ok[[c for c in probes if c in ok]].to_string(index=False))
    table.to_csv(out / "sizing.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    go = sub.add_parser("run")
    go.add_argument("--key-name", required=True)
    go.add_argument("--key-file", required=True)
    go.add_argument("--floating-ip")
    look = sub.add_parser("size")
    look.add_argument("out")
    load = sub.add_parser("ingest")
    load.add_argument("out")
    load.add_argument("--store", default=str(mr.STORE))
    args = parser.parse_args()
    if args.command == "plan":
        show(args)
    elif args.command == "run":
        mr.run(args, plan=waves, name="tcpp-smoke", results=RESULTS, hours=LEASE_HOURS,
               gate=gate, nodes=NODES)
    elif args.command == "size":
        size(args)
    else:
        mr.ingest_store(args)


if __name__ == "__main__":
    main()
