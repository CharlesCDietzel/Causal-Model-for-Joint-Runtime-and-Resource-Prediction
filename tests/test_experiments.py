"""The lease scripts' planning, data generation and sizing, without a lease."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import memory_regime as mr  # noqa: E402


def test_each_job_reads_its_own_dataset():
    assert mr.Planned("logreg", 0.02, 1).dataset == "rg8"
    assert mr.Planned("pagerank", 0.02, 1).dataset == "rmat"
    tpcds = mr.Planned("tpcds_q25", 0.04, 2)
    assert tpcds.dataset == "tpcds" and tpcds.files == 4  # scale factor 4 of 100
    assert mr.input_args(tpcds) == ["--input", f"{mr.DATA_ROOT}/tpcds", "--scale", "4"]
    assert mr.input_args(mr.Planned("pagerank", 0.02, 1))[-2:] == ["--files", "8"]
    with pytest.raises(ValueError, match="whole scale factor"):
        _ = mr.Planned("tpcds_q25", 0.005, 1).files


def test_earlier_manifests_keep_their_datasets():
    entry = {"job": "kmeans", "fraction": 0.02, "m": 1, "dataset": "rg8"}
    assert mr.planned_from(entry).files == 8
    first = mr.planned_from({"job": "sort", "fraction": 0.02, "m": 1})
    assert first.dataset == "rg256"
    # Leases 1-3 recorded one number, the points' file size.
    s, file_bytes, inputs = mr.input_size(mr.planned_from(entry), mr.as_sizes(347923857))
    assert file_bytes == 347923857 and s == 8 * 347923857 and inputs == {}


def test_lease2_plan_keeps_its_six_jobs():
    jobs = {p.job for wave in mr.waves() for p in wave}
    assert jobs == set(mr.LEASE2_JOBS)


def test_data_needs_cover_every_dataset_a_plan_reads():
    planned = [mr.Planned("kmeans", 0.02, 1), mr.Planned("logreg", 0.08, 1),
               mr.Planned("pagerank", 0.04, 2), mr.Planned("tpcds_q25", 0.01, 1),
               mr.Planned("tpcds_q25", 0.04, 1), mr.Planned("tpcds_q25", 0.01, 2)]
    needs = mr.data_needs(planned)
    assert needs == {"rg8": [32], "rmat": [16], "tpcds": [1, 4]}
    assert mr.data_queries(planned) == {"tpcds": ["q25"]}
    expected = 1.2 * (32 * mr.PART_BYTES + 16 * mr.GRAPH_PART_BYTES
                      + 5 * mr.TPCDS_SCALE_BYTES)
    assert mr.disk_needed(needs) == pytest.approx(expected)
    commands = mr.data_commands(needs, mr.data_queries(planned))
    assert "jobs/points.py" in commands[0] and "--files 32" in commands[0]
    assert "jobs/graph.py" in commands[1] and "--files 16" in commands[1]
    tpcds = commands[2]
    assert tpcds.index("tpcds_data.py build") < tpcds.index("--scale 1") < tpcds.index("--scale 4")
    for command in commands:
        subprocess.run(["bash", "-n"], input=command, text=True, check=True)


def test_measured_sizes_set_s_and_unmeasured_ones_fall_back():
    p = mr.Planned("tpcds_q25", 0.02, 1)
    tables = {"store_sales": [346e6, 1], "date_dim": [2e6, 1], "item": [319e6, 1]}
    sizes = {"tpcds": {"scales": {"2": {"q25": {"bytes": 667e6, "largest": 346e6,
                                                 "tables": tables}}}}}
    assert mr.input_size(p, sizes) == (667e6, 346e6, {t: (b, f) for t, (b, f) in tables.items()})
    cfg = mr.config(p, mr.Machine("x", 96, 2e11, 1.0, 1.0), 32768, {}, sizes)
    assert cfg.scan("date_dim") == (2e6, 2e6) and cfg.scan(None) == (667e6, 346e6)
    assert mr.input_size(p, {})[0] == 2 * mr.TPCDS_SCALE_BYTES
    graph = mr.Planned("pagerank", 0.01, 1)
    assert mr.input_size(graph, {}) == (4 * mr.GRAPH_PART_BYTES, mr.GRAPH_PART_BYTES, {})


def test_measure_inputs_reads_sizes_and_skew_from_generated_parts(tmp_path):
    for script, args in (("points.py", ["--rows", "4096", "--features", "4"]),
                         ("graph.py", ["--edges", "4096", "--scale", "12"])):
        name = "rg8" if script == "points.py" else "rmat"
        subprocess.run([sys.executable, str(ROOT / "jobs" / script), str(tmp_path / name),
                        "--files", "1", "--workers", "1", *args], check=True)
    measured = mr.measure_inputs({"rg8": [1], "rmat": [1]}, {}, str(tmp_path))
    assert set(measured["skew"]) == {"key", "zkey", "src"}
    assert measured["inputs"]["rmat"]["file_bytes"] == (
        tmp_path / "rmat" / "part-00000.parquet").stat().st_size


def test_runs_probe_executor_heaps_for_m_base():
    command = mr.submit_command(mr.Planned("sort", 0.08, 2), ["a", "b"], mr.GENEROUS_MIB)
    assert "spark.tcpp.gcProbe=idle" in command and mr.GC_LOG in command
    assert "-XX:MaxHeapFreeRatio=100" in command  # probes must not shrink the heap


def test_probe_costs_are_summarized_per_run():
    def probe(executor, kind, seconds):
        return {"event": "gc", "time": 0, "executor_id": executor, "host": "h",
                "collector": "G1 Old Generation", "action": "end of major GC",
                "cause": "System.gc()", "probe": kind, "duration_ms": 1000 * seconds,
                "heap_before": 0, "heap_after": 0, "heap_committed": 0, "old_after": 0,
                "execution": 0, "storage": 0, "non_heap": 0}

    events = [probe("0", "start", 0.03), probe("0", "idle", 0.2), probe("0", "idle", 0.3),
              probe("1", "idle", 0.4), probe("driver", "idle", 9.0),
              {**probe("1", None, 2.0), "cause": "Allocation Failure"}]  # the JVM's own
    fields = mr.probe_fields(events, T=100.0)
    assert fields["probes_idle"] == 3 and fields["probe_pause_max_ms"] == pytest.approx(400)
    assert fields["probe_pause_share"] == pytest.approx(0.53 / 100)  # executor 0's pauses
    assert mr.probe_fields([], 100.0)["probes_idle"] == 0


# The 8-node smoke batch (experiments/smoke.py).

import smoke  # noqa: E402

from tcpp.design.chameleon import RunRecord  # noqa: E402
from tcpp.model import GiB  # noqa: E402


def test_smoke_plan_gates_then_sizes_every_v1_job():
    gate, sizing, full = smoke.waves()
    assert gate == [smoke.GATE] and gate[0].m == smoke.NODES
    ids = [p.run_id for p in gate + sizing]
    assert len(ids) == len(set(ids))
    on_eight = {(p.job, p.fraction) for p in gate + sizing if p.m == smoke.NODES}
    assert on_eight == {(j, f) for j in mr.V1_JOBS for f in smoke.SIZING_FRACTIONS}
    assert {p.job for p in sizing if p.m == 1} == set(smoke.NEW_JOBS)
    assert all(p.files >= 1 for p in sizing)  # TPC-DS scale factors are whole
    assert not any(p.evaluation for p in sizing)
    assert callable(full)
    # Lease 2's runs keep their planned times: only the new jobs have work factors.
    assert {j: mr.JOBS[j].work for j in mr.LEASE2_JOBS} == dict.fromkeys(mr.LEASE2_JOBS, 1.0)


def record(run_id, minutes, ok=True):
    return RunRecord(run_id, "j", "B", "lease", ("h",), "partitioned", (), 0.0, minutes * 60,
                     0 if ok else 1, "")


def progress(tmp_path, records, free=1e13, hours_left=3.0, present=None):
    return mr.Progress(tmp_path, records, free, present or {}, {}, hours_left)


def sizing_records(times):
    return [record(mr.Planned(job, f, smoke.NODES).run_id, t)
            for job, pair in times.items() for f, t in zip(smoke.SIZING_FRACTIONS, pair,
                                                            strict=True)]


def test_full_size_runs_follow_the_line_through_the_sizing_runs(tmp_path):
    # Sort: 1 min at 8%, 2 min at 25%: 2 + 0.75 / 0.17 = 6.4 min at full size.
    times = {"sort": (1.0, 2.0), "kmeans": (1.0, 1.0), "pagerank": (5.0, 20.0)}
    records = sizing_records(times) + [record("logreg-8pct-m8-gen", 1.0)]
    chosen = smoke.full_size(progress(tmp_path, records))
    assert [p.job for p in chosen] == ["kmeans", "sort"]  # cheapest first
    assert chosen[1].hours == pytest.approx(smoke.PLANNED_OVER_PREDICTED * (2 + 0.75 / 0.17) / 60)
    written = json.loads((tmp_path / "full_size.json").read_text())
    assert "> 40" in written["skipped"]["pagerank"]  # 20 + 0.75 x 88 min
    assert "both sizing runs" in written["skipped"]["logreg"]
    assert "both sizing runs" in written["skipped"]["tpcds_q25"]


def test_full_size_runs_need_disk_and_lease_time(tmp_path):
    times = {"sort": (1.0, 2.0), "kmeans": (1.0, 1.0)}
    present = {"rg8": [100]}  # the sizing runs' points
    more = mr.new_bytes({"rg8": [400]}, present)
    assert more == pytest.approx(1.2 * 300 * mr.PART_BYTES)
    tight = progress(tmp_path, sizing_records(times), free=more - GiB, present=present)
    assert smoke.full_size(tight) == []
    # Both read the same points, so the second needs no more disk; time limits it.
    short = progress(tmp_path, sizing_records(times), present=present, hours_left=0.5
                     + more / smoke.DATA_BYTES_PER_HOUR + smoke.PLANNED_OVER_PREDICTED / 60)
    assert [p.job for p in smoke.full_size(short)] == ["kmeans"]


def test_inputs_of_two_waves_merge_per_scale_factor():
    first = {"skew": {"key": 0.1}, "inputs": {"tpcds": {"scales": {"2": {"q25": 1}}},
                                              "rg8": {"file_bytes": 5}}}
    second = {"skew": {"src": 0.3}, "inputs": {"tpcds": {"scales": {"8": {"q25": 2}}}}}
    merged = mr.merge_inputs(first, second)
    assert merged["skew"] == {"key": 0.1, "src": 0.3}
    assert merged["inputs"]["tpcds"]["scales"] == {"2": {"q25": 1}, "8": {"q25": 2}}
    assert merged["inputs"]["rg8"] == {"file_bytes": 5}
    assert mr.merge_needs({"tpcds": [2, 8], "rg8": [32]}, {"tpcds": [8, 25], "rg8": [100]}) == {
        "tpcds": [2, 8, 25], "rg8": [100]}


def test_runs_record_what_their_data_is_beyond_its_size():
    import fit_store

    from tcpp.collect import store

    machine = mr.Machine("x", 96, 2e11, 1.0, 1.0)
    small, large = (mr.config(mr.Planned("aggregate", f, 1), machine, 32768, {"key": 0.02})
                    for f in (0.02, 0.08))
    assert small.d == large.d == {"columns": 32.0, "record_bytes": 272.0,
                                  "key_domain": 2.0**26, "zipf": 1.1, "skew": 0.02}
    graph = mr.characteristics(mr.Planned("pagerank", 0.02, 1))
    assert graph["vertices"] == 2.0**26 and graph["rmat_a"] == 0.57
    assert mr.characteristics(mr.Planned("tpcds_q25", 0.02, 1)) == {"tables": 6.0,
                                                                     "fact_tables": 3.0}
    rows = pd.DataFrame([store.run_row(cfg, f"r{i}", "aggregate", "f", dataset="rg8")
                         for i, cfg in enumerate((small, large))])
    assert (rows["dataset"] == "rg8").all()
    assert fit_store.job_features(rows) == ()  # constant within a job: not model features


# The profiling lease (experiments/profiling_lease.py).

import profiling_lease as pl  # noqa: E402

from tcpp.design import profiling  # noqa: E402
from tcpp.model import MiB  # noqa: E402


def test_profiling_lease_covers_phase_a_and_b_for_every_v1_job():
    first, second = pl.first_wave(), pl.step2()
    ids = [p.run_id for p in first + second]
    assert len(ids) == len(set(ids))
    step1 = {(p.job, p.fraction) for p in first if p.m == 1}
    assert {(j, 0.005) for j in mr.V1_JOBS if j != "tpcds_q25"} <= step1
    assert ("tpcds_q25", 0.01) in step1  # whole scale factors only
    for job in mr.V1_JOBS:
        b = [p for p in first if p.job == job and p.m > 1 and p.probe == mr.GC_PROBE
             and p.fraction <= max(pl.PHASE_B_FRACTIONS)]
        assert {p.m for p in b} == {2, 4, 8}  # coordination forms need 3 machine counts
        # Sizing on 8 machines, as the smoke lease's wave 2: 8% and 25%.
        assert {mr.Planned(job, f, pl.NODES).run_id for f in pl.SIZING_FRACTIONS} <= set(ids)
    # Step 2 needs each job's generous 2% run from wave 1, on the same lease.
    assert {p.basis for p in second} <= set(ids)
    heaps = {(p.job, p.heap_mib) for p in second}
    assert {("kmeans", None), ("kmeans", 6144), ("kmeans", 4096), ("logreg", 2048)} <= heaps
    # At 4 tasks per executor every job's floor allows 2 GiB; at 8, only Sort's would.
    assert pl.heap_allowed("sort", 2048) and pl.heap_allowed("kmeans", 2048)
    assert not pl.heap_allowed("kmeans", 1024)
    assert all(p.hours_p75 > 0 for p in first + second)


def test_probe_check_runs_without_idle_probes_and_lets_the_heap_shrink():
    first = pl.first_wave()
    check = [p for p in first if p.probe != mr.GC_PROBE]
    assert {(p.job, p.probe) for p in check} == {("kmeans", "start"), ("sort", "start")}
    command = mr.submit_command(check[0], ["a", "b"], mr.GENEROUS_MIB)
    assert "spark.tcpp.gcProbe=start" in command and mr.NO_SHRINK not in command
    # Its counterpart with idle probes is in the plan too.
    assert check[0].run_id.replace("-startprobe", "") in {p.run_id for p in first}


def test_phase_b_counts_only_runs_on_the_target_machine_type():
    stored = pd.DataFrame({
        "job_id": ["kmeans"] * 3,
        "machine_type": [mr.NODE_TYPE, mr.NODE_TYPE, "compute_cascadelake_r"],
        "run_id": ["41f8b5d1-kmeans-4pct-m2-gen", "41f8b5d1-kmeans-25pct-m8-gen",
                   "7f97c133-kmeans-8pct-m8-gen"]})
    assert pl.prior_configurations(stored, "kmeans") == [(0.04, 2)]


def test_replicates_and_probes_survive_the_manifest():
    p = mr.Planned("sort", 0.04, 2, replicate=1, probe="start")
    assert p.run_id == "sort-4pct-m2-gen-startprobe-r2"
    entry = {**{k: getattr(p, k) for k in mr._PLANNED_FIELDS}, "run_id": p.run_id}
    assert mr.planned_from(entry).run_id == p.run_id
    old = {k: v for k, v in entry.items() if k not in ("replicate", "probe")}
    assert mr.planned_from(old).run_id == "sort-4pct-m2-gen"


def test_step2_runs_below_a_jobs_user_memory_floor_are_skipped(tmp_path):
    measured = {"kmeans-2pct-m1-gen": (1 * MiB, 512 * MiB), "sort-2pct-m1-gen": (40 * MiB, 0.0)}

    def at(job, rho, heap):
        p = mr.Planned(job, 0.02, 1, rho, mr.FRACTION, heap)
        mr.set_memory(p, tmp_path, None, mr.GENEROUS_MIB, {}, measured)
        return p

    assert at("sort", 0.8, 1536).f_spark < 0.3  # Sort's floor allows 1.5 GiB executors
    with pytest.raises(ValueError, match="user memory"):
        at("kmeans", 0.8, 1536)  # K-Means' does not
    assert profiling.user_memory_floor("sort") < profiling.user_memory_floor("kmeans")


def test_fits_use_the_target_machine_type_unless_told_otherwise():
    from tcpp.collect import store

    runs = pd.DataFrame({"run_id": ["a", "b"],
                         "machine_type": [store.TARGET_MACHINE_TYPE, "compute_cascadelake_r"]})
    assert list(store.on_machine(runs)["run_id"]) == ["a"]
    assert len(store.on_machine(runs, None)) == 2


def test_runs_are_ingested_with_the_layout_their_lease_ran():
    assert mr.layout({"e": 4, "c_e": 8}) == (4, 8)  # leases 1-3, smoke, first zen5 run
    assert mr.layout({}) == (4, 8)
    assert (mr.E, mr.C_E) == (4, 4)  # one task slot per hardware thread on zen5_grado
    cfg = mr.config(mr.Planned("sort", 0.02, 1), mr.Machine("t", 16, 64 * GiB, 0.0, 0.0),
                    mr.GENEROUS_MIB, {}, layout=(4, 8))
    assert cfg.c_e == 8


def test_retries_rerun_only_failed_runs_with_their_memory(tmp_path):
    ok, bad = mr.Planned("sort", 0.02, 1), mr.Planned("kmeans", 0.02, 1, 2.0, mr.FRACTION, 4096)
    bad.f_spark, bad.M_e_mib = 0.05, 4096
    def record(p, rc):
        return RunRecord(p.run_id, p.job, "A", "lease", ("h",), "partitioned", (), 0.0, 1.0,
                         rc, "")

    mr.save(tmp_path, [ok, bad], [record(ok, 0), record(bad, 1)], {})
    again = pl.failed_runs(tmp_path)
    assert [p.run_id for p in again] == [bad.run_id] and again[0].f_spark == 0.05
    assert [p.run_id for p in pl.repeats(tmp_path, [ok.run_id])] == ["sort-2pct-m1-gen-r2"]
    assert [p.run_id for p in pl.repeats(tmp_path, [bad.run_id])] == [bad.run_id + "-r2"]


# The evaluation lease (experiments/evaluation_lease.py).

import evaluation_lease as ev  # noqa: E402


def test_evaluation_lease_holds_out_unprofiled_grid_points():
    stored = pd.DataFrame({
        "job_id": ["sort"] * 4, "machine_type": [mr.NODE_TYPE] * 4,
        "source": ["profiling", "profiling", "profiling", "evaluation"],
        "run_id": ["41f8b5d1-sort-1pct-m2-gen", "41f8b5d1-sort-4pct-m8-gen-r2",
                   "41f8b5d1-sort-25pct-m8-gen", "abcdef12-sort-2pct-m4-gen"]})
    points = ev.held_out_points(stored, "sort")
    assert (0.01, 2) not in points and (0.04, 8) not in points
    assert (0.02, 4) in points  # an evaluation run is no profiling run
    assert len(points) == len(ev.GRID_FRACTIONS) * len(ev.GRID_MACHINES) - 2


def test_evaluation_lease_plan_is_all_test_runs():
    first = ev.first_wave()
    ids = [p.run_id for p in first + ev.preview_regime()]
    assert len(ids) == len(set(ids)) and all(p.evaluation for p in first)
    for job in mr.V1_JOBS:
        mine = {(p.fraction, p.m) for p in first if p.job == job and not p.replicate}
        assert set(ev.SIZE_POINTS) <= mine
        again = [p for p in first if p.job == job and p.replicate]
        assert len(again) == 3 and all(p.run_id.endswith("-r2") for p in again)
        # The bases of the regime runs and the sweep are generous runs of wave 1.
        assert {mr.Planned(job, f, ev.NODES).run_id for f in ev.REGIME_FRACTIONS} <= set(ids)
    # Every job's spilling size is planned longer; shrunk runs longer still.
    a, b = ev.SIZING["pagerank"]
    assert ev.minutes("pagerank", 1.0, 8) == pytest.approx(ev.SPILL_FACTOR * (1.0 + a + b))
    assert ev.minutes("pagerank", 0.4, 8) == pytest.approx(1.0 + a + 0.4 * b)
    assert ev.minutes("sort", 0.4, 8, shrunk=True) == ev.SHRUNK_FACTOR * ev.minutes("sort", 0.4, 8)


def test_evaluation_lease_stops_at_a_local_clock_time():
    from datetime import datetime

    now = datetime(2026, 12, 8, 3, 30, tzinfo=ev.ZONE)
    stop = datetime.fromtimestamp(ev.stop_time("10:45", now), ev.ZONE)
    assert (stop.day, stop.hour, stop.minute) == (8, 10, 45)
    assert datetime.fromtimestamp(ev.stop_time("02:00", now), ev.ZONE).day == 9
    assert ev.stop_time(None) is None
    assert ("pagerank", 1.0) not in ev.regime_points()
    assert len(ev.preview_regime()) == 18


def test_regime_memory_takes_the_smallest_heap_the_floors_allow():
    heap, f_spark = ev.regime_memory("kmeans", 1.5, 1 * GiB, 9325)
    assert heap == 4096 and 0 < f_spark < 0.6
    heap, f_spark = ev.regime_memory("kmeans", 1.5, 4 * GiB, 9325)
    assert heap == 6144 and f_spark <= 0.6  # 4 GiB would need f_spark 0.72
    assert ev.regime_memory("kmeans", 1.5, 6 * GiB, 9325)[0] is None  # 6 GiB: 0.70
    with pytest.raises(ValueError, match="f_spark 0.68"):  # past the default even generous
        ev.regime_memory("kmeans", 1.5, 9 * GiB, 9325)
    with pytest.raises(ValueError, match="generous"):
        ev.regime_memory("kmeans", 1.5, 40 * GiB, 9325)


def test_regime_demand_counts_the_tasks_a_stage_runs_at_once():
    stages = pd.DataFrame({"n": [400, 64], "W_p95": [10 * MiB, 2 * GiB],
                           "C": [3 * GiB, 0.0]})
    # 400 tasks fill the 4 slots of each of 32 executors; 64 run 2 per executor.
    assert ev.demand(stages) == max(4 * 10 * MiB + 3 * GiB, 2 * 2 * GiB)
    assert ev.demand(stages, m=2) == max(4 * 10 * MiB + 3 * GiB, 4 * 2 * GiB)


def test_sweep_runs_set_m_e_at_the_default_fraction():
    p = ev.sweep_run("kmeans", 1.0, 2860)
    assert p.run_id == "kmeans-100pct-m8-me2860m" and p.evaluation and p.f_spark is None
    cfg = mr.config(p, mr.Machine("t", 16, 64 * GiB, 0.0, 0.0), 9325, {})
    assert cfg.M_e == 2860 * MiB
    # At the floor, user memory per task is the job's floor.
    user = (1 - ev.DEFAULT_F_SPARK) * (ev.floor_mib("kmeans") * MiB - 300 * MiB) / mr.C_E
    assert user >= profiling.user_memory_floor("kmeans") > user - MiB
    assert ev.floor_mib("sort") < ev.floor_mib("kmeans")


def test_sweep_bisects_toward_the_knee():
    entry = {"floor_mib": 2000, "generous_mib": 8000, "runs": [], "low_mib": None,
             "high_mib": 8000, "done": None, "reference_s": 100.0}
    assert ev.next_memory(entry) == 2000
    ev.record_result(entry, 2000, None)  # failed: too slow
    assert ev.next_memory(entry) == 4000  # the geometric mean
    ev.record_result(entry, 4000, 104.0)  # within 5%
    assert entry["high_mib"] == 4000 and ev.next_memory(entry) == 2828
    ev.record_result(entry, 2828, 120.0)
    assert entry["low_mib"] == 2828
    ev.record_result(entry, 3363, 101.0)
    ev.record_result(entry, 3084, 106.0)
    assert ev.next_memory(entry) is None and entry["done"] == "bisected 5 times"
    assert (entry["low_mib"], entry["high_mib"]) == (3084, 3363)
    low = {**entry, "runs": [], "low_mib": None, "high_mib": 8000, "done": None}
    ev.record_result(low, 2000, 99.0)
    assert ev.next_memory(low) is None and "at or below" in low["done"]


def test_sweep_step_reads_each_run_from_its_events(tmp_path):
    def events(run_id, seconds):
        folder = tmp_path / run_id / "events"
        folder.mkdir(parents=True)
        lines = [{"event": "app_start", "time": 1000}, {"event": "app_end",
                                                         "time": 1000 + seconds * 1000}]
        (folder / "app.jsonl").write_text("\n".join(json.dumps(e) for e in lines))

    entry = {"floor_mib": 2000, "generous_mib": 8000, "runs": [], "low_mib": None,
             "high_mib": 8000, "done": None, "reference_s": 100.0, "fraction": 1.0,
             "pending": {"run_id": "sort-100pct-m8-me2000m", "M_e_mib": 2000}}
    (tmp_path / "sweep.json").write_text(json.dumps({"sort": entry}))
    events("sort-100pct-m8-me2000m", 130.0)
    assert ev.app_seconds(tmp_path, "sort-100pct-m8-me2000m") == 130.0
    done = [RunRecord("sort-100pct-m8-me2000m", "sort", "B", "l", ("h",), "partitioned", (),
                      0.0, 1.0, 0, "")]
    nxt = ev.sweep_step(mr.Progress(tmp_path, done, 1e13, {}, {}, 5.0))
    assert [p.run_id for p in nxt] == ["sort-100pct-m8-me4000m"]
    state = json.loads((tmp_path / "sweep.json").read_text())["sort"]
    assert state["low_mib"] == 2000 and state["runs"][0]["seconds"] == 130.0


def test_evaluation_retries_leave_failed_sweep_runs_alone(tmp_path):
    sweep, regime = ev.sweep_run("sort", 1.0, 1890), ev.planned("sort", 0.4, 8, True, rho=3.0)
    regime.f_spark = 0.04

    def record(p):
        return RunRecord(p.run_id, p.job, "B", "lease", ("h",), "partitioned", (), 0.0, 1.0,
                         1, "")

    mr.save(tmp_path, [sweep, regime], [record(sweep), record(regime)], {"generous_mib": 9325})
    assert [p.run_id for p in ev.retryable(tmp_path)] == [regime.run_id]


def test_regime_retries_move_past_the_default_fraction_to_a_larger_heap():
    p = ev.planned("kmeans", 1.0, 8, True, rho=1.5, heap_mib=4096, M_e_mib=4096, f_spark=0.62)
    moved = ev.larger_heap(p, 9325)
    assert moved.heap_mib == 6144 and moved.run_id == "kmeans-100pct-m8-rho1.5-h6g"
    assert moved.f_spark * (6144 - 300) == pytest.approx(0.62 * (4096 - 300), rel=1e-3)
    assert ev.larger_heap(replace(p, f_spark=0.5), 9325) == replace(p, f_spark=0.5)


# Scoring the test splits (experiments/evaluate_splits.py).

import evaluate_splits as es  # noqa: E402


def _split_runs():
    ids = ["l-kmeans-1pct-m2-gen", "l-kmeans-2pct-m1-rho2-h4g", "l-kmeans-100pct-m8-gen",
           "e-kmeans-2pct-m4-gen", "e-kmeans-40pct-m8-gen", "e-kmeans-40pct-m8-rho3-h4g",
           "e-kmeans-100pct-m8-me2860m", "e-kmeans-100pct-m8-me6000m"]
    runs = es.describe(pd.DataFrame({"run_id": ids}))
    runs["job_id"] = "kmeans"
    runs["source"] = ["profiling"] * 3 + ["evaluation"] * 5
    runs["phase"] = ["B", "A2", "B", "B", "B", "B", "B", "B"]
    runs["start_time"] = 2e9
    runs["rho_max"] = [0.2, 2.0, 0.6, 0.2, 0.3, 2.9, 1.4, 0.5]
    runs["spilled"] = [False, True, True, False, False, True, True, False]
    runs["crossed"] = (runs["rho_max"] >= 1) | runs["spilled"]
    return runs


def test_run_ids_say_what_each_test_run_is():
    runs = _split_runs()
    assert list(runs["kind"]) == ["gen", "rho", "gen", "gen", "gen", "rho", "me", "me"]
    assert list(runs["fraction"])[:3] == [0.01, 0.02, 1.0]


def test_splits_train_and_test_as_their_claims_need():
    parts = es.splits(_split_runs())
    ids = {name: (set(train["run_id"]), set(test["run_id"]))
           for name, (train, test) in parts.items()}
    assert ids["interpolation"][1] == {"e-kmeans-2pct-m4-gen"}
    assert len(ids["interpolation"][0]) == 3  # every profiling run
    assert ids["size"] == ({"l-kmeans-1pct-m2-gen", "l-kmeans-2pct-m1-rho2-h4g"},
                           {"e-kmeans-40pct-m8-gen"})
    # Regime: the spilling full-size profiling run is out of training, step 2 stays in;
    # the test runs crossed rho = 1 at large input, whatever their kind.
    assert ids["regime"][0] == {"l-kmeans-1pct-m2-gen", "l-kmeans-2pct-m1-rho2-h4g"}
    assert ids["regime"][1] == {"e-kmeans-40pct-m8-rho3-h4g", "e-kmeans-100pct-m8-me2860m"}


def test_run_pressure_counts_concurrent_tasks_over_the_pool():
    runs = pd.DataFrame({"run_id": ["a"], "m": [8], "e": [4], "c_e": [4],
                         "M_e": [300 * MiB + 10 * GiB], "f_spark": [float("nan")]})
    stages = pd.DataFrame({"run_id": ["a", "a"], "n": [64, 400],
                           "W_p95": [2 * GiB, 0.0], "C": [0.0, 3 * GiB]})
    # 64 tasks run 2 per executor: 4 GiB of demand over a 6 GiB pool.
    assert es.run_pressure(runs, stages).iloc[0] == pytest.approx(4 / 6)


def test_a_shrunk_run_is_measured_against_its_generous_demand():
    runs = pd.DataFrame({"run_id": ["g", "s"], "job_id": ["logreg"] * 2, "fraction": [0.4] * 2,
                         "kind": ["gen", "rho"], "m": [8, 8], "e": [4, 4], "c_e": [4, 4],
                         "M_e": [300 * MiB + 10 * GiB, 300 * MiB + 4 * GiB],
                         "f_spark": [float("nan"), 0.25]})
    # Under its 1 GiB pool the shrunk run recorded only the 1 GiB of cache that fit.
    stages = pd.DataFrame({"run_id": ["g", "s"], "n": [400, 400], "W_p95": [0.0, 0.0],
                           "C": [3 * GiB, 1 * GiB]})
    rho = es.run_pressure(runs, stages)
    assert rho.iloc[0] == pytest.approx(0.5) and rho.iloc[1] == pytest.approx(3.0)


def test_sweep_truth_reads_the_bracket(tmp_path):
    entry = {"fraction": 1.0, "reference_s": 90.0, "low_mib": 3000, "high_mib": 6000,
             "done": "bisected 5 times", "runs": [{"M_e_mib": 3000, "seconds": 200.0}]}
    (tmp_path / "sweep.json").write_text(json.dumps({"kmeans": entry, "pagerank": {
        "fraction": None, "runs": []}}))
    truth = es.sweep_truth([tmp_path])
    assert list(truth["job_id"]) == ["kmeans"]
    assert truth["knee_mib"].iloc[0] == pytest.approx((3000 * 6000) ** 0.5)
    assert not truth["censored"].iloc[0]


def test_anchor_carries_the_nearest_calm_residual():
    import math
    model = es.Tcpp.__new__(es.Tcpp)
    model.anchors = pd.DataFrame({"job_id": ["sort"] * 3 + ["kmeans"], "m": [8, 8, 4, 8],
                                  "s": [25.0, 100.0, 100.0, 100.0], "p_k": [1.0] * 4,
                                  "log_residual": [math.log(v) for v in (1.2, 1.1, 0.5, 2.0)]})
    query = {"job_id": "sort", "m": 8, "s": 60.0, "p_k": 1.0}
    # Same job and machines, closest in log s: 100 (log 1.67 away) over 25 (log 2.4).
    assert model.anchor_factor(query) == pytest.approx(1.1)
    assert model.anchor_factor({**query, "m": 2}) == 1.0  # no calm run to anchor on
    assert model.anchor_factor({**query, "p_k": 2.0}) == 1.0  # other job parameters
    model.anchors = None
    assert model.anchor_factor(query) == 1.0


# External data for the baselines (experiments/external.py).

import hashlib  # noqa: E402
import io  # noqa: E402

import external  # noqa: E402

C3O_SAMPLE = (b"instance_count\tmachine_type\tslots\tmemory\tdata_size_MB\tfeatures\tk\t"
              b"gross_runtime\n2\tm4.2xlarge\t16\t64000\t8000\t5\t3\t1126\n")


def opener_for(payload):
    def opener(request):
        assert request.headers.get("User-agent") == "tcpp-fetch"  # no personal details
        return io.BytesIO(payload)
    return opener


def test_fetch_keeps_only_files_with_the_pinned_hash(tmp_path):
    good = external.Source("o/r", "c", "kmeans.tsv", hashlib.sha256(C3O_SAMPLE).hexdigest(),
                           "none")
    [path] = external.fetch(tmp_path, [good], opener_for(C3O_SAMPLE))
    assert path.read_bytes() == C3O_SAMPLE and external.verified(good, tmp_path)
    external.fetch(tmp_path, [good], opener=None)  # already there: nothing downloaded
    bad = external.Source("o/r", "c", "sort.tsv", "0" * 64, "none")
    with pytest.raises(ValueError, match="pinned"):
        external.fetch(tmp_path, [bad], opener_for(b"altered"))
    assert not list((tmp_path / "o" / "r").glob("sort.tsv*"))


def test_c3o_runs_take_the_runs_table_columns(tmp_path, monkeypatch):
    source = external.Source(external.C3O[0], "c", "kmeans.tsv",
                             hashlib.sha256(C3O_SAMPLE).hexdigest(), "none")
    monkeypatch.setattr(external, "SOURCES", (source,))
    with pytest.raises(FileNotFoundError, match="fetch"):
        external.c3o_runs("kmeans", tmp_path)
    external.fetch(tmp_path, [source], opener_for(C3O_SAMPLE))
    run = external.c3o_runs("kmeans", tmp_path).iloc[0]
    assert run["m"] == 2 and run["c_h"] == 8 and run["R_h"] == 32e9  # totals per node
    assert run["s"] == 8e9 and run["T"] == 1126 and run["p_k"] == 3 and run["p_features"] == 5
    assert run["source"] == "historical" and run["job_id"] == "c3o_kmeans"
    assert len(external.c3o_corpus(tmp_path)) == 1  # every pinned C3O job: one here
