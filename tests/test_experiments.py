"""The lease scripts' planning, data generation and sizing, without a lease."""

import json
import subprocess
import sys
from pathlib import Path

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


# The 8-node smoke batch (experiments/smoke.py).

import smoke  # noqa: E402

from tscm.design.chameleon import RunRecord  # noqa: E402
from tscm.model import GiB  # noqa: E402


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
