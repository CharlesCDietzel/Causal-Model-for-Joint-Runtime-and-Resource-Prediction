"""The lease scripts' planning, data generation and sizing, without a lease."""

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
    s, file_bytes = mr.input_size(mr.planned_from(entry), mr.as_sizes(347923857))
    assert file_bytes == 347923857 and s == 8 * 347923857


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
    sizes = {"tpcds": {"scales": {"2": {"q25": {"bytes": 667e6, "largest": 346e6}}}}}
    assert mr.input_size(p, sizes) == (667e6, 346e6)
    assert mr.input_size(p, {})[0] == 2 * mr.TPCDS_SCALE_BYTES
    graph = mr.Planned("pagerank", 0.01, 1)
    assert mr.input_size(graph, {}) == (4 * mr.GRAPH_PART_BYTES, mr.GRAPH_PART_BYTES)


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
