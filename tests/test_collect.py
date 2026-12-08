from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tcpp.collect import data_profile, gpu_metrics, signatures, spec, store
from tcpp.model import Config, GiB, MiB
from tcpp.simulate import DEFAULT_MACHINE

FIXTURES = Path(__file__).parent / "fixtures"
REAL_RUNS = ("spark_events_2000000.jsonl", "spark_events_4000000.jsonl")


def config(s=1e8):
    return Config(s=s, m=1, machine=DEFAULT_MACHINE, M_e=2 * GiB, e=1, c_e=4, shuffle_partitions=8)


def ingest(name):
    return store.ingest_listener(store.read_events(FIXTURES / name), config(), name, "real", "sql")


@pytest.fixture(scope="module")
def real():
    return [ingest(name) for name in REAL_RUNS]


# Real listener output, captured from Spark 3.5.1 on two input sizes.


def test_real_runs_have_identical_signatures_across_input_sizes(real):
    # Regression: plans of cached data contain a JVM identity hash that changes every run,
    # which gave each run its own signatures.
    first, second = (set(tables[1]["stage_signature"]) for tables in real)
    assert first == second


def test_real_plans_normalize_equal_across_runs():
    plans = [
        [e["physical_plan"] for e in store.read_events(FIXTURES / name) if e["event"] == "sql"]
        for name in REAL_RUNS
    ]
    assert len(plans[0]) == len(plans[1]) > 0
    for a, b in zip(*plans, strict=True):
        assert signatures.normalize_plan(a) == signatures.normalize_plan(b)


def test_real_events_fill_the_tables(real):
    runs, stages, tasks = real[0]
    assert len(stages) > 10 and len(tasks) > len(stages)
    assert (stages["T_k"] > 0).all() and (runs["T"] > 0).all() and (runs["M_peak"] > 0).all()
    assert (stages["C"] > 0).any() and stages["reads_cache"].any()
    assert (stages["V_shuffle_read"] > 0).any()


def test_shuffle_reads_count_as_stage_input(real):
    _, stages, _ = real[0]
    shuffle = stages[stages["V_shuffle_read"] > 0]
    assert (shuffle["V_in"] == shuffle["V_read"] + shuffle["V_shuffle_read"]).all()


def test_repeated_real_stages_get_iteration_indices(real):
    _, stages, _ = real[0]
    assert stages["iteration"].max() >= 1
    keys = stages[["stage_signature", "iteration"]].drop_duplicates()
    assert len(keys) == len(stages)


def test_real_parents_are_signatures_of_earlier_stages(real):
    _, stages, _ = real[0]
    known = set(stages["stage_signature"])
    linked = [p for parents in stages["parent_signatures"] for p in parents]
    assert linked and set(linked) <= known


def minimal_events(failed=False):
    stage = {"event": "stage", "stage_id": 0, "attempt": 0, "num_tasks": 1, "parent_ids": [],
             "rdd_scopes": ["Scan"], "rdd_types": ["R"], "call_site": "c", "reads_cache": False,
             "submission_time": 1000, "completion_time": 3000, "failed": failed,
             "storage_memory_max": 0, "executor_peak_memory": 5}
    task = {"event": "task", "stage_id": 0, "stage_attempt": 0, "task_id": 1, "successful": True,
            "executor_run_time_ms": 1500, "executor_cpu_time_ns": int(1e9), "jvm_gc_time_ms": 150,
            "peak_execution_memory": 7, "memory_bytes_spilled": 0, "disk_bytes_spilled": 0,
            "input_bytes": 100, "output_bytes": 0, "shuffle_write_bytes": 0,
            "shuffle_local_bytes": 0, "shuffle_remote_bytes": 0}
    return [
        {"event": "app_start", "time": 0}, task, stage, {"event": "app_end", "time": 5000},
    ]


def test_result_and_shuffle_map_stages_get_different_signatures():
    # A sort's range-partitioner sample (a job's result stage) and its map stage share
    # scopes and plan; only the stage kind tells them apart.
    def stage(stage_id, start):
        return {**minimal_events()[2], "stage_id": stage_id, "submission_time": start,
                "completion_time": start + 1000}
    events = [
        {"event": "app_start", "time": 0},
        {"event": "job", "job_id": 0, "stage_ids": [0], "sql_execution_id": None},
        stage(0, 1000),
        {"event": "job", "job_id": 1, "stage_ids": [1, 2], "sql_execution_id": None},
        stage(1, 3000), stage(2, 5000),
        {"event": "app_end", "time": 9000},
    ]
    _, stages, _ = store.ingest_listener(events, config(), "r", "j", "f")
    sample, scan, final = stages["stage_signature"]
    assert sample == final != scan
    assert stages["iteration"].tolist() == [0, 0, 1]


def test_listener_task_times_give_hosts_and_measured_waits():
    # Spark 3.5.1 in local-cluster mode (two executors), joining two parts: the join's
    # scans are submitted together, and the second waits for the first's slots.
    events = store.read_events(FIXTURES / "join_local_cluster.jsonl")
    cfg = Config(s=1e7, m=1, machine=DEFAULT_MACHINE, M_e=GiB, e=2, c_e=2, shuffle_partitions=8)
    runs, stages, tasks = store.ingest_listener(events, cfg, "r", "join", "sql")
    assert runs["hosts"].iloc[0] == 1 and runs["executors_lost"].iloc[0] == 0
    assert tasks["launch_time"].notna().all() and tasks["host"].notna().all()
    assert (tasks["finish_time"] >= tasks["launch_time"]).all()
    waited = stages[stages["wait"] > 0]
    assert len(waited) == 1 and 0 < waited["wait"].iloc[0] < waited["T_k"].iloc[0]


def test_iterations_that_cache_from_the_last_share_signatures():
    # jobs/pagerank.py, 3 iterations, local-cluster mode: each iteration caches its ranks
    # from the last one's, so the plan prints every earlier iteration unless the lineage
    # of a cache read inside a cache is cut.
    events = store.read_events(FIXTURES / "pagerank_local_cluster.jsonl")
    plans = [e["physical_plan"] for e in events if e["event"] == "sql"]
    assert len(plans[-2]) > len(plans[1])  # the raw plans grow
    cfg = Config(s=1e7, m=1, machine=DEFAULT_MACHINE, M_e=GiB, e=2, c_e=4,
                 shuffle_partitions=16)
    _, stages, _ = store.ingest_listener(events, cfg, "r", "pagerank", "graph")
    executions = stages.groupby("stage_signature").size()
    assert sorted(executions[executions > 1].tolist()) == [3, 3, 3]
    repeated = stages[stages["stage_signature"].isin(executions[executions > 1].index)]
    assert (repeated.groupby("stage_signature")["iteration"].apply(sorted)
            .map(lambda i: i == [0, 1, 2]).all())


def test_sql_stages_are_typed_by_the_operators_in_their_codegen_regions():
    # Spark names a SQL stage's RDDs after codegen regions ("WholeStageCodegen (5)"), not
    # the joins and sorts inside them; the formatted plan says which region holds which.
    events = store.read_events(FIXTURES / "join_local_cluster.jsonl")
    cfg = Config(s=1e7, m=1, machine=DEFAULT_MACHINE, M_e=GiB, e=2, c_e=2, shuffle_partitions=8)
    _, stages, _ = store.ingest_listener(events, cfg, "r", "join", "sql")
    assert sorted(stages["stage_type"]) == ["join", "other", "shuffle_map", "shuffle_map"]


def test_reused_codegen_ids_resolve_to_the_region_whose_inputs_the_stage_read():
    # PageRank's first job builds the links (edges scanned, joined with out-degrees) inside
    # the ranks' cache; region id 1 names a filter over the edge scan there, and a partial
    # count over a cache read in the main plan. The edge-scan stage reads no cache.
    events = store.read_events(FIXTURES / "pagerank_local_cluster.jsonl")
    cfg = Config(s=1e7, m=1, machine=DEFAULT_MACHINE, M_e=GiB, e=2, c_e=4,
                 shuffle_partitions=16)
    _, stages, _ = store.ingest_listener(events, cfg, "r", "pagerank", "graph")
    first = stages[stages["iteration"] == 0].reset_index(drop=True)  # 1-2 start together
    assert sorted(first["stage_type"].iloc[1:4]) == ["aggregation", "join", "shuffle_map"]
    repeated = stages[stages["iteration"] == 2]
    assert sorted(repeated["stage_type"]) == ["aggregation", "aggregation", "join"]
    plan = "\n".join([
        "== Physical Plan ==",
        "* HashAggregate (4)",
        "+- InMemoryTableScan (1)",
        "      +- InMemoryRelation (2)",
        "            +- * Filter (5)",
        "               +- Scan parquet  (3)",
        "",
        "(1) InMemoryTableScan",
        "(2) InMemoryRelation",
        "(3) Scan parquet ",
        "(4) HashAggregate [codegen id : 1]",
        "(5) Filter [codegen id : 1]",
        "",
    ])
    scan_stage = ["Exchange", "Scan parquet ", "WholeStageCodegen (1)"]
    cache_stage = ["Exchange", "InMemoryTableScan", "WholeStageCodegen (1)"]
    assert signatures.stage_operators(scan_stage, plan) == ["Exchange", "Scan parquet ", "Filter"]
    assert signatures.classify_stage(cache_stage, plan) == "aggregation"
    assert signatures.classify_stage(scan_stage, plan) == "shuffle_map"
    assert signatures.classify_stage(scan_stage) == "shuffle_map"  # no plan: scopes alone


def test_scan_stages_name_the_table_whose_files_they_read():
    # The self-join's two scans read one table; PageRank's edge scans read the graph and
    # its iterations read caches, which are no table.
    events = store.read_events(FIXTURES / "join_local_cluster.jsonl")
    cfg = Config(s=1e7, m=1, machine=DEFAULT_MACHINE, M_e=GiB, e=2, c_e=2, shuffle_partitions=8)
    _, stages, _ = store.ingest_listener(events, cfg, "r", "join", "sql")
    assert stages["scan_table"].tolist().count("data") == 2
    events = store.read_events(FIXTURES / "pagerank_local_cluster.jsonl")
    cfg = cfg.with_(c_e=4, shuffle_partitions=16)
    _, stages, _ = store.ingest_listener(events, cfg, "r", "pagerank", "graph")
    assert set(stages["scan_table"].dropna()) == {"graph"}
    assert stages.loc[stages["iteration"] == 2, "scan_table"].isna().all()


def test_each_scan_maps_to_its_own_table():
    # Two tables, scanned in two stages, one of them listing several files the way Spark
    # abbreviates them.
    plan = "\n".join([
        "== Physical Plan ==",
        "* SortMergeJoin Inner (7)",
        ":- Exchange (3)",
        ":  +- * Filter (2)",
        ":     +- Scan parquet  (1)",
        "+- Exchange (6)",
        "   +- * Filter (5)",
        "      +- Scan parquet  (4)",
        "",
        "(1) Scan parquet ",
        "Location: InMemoryFileIndex [file:/d/sf8/store_sales/part-00000.parquet, ... 31 entries]",
        "(2) Filter [codegen id : 1]",
        "(3) Exchange",
        "(4) Scan parquet ",
        "Location: InMemoryFileIndex [file:/d/sf8/date_dim/part-00000.parquet]",
        "(5) Filter [codegen id : 2]",
        "(6) Exchange",
        "(7) SortMergeJoin [codegen id : 3]",
        "",
    ])
    assert signatures.scan_table(["Exchange", "Scan parquet ", "WholeStageCodegen (1)"],
                                 plan) == "store_sales"
    assert signatures.scan_table(["Exchange", "WholeStageCodegen (2)", "Scan parquet "],
                                 plan) == "date_dim"
    assert signatures.scan_table(["WholeStageCodegen (3)"], plan) is None  # reads shuffles
    assert signatures.scan_table(["Scan parquet "]) is None  # no plan


def test_runs_keep_their_tables_through_the_store():
    cfg = config().with_(inputs={"store_sales": (3e8, 20), "date_dim": (2e6, 1)})
    row = store.run_row(cfg, "r", "j", "f")
    assert store.config_from_row(row).inputs == cfg.inputs
    assert store.config_from_row({**row, "inputs": np.nan}).inputs == {}  # older rows


def test_memory_is_sampled_per_executor_and_the_driver_kept_apart():
    # jobs/sort.py on two local-cluster executors, heartbeats every second.
    events = store.read_events(FIXTURES / "memory_local_cluster.jsonl")
    cfg = Config(s=1e7, m=1, machine=DEFAULT_MACHINE, M_e=GiB, e=2, c_e=4, shuffle_partitions=16)
    runs, _, _ = store.ingest_listener(events, cfg, "r", "sort", "simple")
    memory = store.memory_rows(events, "r")
    assert set(memory["executor_id"]) == {"0", "1", "driver"}
    executors = memory[memory["executor_id"] != "driver"]
    assert (executors["host"] != "").all() and memory["time"].is_monotonic_increasing
    assert (memory["used"] >= memory[["heap", "rss"]].max(axis=1)).all()
    peaks = {e["executor_id"]: e["memory"] for e in events if e["event"] == "executor_peak"}
    run = runs.iloc[0]
    assert run["M_total"] == peaks["0"] + peaks["1"] and run["M_driver"] == peaks["driver"]
    # The driver peaked above every executor; M_peak, a stage peak, is an executor's.
    assert run["M_driver"] > run["M_peak"] == max(peaks["0"], peaks["1"])
    assert store.memory_rows(store.read_events(FIXTURES / REAL_RUNS[0]), "r").empty


def test_ml_uids_do_not_split_signatures():
    names = ["MapPartitionsRDD", "LogisticRegression_4bfde0df7e08: training blocks"]
    other_run = ["MapPartitionsRDD", "LogisticRegression_0153aa1d8d00: training blocks"]
    scopes = ["treeAggregate", "mapPartitions"]
    assert (signatures.stage_signature(scopes, names)
            == signatures.stage_signature(scopes, other_run))


def test_cutting_nested_caches_keeps_their_columns_and_one_level_plans():
    plan = "\n".join([
        "== Physical Plan ==",
        "* HashAggregate (5)",
        "+- InMemoryTableScan (1)",
        "      +- InMemoryRelation (2)",
        "            +- InMemoryTableScan (3)",
        "                  +- InMemoryRelation (4)",
        "                        +- Scan parquet  (6)",
        "",
        "(1) InMemoryTableScan",
        "Output [1]: [rank#2]",
        "",
        "(4) InMemoryRelation",
        "Arguments: [id#1L, rank#2], CachedRDDBuilder(x,StorageLevel(disk),*(1) Project [id#1L]",
        "+- Scan parquet [id#1L]",
        "",
        "(6) Scan parquet ",
        "Output [1]: [id#1L]",
        "",
    ])
    cut = signatures._cut_nested_caches(plan)
    assert "Scan parquet" not in cut and "(6)" not in cut and "CachedRDDBuilder" not in cut
    assert "Arguments: [id#1L, rank#2]" in cut and "InMemoryRelation (4)" in cut
    one_level = plan.replace("InMemoryTableScan (3)", "Filter (3)").replace(
        "InMemoryRelation (4)", "Project (4)").replace("(4) InMemoryRelation", "(4) Project")
    assert signatures._cut_nested_caches(one_level) == one_level


def test_slot_wait_counts_earlier_tasks_inside_the_window():
    def stage(stage_id, start, end):
        return {"stage_id": stage_id, "attempt": 0, "submission_time": start,
                "completion_time": end}
    tasks = {(0, 0): [{"launch_time": 0, "finish_time": 4000}] * 2,
             (1, 0): [{"launch_time": 4000, "finish_time": 6000}] * 2}
    waits = store.slot_waits([stage(0, 0, 4000), stage(1, 0, 6000)], tasks, slots=2)
    assert waits == {0: 0.0, 1: 4.0}
    old = {(0, 0): [{}], (1, 0): [{}]}  # listener output without launch times
    assert np.isnan(store.slot_waits([stage(0, 0, 4000), stage(1, 0, 6000)], old, 2)[1])


def test_failed_attempts_are_dropped():
    _, stages, _ = store.ingest_listener(minimal_events(failed=True), config(), "r", "j", "f")
    assert stages.empty


def test_gc_fraction_is_a_ratio_of_sums():
    runs, stages, tasks = store.ingest_listener(minimal_events(), config(), "r", "j", "f")
    assert stages["g"].iloc[0] == pytest.approx(0.1)
    assert stages["T_k"].iloc[0] == pytest.approx(2.0)
    assert runs["T"].iloc[0] == pytest.approx(5.0)
    assert tasks["duration"].iloc[0] == pytest.approx(1.5)


# Signatures.


def test_normalization_drops_what_changes_between_runs():
    a = "Range (0, 2000000, step=1) #12L [plan_id=24] Foo@165391b6 'x' /data/points-200"
    b = "Range (0, 4000000, step=1) #98L [plan_id=91] Foo@898aa19 'y' /data/points-400"
    assert signatures.normalize_plan(a) == signatures.normalize_plan(b)


def test_normalization_keeps_operators_and_key_expressions():
    a = signatures.normalize_plan("HashAggregate(keys=[user#1])")
    b = signatures.normalize_plan("HashAggregate(keys=[item#1])")
    assert a != b


def test_rdd_signature_uses_scopes_and_normalized_lineage():
    # The RDD of a Dataset is named with its plan, ids and file counts included.
    named = "*(1) Project [f0#{0}] InMemoryFileIndex({1} paths)[file:/data/part-0000{1}]"
    a = signatures.stage_signature(["map"], ["MapPartitionsRDD", named.format(12, 8)])
    b = signatures.stage_signature(["map"], ["MapPartitionsRDD", named.format(97, 2)])
    c = signatures.stage_signature(["reduce"], ["MapPartitionsRDD", named.format(12, 8)])
    d = signatures.stage_signature(["map"], ["ShuffledRDD", named.format(12, 8)])
    assert a == b
    assert len({a, c, d}) == 3


def test_stages_of_one_plan_are_separated_by_their_operators():
    a = signatures.stage_signature(["Exchange"], sql_plan="plan")
    b = signatures.stage_signature(["HashAggregate"], sql_plan="plan")
    assert a != b


def test_iterations_are_assigned_in_submission_order():
    result = signatures.assign_iterations([(5, "x"), (6, "y"), (7, "x"), (8, "x")])
    assert result[5] == ("x", 0) and result[7] == ("x", 1) and result[8] == ("x", 2)
    assert result[6] == ("y", 0)


@pytest.mark.parametrize("scopes, expected", [
    (["BroadcastHashJoin"], "join"), (["HashAggregate"], "aggregation"),
    (["Exchange"], "shuffle_map"), (["Scan parquet"], "scan"), (["mapPartitions"], "other"),
])
def test_stage_classification(scopes, expected):
    assert signatures.classify_stage(scopes) == expected


# Store.


def test_store_round_trip_and_job_filter(tmp_path):
    table = store.Store(tmp_path)
    for job in ("a", "b"):
        runs, stages, tasks = store.ingest_listener(minimal_events(), config(), job, job, "f")
        table.append("runs", runs)
        table.append("stages", stages)
        table.append("tasks", tasks)
    assert len(table.load("runs")) == 2
    assert table.load("stages", "a")["run_id"].tolist() == ["a"]
    assert table.load("stages", "a")["parent_signatures"].iloc[0].tolist() == []


def test_store_rejects_missing_columns(tmp_path):
    with pytest.raises(ValueError, match="missing columns"):
        store.Store(tmp_path).append("runs", pd.DataFrame({"run_id": ["x"]}))


def test_loading_an_empty_store_gives_the_schema(tmp_path):
    assert list(store.Store(tmp_path).load("tasks").columns) == list(store.TASK_COLUMNS)


def test_config_round_trips_through_a_run_row():
    cfg = Config(s=5e9, m=4, machine=DEFAULT_MACHINE, M_e=8 * GiB, e=2, c_e=3,
                 p={"k": 4.0}, d={"skew": 0.2}, shuffle_partitions=64, L_node=1.0)
    assert store.config_from_row(store.run_row(cfg, "r", "j", "f")) == cfg


# Job specification.


DESIGN_EXAMPLE = """
job: kmeans
family: iterative_ml
framework: spark
entry: jobs/kmeans.py
params:
  k: {type: int, profile: [4, 8]}
  max_iter: {type: int, profile: [10]}
data:
  path: data/points/
  features: [record_count, mean_record_size, sparsity]
profile:
  input_fractions: [0.005, 0.01, 0.02, 0.04, 0.08]
  machines: [2, 4, 8, 16]
"""


def test_the_design_example_parses(tmp_path):
    path = tmp_path / "kmeans.yaml"
    path.write_text(DESIGN_EXAMPLE)
    parsed = spec.load_spec(path)
    assert parsed.job == "kmeans" and parsed.machines == (2, 4, 8, 16)
    assert parsed.params[0] == spec.ParamSpec("k", "int", (4, 8))


@pytest.mark.parametrize("change, message", [
    ({"framework": "flink"}, "framework"),
    ({"params": {"k": {"type": "int", "profile": ["four"]}}}, "not int"),
    ({"params": {"k": {"type": "int", "profile": [True]}}}, "not int"),
    ({"params": {"k": {"type": "complex"}}}, "type must be"),
    ({"data": {"features": []}}, "data.path"),
    ({"data": {"path": "x", "features": ["vibes"]}}, "unknown data feature"),
    ({"profile": {"input_fractions": [1.5], "machines": [2]}}, r"\(0, 1\]"),
    ({"profile": {"input_fractions": [0.1], "machines": [0]}}, "positive integers"),
])
def test_bad_specs_are_rejected(change, message):
    import yaml

    raw = {**yaml.safe_load(DESIGN_EXAMPLE), **change}
    with pytest.raises(spec.SpecError, match=message):
        spec.parse_spec(raw)


def test_all_spec_problems_are_listed_together():
    with pytest.raises(spec.SpecError) as caught:
        spec.parse_spec({"framework": "flink"})
    message = str(caught.value)
    assert "missing required key 'job'" in message and "framework must" in message


# Data characteristics.


def test_hyperloglog_is_accurate_at_both_ranges():
    for count in (500, 200_000):
        estimate = data_profile.hyperloglog(pd.Series(np.arange(count)))
        assert estimate == pytest.approx(count, rel=0.03)


def test_top_key_share_detects_skew():
    uniform = pd.Series(np.arange(1000))
    assert data_profile.top_key_share(uniform) == pytest.approx(0.01)
    skewed = pd.Series([0] * 900 + list(range(1, 101)))
    assert data_profile.top_key_share(skewed) > 0.89


def test_profile_frame_scales_record_count_by_the_sample_rate():
    frame = pd.DataFrame({"key": [1, 1, 2, 3], "x": [0.0, 1.0, 0.0, 2.0]})
    features = data_profile.profile_frame(frame, "key", sample_rate=0.001, size_bytes=4000.0)
    assert features["record_count"] == 4000.0
    assert features["mean_record_size"] == 1.0


def test_profile_parquet_samples_without_loading_everything(tmp_path):
    frame = pd.DataFrame({"key": np.arange(20_000) % 100, "x": np.ones(20_000)})
    frame.to_parquet(tmp_path / "part.parquet")
    features = data_profile.profile_parquet(tmp_path, "key", sample_rate=0.1)
    assert features["record_count"] == 20_000.0
    assert features["distinct_keys"] == pytest.approx(100, rel=0.05)


def test_empty_sample_does_not_crash():
    assert data_profile.profile_frame(pd.DataFrame({"k": []}), "k")["record_count"] == 0.0


# GPU telemetry.


def test_gpu_sample_parsers():
    assert gpu_metrics.parse_nvidia_smi("0, 1024, 87").memory_mib == 1024.0
    assert gpu_metrics.parse_nvidia_smi("index, memory.used, util") is None
    assert gpu_metrics.parse_dcgm("GPU 1  2048  55  0.1  1  2  3").gpu == 1
    assert gpu_metrics.parse_dcgm("#Entity FB_USED") is None
    assert gpu_metrics.parse_dcgm("ID") is None


# Rows as `dcgmi dmon -e 252,203,1002,1009,1010,1011,1012` printed them on a 4x V100 node.
DCGM_TRACE = """\
#Entity   252     203     1002     1009         1010         1011           1012
ID
GPU 0     4047    99      0.902    279401000    120000000    23900000000    23800000000
GPU 1     4100    98      0.910    271100000    118000000    23900000000    23900000000
GPU 2     3000    40      N/A      293700000    110000000    N/A            N/A
GPU 3     12000   99      0.900    279800000    125000000    23900000000    23900000000
"""


def test_dcgm_rows_keep_every_rate():
    sample = gpu_metrics.parse_dcgm(DCGM_TRACE.splitlines()[2])
    assert (sample.gpu, sample.memory_mib, sample.utilization) == (0, 4047.0, 99.0)
    assert sample.sm_active == pytest.approx(0.902)
    assert (sample.pcie_tx, sample.pcie_rx) == (279401000.0, 120000000.0)
    assert (sample.nvlink_tx, sample.nvlink_rx) == (23.9e9, 23.8e9)


def test_dcgm_not_available_fields_become_none():
    sample = gpu_metrics.parse_dcgm(DCGM_TRACE.splitlines()[4])
    assert sample.sm_active is None and sample.nvlink_tx is None
    assert sample.pcie_tx == 293700000.0


def test_sampler_counts_only_the_jobs_gpus(tmp_path):
    trace = tmp_path / "dcgm.txt"
    trace.write_text(DCGM_TRACE)
    everything = gpu_metrics.GpuSampler(trace)
    job = gpu_metrics.GpuSampler(trace, devices=[0, 1])
    assert everything.peak_memory_bytes() == 12000 * MiB  # GPU 3 belongs to another run
    assert job.peak_memory_bytes() == 4100 * MiB
    assert len(job.samples()) == 2
    peaks = job.peaks()
    assert peaks["nvlink_rx"] == 23.9e9 and peaks["pcie_tx"] == 279401000.0
    assert peaks["sm_active"] == pytest.approx(0.910)


def test_nvidia_smi_peaks_have_no_rates(tmp_path):
    trace = tmp_path / "smi.txt"
    trace.write_text("0, 1024, 87\n1, 2048, 10\n")
    assert gpu_metrics.GpuSampler(trace).peaks() == {"memory_mib": 2048.0, "utilization": 87.0}


def test_communication_is_split_from_backward():
    synced = {"forward_backward": 0.025}
    compute_only = {"forward_backward": 0.017}
    terms = gpu_metrics.communication_terms(synced, compute_only, allreduce=0.020)
    assert terms["compute"] == 0.017
    assert terms["communication_exposed"] == pytest.approx(0.008)
    assert terms["omega"] == pytest.approx(0.6)


def test_ddp_overhead_is_not_counted_as_communication():
    # Timings from 4x V100: no_sync is 2.8 ms faster even on one GPU, where nothing is sent.
    one = gpu_metrics.communication_terms({"forward_backward": 0.01692},
                                          {"forward_backward": 0.01413}, allreduce=0.0)
    overhead = one["communication_exposed"]
    two = gpu_metrics.communication_terms({"forward_backward": 0.02502},
                                          {"forward_backward": 0.01416}, allreduce=0.0133,
                                          ddp_overhead=overhead)
    assert two["communication_exposed"] == pytest.approx(0.00807, abs=1e-5)
    assert two["omega"] == pytest.approx(1 - 0.00807 / 0.0133, abs=1e-3)


def test_overlap_share_stays_in_range():
    faster = gpu_metrics.communication_terms({"forward_backward": 0.016},
                                             {"forward_backward": 0.017}, allreduce=0.02)
    assert faster["communication_exposed"] == 0.0 and faster["omega"] == 1.0
    longer = gpu_metrics.communication_terms({"forward_backward": 0.05},
                                             {"forward_backward": 0.01}, allreduce=0.02)
    assert longer["omega"] == 0.0
    single = gpu_metrics.communication_terms({"forward_backward": 0.01},
                                             {"forward_backward": 0.01}, allreduce=0.0)
    assert single["omega"] == 0.0


def test_step_recorder_discards_warmup():
    recorder = gpu_metrics.StepRecorder(warmup=2)
    for _ in range(5):
        with recorder.step() as step:
            with step.phase("data_loading"):
                pass
    assert len(recorder.records) == 3
    summary = recorder.summary()
    assert summary["T_step"] >= summary["data_loading"] >= 0.0


def test_sampler_prefers_dcgm_when_installed(monkeypatch):
    monkeypatch.setattr(gpu_metrics.shutil, "which", lambda name: "/usr/bin/dcgmi")
    assert gpu_metrics.sampler_command()[0] == "dcgmi"
    monkeypatch.setattr(gpu_metrics.shutil, "which", lambda name: None)
    assert gpu_metrics.sampler_command()[0] == "nvidia-smi"


def test_human_bytes():
    assert store.human_bytes(512 * MiB) == "0.50 GiB"


def test_io_rates_average_bytes_over_the_run():
    runs = pd.DataFrame({"run_id": ["a", "b"], "T": [10.0, 0.0]})
    stages = pd.DataFrame({
        "run_id": ["a", "a", "b"], "remote_shuffle_bytes": [100.0, 50.0, 1.0],
        "V_read": [1000.0, 0.0, 1.0], "V_sh": [200.0, 0.0, 1.0],
        "V_shuffle_read": [0.0, 200.0, 1.0], "V_out": [0.0, 100.0, 1.0], "S": [0.0, 50.0, 1.0],
    })
    # a: shuffle 150 B / 10 s; disk 1000 + 200 + 200 + 100 + 2 x 50 = 1600 B / 10 s.
    assert store.io_rates(runs, stages) == {"a": (15.0, 160.0)}


def gc_event(executor="0", action=store.FULL_GC, probe=None, after=1.0 * GiB,
             execution=0.0, storage=0.0, time=1_000):
    """A collection as the listener writes the plugin's reports (TcppPlugin)."""
    major = action == store.FULL_GC
    return {"event": "gc", "time": time, "executor_id": executor, "host": "h",
            "collector": "G1 Old Generation" if major else "G1 Young Generation",
            "action": action, "cause": "System.gc()" if probe else "G1 Evacuation Pause",
            "probe": probe, "duration_ms": 40, "heap_before": 4.0 * GiB,
            "heap_after": after, "heap_committed": 8.0 * GiB, "old_after": after,
            "execution": execution, "storage": storage, "non_heap": 90.0 * MiB}


def test_full_collections_measure_the_memory_outside_sparks_pools():
    events = [
        gc_event("0", probe="start", after=60 * MiB),
        gc_event("1", probe="start", after=70 * MiB),
        # Young collections leave old-generation garbage: never M_base.
        gc_event("0", action="end of minor GC", after=6.0 * GiB),
        # An idle probe with 512 MiB of cached blocks still held.
        gc_event("0", probe="idle", after=900 * MiB, storage=512 * MiB),
        # The JVM's own full collection mid-stage, pages and cache held.
        gc_event("1", after=1.5 * GiB, execution=600 * MiB, storage=512 * MiB),
        # In local mode the driver runs the executor plugin too; it is not an executor.
        gc_event("driver", probe="idle", after=3.0 * GiB),
    ]
    assert store.base_fields(events) == {"M_base": pytest.approx(1.5 * GiB - 1112 * MiB),
                                         "M_jvm": 70 * MiB}
    # Spark's pools can be estimated above what survived; the base is never negative.
    assert store.base_fields([gc_event(after=100 * MiB, storage=200 * MiB)])["M_base"] == 0.0
    only_start = store.base_fields([gc_event(probe="start", after=60 * MiB)])
    assert np.isnan(only_start["M_base"]) and only_start["M_jvm"] == 60 * MiB
    assert store.base_fields([gc_event(action="end of minor GC")]) == {}

    rows = store.gc_rows(events, "r")
    assert list(rows.columns) == list(store.GC_COLUMNS) and len(rows) == len(events)
    assert rows["full"].tolist() == [True, True, False, True, True, True]
    assert rows["probe"].tolist() == ["start", "start", "", "idle", "", "idle"]
    assert rows["time"].iloc[0] == 1.0 and rows["duration"].iloc[0] == 0.04


def test_runs_record_m_base_when_the_plugin_ran():
    events = store.read_events(FIXTURES / "memory_local_cluster.jsonl")
    cfg = Config(s=1e7, m=1, machine=DEFAULT_MACHINE, M_e=GiB, e=2, c_e=4, shuffle_partitions=16)
    before, _, _ = store.ingest_listener(events, cfg, "r", "sort", "simple")
    assert before[["M_base", "M_jvm"]].isna().all(axis=None)  # recorded without the plugin
    probed = events + [gc_event(probe="start", after=60 * MiB),
                       gc_event(probe="idle", after=300 * MiB)]
    after, _, _ = store.ingest_listener(probed, cfg, "r", "sort", "simple")
    assert after["M_base"].iloc[0] == 300 * MiB and after["M_jvm"].iloc[0] == 60 * MiB


def test_the_listener_writes_the_gc_fields_the_ingest_reads():
    import re

    source = (Path(store.__file__).parent / "listener/src/main/scala/org/apache/spark/tcpp/"
              "TcppListener.scala").read_text()
    block = source[source.index('"event" -> "gc"'):]
    block = block[:block.index("case _ =>")]
    written = set(re.findall(r'"(\w+)" ->', block))
    assert written == set(gc_event())


def test_the_plugin_measures_m_base_on_a_local_cluster():
    # jobs/kmeans.py (MEMORY_ONLY cache) on two 4 GiB local-cluster executors, JDK 17, with
    # spark.plugins=TcppPlugin and spark.tcpp.gcProbe=idle.
    events = store.read_events(FIXTURES / "gc_local_cluster.jsonl")
    gc = store.gc_rows(events, "r")
    full, young = gc[gc["full"]], gc[~gc["full"]]
    assert set(gc["collector"]) == {"G1 Old Generation", "G1 Young Generation"}
    assert (full["cause"] == "System.gc()").all() and set(full["probe"]) == {"start", "idle"}
    # Each executor's start probe comes before its first task.
    for executor in ("0", "1"):
        probe = full[(full["executor_id"] == executor) & (full["probe"] == "start")]["time"]
        first = min(e["launch_time"] for e in events
                    if e["event"] == "task" and e["executor_id"] == executor) / 1000.0
        assert len(probe) == 1 and probe.iloc[0] < first
    assert (full["duration"] < 0.1).all()  # the probes' pauses, at 4 GiB executors
    # An idle probe after the points are cached: Spark's storage memory is subtracted.
    assert full["storage"].max() > 50 * MiB
    fields = store.base_fields(events)
    assert 20 * MiB < fields["M_jvm"] < fields["M_base"] < 200 * MiB
    # Young collections leave garbage behind; executors peak at over 1.5 GiB.
    assert young["heap_after"].max() > 3 * fields["M_base"]
    peaks = [e["memory"] for e in events if e["event"] == "executor_peak"
             and e["executor_id"] != "driver"]
    assert min(peaks) > 1.5 * GiB


def test_runs_can_be_removed_from_every_table(tmp_path):
    target = store.Store(tmp_path / "store")
    events = store.read_events(FIXTURES / "memory_local_cluster.jsonl")
    cfg = Config(s=1e7, m=1, machine=DEFAULT_MACHINE, M_e=GiB, e=2, c_e=4, shuffle_partitions=16)
    for run_id in ("keep", "drop"):
        runs, stages, tasks = store.ingest_listener(events, cfg, run_id, "sort", "simple")
        for table, frame in (("runs", runs), ("stages", stages), ("tasks", tasks),
                             ("memory", store.memory_rows(events, run_id))):
            target.append(table, frame)
    assert set(target.load("runs")["run_id"]) == {"keep", "drop"}  # a part per run and table
    removed = target.remove_runs(["drop", "absent"], backup=tmp_path / "backup")
    assert removed == {"runs": 1, "stages": len(stages), "tasks": len(tasks),
                       "memory": len(store.memory_rows(events, "drop"))}
    for table in ("runs", "stages", "tasks", "memory"):
        assert set(target.load(table)["run_id"]) == {"keep"}
        assert len(list((tmp_path / "backup" / table).glob("*.parquet"))) == 1
    # A part holding both runs is rewritten without the removed one.
    target.append("runs", pd.concat([runs.assign(run_id="a"), runs.assign(run_id="b")]))
    assert target.remove_runs(["a"]) == {"runs": 1}
    assert sorted(target.load("runs")["run_id"]) == ["b", "keep"]


def test_file_counts_in_a_location_do_not_change_the_signature():
    from tcpp.collect import signatures

    one = "Location: InMemoryFileIndex [file:/data/sf2/item/part-0.parquet]"
    many = "Location: InMemoryFileIndex [file:/data/sf8/item/part-0.parquet, ... 3 entries]"
    assert signatures.normalize_plan(one) == signatures.normalize_plan(many)
