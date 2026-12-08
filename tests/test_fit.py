from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from tcpp.fit import bayes, joint, modular, transfer
from tcpp.fit.data import (
    HISTORICAL_WEIGHT,
    build_fit_data,
    build_job,
    driver_order,
    first_wave,
    free_stage_times,
)
from tcpp.model import Config, GiB
from tcpp.query import forward as fwd
from tcpp.simulate import DEFAULT_MACHINE, example_job, simulate_runs


@pytest.fixture(scope="module")
def built(tables):
    runs, stages, _ = tables
    return build_job("kmeans", "iterative_ml", runs, stages, features=("k",),
                     iteration_param="max_iter")


@pytest.fixture(scope="module")
def data(built, tables):
    runs, stages, tasks = tables
    return build_fit_data(built, runs, stages, tasks)


@pytest.fixture(scope="module")
def fit(data):
    return modular.fit_modular(data)


def test_build_job_recovers_the_dag(built):
    by_name = {s.signature: s for s in built.stages}
    assert by_name["scan"].kind == "input"
    assert by_name["assign"].kind == "shuffle"
    assert by_name["assign"].stage_type == "iteration_body"
    assert by_name["assign"].repeat_param == "max_iter"
    assert by_name["assign"].reads_cache
    assert by_name["update"].parents == ("assign",)
    assert built.cached


def timeline(*rows):
    """Stage rows of one run from (signature, submission, duration)."""
    return pd.DataFrame([{"run_id": "r", "stage_signature": s, "iteration": 0,
                          "submission_time": t, "T_k": d} for s, t, d in rows])


def test_driver_order_links_sequential_stages_but_not_concurrent_ones():
    # A listing job, two scans submitted together, then a stage after both finish.
    stages = timeline(("list", 0.0, 1.0), ("left", 2.0, 3.0), ("right", 2.0, 4.0),
                      ("join", 6.0, 1.0))
    order = driver_order(stages, ["list", "left", "right", "join"])
    assert order == {"list": (), "left": ("list",), "right": ("list",),
                     "join": ("left", "right")}


def test_free_stage_times_remove_the_wait_for_an_earlier_sibling():
    stages = timeline(("left", 0.0, 5.0), ("right", 0.0, 8.0))
    free = free_stage_times(stages, np.array([4.0, 6.0]))
    assert free.tolist() == [5.0, 4.0]


def test_measured_waits_replace_inferred_ones():
    stages = timeline(("left", 0.0, 5.0), ("right", 0.0, 8.0)).assign(wait=[0.0, 3.0])
    assert free_stage_times(stages, np.array([4.0, 6.0])).tolist() == [5.0, 5.0]


def test_first_wave_is_the_first_n_task_ids_of_each_stage_execution():
    tasks = pd.DataFrame({"run_id": "r", "stage_signature": ["a"] * 5 + ["b"] * 2,
                          "iteration": 0, "task_id": [9, 3, 4, 7, 5, 11, 10]})
    flags = first_wave(tasks, pd.Series({"r": 2}))
    assert flags.tolist() == [0, 1, 1, 0, 0, 1, 1]


def test_build_job_breaks_iteration_cycles(tables):
    runs, stages, _ = tables
    looped = stages.copy()
    looped["parent_signatures"] = [
        ["update"] if s == "assign" else list(p)
        for s, p in zip(looped["stage_signature"], looped["parent_signatures"], strict=True)
    ]
    job = build_job("kmeans", "f", runs, looped)  # raises on a cycle if not broken
    assert job.topological


def test_a_stage_repeated_in_some_runs_only_is_not_an_iteration_body(tables):
    # A one-task stage that ran once in every run but twice in one, as a stage K-Means,
    # PageRank and logistic regression share did on the smoke lease.
    runs, stages, _ = tables
    once = stages[stages["stage_signature"] == "scan"].groupby("run_id").head(1).assign(
        stage_signature="probe", parent_signatures=[[] for _ in range(runs.shape[0])],
        iteration=0)
    twice = once.iloc[:1].assign(iteration=1)
    job = build_job("kmeans", "f", runs, pd.concat([stages, once, twice]),
                    iteration_param="max_iter")
    probe = next(s for s in job.stages if s.signature == "probe")
    assert probe.repeat_param is None
    assert probe.stage_type != "iteration_body"
    assert probe.repeat == pytest.approx(1 + 1 / runs.shape[0])
    assert next(s for s in job.stages if s.signature == "assign").repeat_param == "max_iter"


def test_build_job_splits_each_scan_by_its_own_table():
    # A fact table in 4 or 16 files and a one-file dimension table, on 32 cores. The
    # whole input's split rule matches neither scan's task count.
    from tcpp.collect.store import run_row
    from tcpp.mechanisms import tier1

    runs, rows = [], []
    for run_id, files in (("small", 4), ("large", 16)):
        inputs = {"fact": (files * 300e6, files), "dim": (5e6, 1)}
        cfg = Config(s=files * 300e6 + 5e6, m=1, machine=DEFAULT_MACHINE, M_e=GiB, e=4,
                     c_e=8, file_bytes=300e6, inputs=inputs, shuffle_partitions=64)
        runs.append(run_row(cfg, run_id, "q", "sql"))
        for signature, table, start in (("fact", "fact", 0.0), ("dim", "dim", 0.0)):
            n = tier1.input_tasks(*cfg.scan(table), cfg.N, cfg.partition_bytes)
            rows.append({"run_id": run_id, "stage_signature": signature, "iteration": 0,
                         "parent_signatures": [], "stage_type": "shuffle_map",
                         "reads_cache": False, "submission_time": start, "T_k": 1.0,
                         "V_shuffle_read": 0.0, "V_sh": 1.0, "V_out": 0.0, "C": 0.0,
                         "n": float(n), "scan_table": table})
    runs, stages = pd.DataFrame(runs), pd.DataFrame(rows)
    assert stages["n"].tolist() == [32.0, 2.0, 38.0, 2.0]
    job = build_job("q", "sql", runs, stages)
    kinds = {s.signature: (s.kind, s.input_table) for s in job.stages}
    assert kinds == {"fact": ("input", "fact"), "dim": ("input", "dim")}
    # Without tables, the dimension scan's constant 2 tasks looked fixed, and would stay 2
    # at any scale factor.
    old = build_job("q", "sql", runs, stages.drop(columns="scan_table"))
    assert {s.signature: (s.kind, s.input_table) for s in old.stages}["dim"] == ("fixed", None)


@pytest.mark.parametrize("name, tolerance", [
    ("a_in", 0.02), ("b_in", 0.02), ("omega1", 0.1), ("theta1", 0.03), ("theta_r", 0.05),
])
def test_identifiable_stage_parameters_are_recovered(fit, truth, name, tolerance):
    k = 1  # the iteration body, the stage with the most evidence
    assert fit.params[name][k] == pytest.approx(truth[name][k], rel=tolerance)


def test_shared_gc_and_noise_terms_are_recovered(fit, truth):
    assert fit.params["gamma1"] == pytest.approx(truth["gamma1"], rel=0.05)
    assert fit.params["sigma_T"].shape == truth["sigma_T"].shape  # one per stage
    assert np.median(fit.params["sigma_T"]) == pytest.approx(np.median(truth["sigma_T"]),
                                                             rel=0.25)


def _peaks(fit, data):
    post = fwd.Posterior.from_point(data.job, fit.params, data.hardware)
    return fwd.run(post, data.cfgs, n_samples=1, noise=False)["M_peak"][:, 0]


def test_garbage_growth_and_the_cap_are_recovered(job, truth):
    from conftest import profiling_configs

    from tcpp.model import UNMEASURED_M_BASE, MiB

    garbage = {**truth, "M_base": np.array(300.0 * MiB), "M_garbage": np.array(3.0 * GiB),
               "beta_garbage": np.array(0.4), "M_cap_offset": np.array(0.5 * GiB)}
    runs, stages, tasks = simulate_runs(job, garbage, profiling_configs(), seed=2)
    # The plugin's measurement varies a little between runs.
    spread = np.random.default_rng(0).uniform(0.9, 1.1, len(runs))
    measured = runs.assign(M_base=300.0 * MiB * spread)
    data = build_fit_data(job, measured, stages, tasks)
    fit = modular.fit_modular(data)
    assert fit.params["M_base"] == pytest.approx(300.0 * MiB, rel=0.05)
    assert fit.params["M_garbage"] == pytest.approx(3.0 * GiB, rel=0.15)
    assert fit.params["beta_garbage"] == pytest.approx(0.4, abs=0.05)
    # The 1.7 and 3 GiB runs sit at the cap.
    assert fit.params["M_cap_offset"] == pytest.approx(0.5 * GiB, abs=0.1 * GiB)
    assert fit.diagnostics["memory_capped_runs"] == 2
    # The spread is estimated in sample and leaving configurations out; sigma_M is the
    # larger, and never under the floor pooled over the store's jobs.
    spread = fit.diagnostics["memory_sigma"]
    assert spread["in_sample"] == pytest.approx(0.03, abs=0.02)
    assert spread["out_of_sample"] >= 0.5 * spread["in_sample"]
    assert fit.params["sigma_M"] == max(spread["in_sample"], spread["out_of_sample"],
                                        modular.PEAK_SIGMA_FLOOR)
    assert fit.pinned["M_base"] and not fit.pinned["M_garbage"]
    # Without the plugin M_base is the pooled measurement and the garbage takes the rest,
    # so the peaks are still predicted.
    blind = modular.fit_modular(build_fit_data(job, runs, stages, tasks))
    assert blind.params["M_base"] == UNMEASURED_M_BASE and blind.pinned["M_base"]
    np.testing.assert_allclose(_peaks(blind, data), runs["M_peak"], rtol=0.1)


def test_without_capped_runs_the_cap_stays_at_the_heap(job, truth):
    from tcpp.model import MiB

    base = dict(machine=DEFAULT_MACHINE, c_e=4, e=2, p={"k": 8, "max_iter": 10},
                d={"skew": 0.1})
    cfgs = [Config(s=s * GiB, m=m, M_e=48 * GiB, **base) for s in (1, 2, 4) for m in (1, 2)]
    garbage = {**truth, "M_base": np.array(300.0 * MiB), "M_garbage": np.array(2.0 * GiB),
               "beta_garbage": np.array(0.5)}
    runs, stages, tasks = simulate_runs(job, garbage, cfgs, seed=3)
    fit = modular.fit_modular(build_fit_data(job, runs, stages, tasks))
    assert abs(fit.params["M_cap_offset"]) < 0.05 * GiB
    assert fit.diagnostics["memory_capped_runs"] == 0


def test_garbage_from_evicted_cache_is_recovered(job, truth):
    # The example job caches; shrinking spark.memory.fraction evicts part of its cache.
    from tcpp.model import MiB

    base = dict(machine=DEFAULT_MACHINE, c_e=4, e=2, p={"k": 8, "max_iter": 10},
                d={"skew": 0.1})
    cfgs = [Config(s=s * GiB, m=1, M_e=48 * GiB, f_spark=f, **base)
            for s in (1, 2, 4, 8) for f in (0.6, 0.03, 0.015, 0.008)]
    garbage = {**truth, "M_base": np.array(300.0 * MiB), "M_garbage": np.array(2.0 * GiB),
               "beta_garbage": np.array(0.5), "gamma_garbage": np.array(1.0)}
    # 9 of the 16 runs evict; with 3 of 9, gamma's prior (0 +/- 1) held it at 0.6.
    runs, stages, tasks = simulate_runs(job, garbage, cfgs, seed=4)
    data = build_fit_data(job, runs.assign(M_base=300.0 * MiB), stages, tasks)
    fit = modular.fit_modular(data)
    assert fit.params["gamma_garbage"] == pytest.approx(1.0, abs=0.25)
    np.testing.assert_allclose(_peaks(fit, data), runs["M_peak"], rtol=0.1)


def test_the_largest_executor_sets_the_peak():
    from tcpp.mechanisms import tier3
    from tcpp.model import config_arrays

    factors = tier3.largest_executor_factor([1, 4, 32])
    assert factors[0] == pytest.approx(1.0)
    assert 1.0 < factors[1] < factors[2]
    job = example_job()
    cfg = Config(s=GiB, m=8, M_e=32 * GiB, machine=DEFAULT_MACHINE, c_e=8, e=4,
                 p={"k": 8, "max_iter": 10})
    assert config_arrays(job, cfg)["largest_executor"] == pytest.approx(factors[2])


def test_censoring_keeps_the_working_set_unbiased(job, truth):
    # Under heavy spill every task reads as capped; ignoring that underestimates omega_1.
    base = dict(machine=DEFAULT_MACHINE, c_e=4, e=2, p={"k": 8, "max_iter": 2}, d={"skew": 0.1})
    cfgs = [Config(s=s * GiB, m=1, M_e=M * GiB, **base)
            for s in (2, 4, 8) for M in (48, 2)]
    runs, stages, tasks = simulate_runs(job, truth, cfgs, seed=3)
    data = build_fit_data(job, runs, stages, tasks)
    params = modular.fit_modular(data).params
    assert params["omega1"][1] == pytest.approx(truth["omega1"][1], rel=0.15)


def test_stage_without_any_input_is_not_given_the_default_volume(job, tables):
    # Regression from real Spark: a generating stage must not inherit 1 GiB of invented input.
    runs, stages, tasks = tables
    silent = stages.copy()
    silent.loc[silent["stage_signature"] == "scan", ["V_in", "V_read"]] = 0.0
    data = build_fit_data(job, runs, silent, tasks[tasks["stage_signature"] != "scan"])
    params = modular.fit_modular(data).params
    assert np.exp(params["a_in"][0]) < 2.0
    assert params["b_in"][0] == 0.0


def test_fixed_buffers_do_not_become_a_huge_expansion_factor(job, tables):
    # Regression from real Spark: hash aggregation holds a constant buffer on tiny inputs.
    runs, stages, tasks = tables
    small = tasks.copy()
    small["v_in"] = 200.0
    small["peak_execution_memory"] = 2.5e8
    params = modular.fit_modular(build_fit_data(job, runs, stages, small)).params
    assert params["omega1"].max() <= modular.MAX_EXPANSION
    assert params["omega0"][1] > 1e8


def test_unidentified_parameters_are_pinned(job, tables):
    runs, stages, tasks = tables
    single_size = runs[runs["s"] == runs["s"].iloc[0]]
    data = build_fit_data(job, single_size, stages, tasks)
    result = modular.fit_modular(data)
    assert result.pinned["b_in"].all() and result.params["b_in"].tolist() == [1.0, 1.0, 1.0]


def test_no_spill_keeps_defaults_and_pins_tau(job, truth):
    base = dict(machine=DEFAULT_MACHINE, c_e=4, e=2, p={"k": 8, "max_iter": 2}, d={"skew": 0.1})
    cfgs = [Config(s=s * GiB, m=m, M_e=48 * GiB, **base) for s in (1, 2, 4) for m in (2, 8)]
    data = build_fit_data(job, *simulate_runs(job, truth, cfgs, seed=2))
    result = modular.fit_modular(data)
    assert not result.diagnostics["spill_observed"]
    assert bool(result.pinned["tau"])


def test_spill_below_rho_one_is_left_to_the_threshold(data, fit):
    # A hot partition spilling at low average pressure must not enter the amount fit:
    # the amount there is log 0, which used to blow up sigma_S and drag lambda.
    rho = modular.observed_pressure(data, fit.params)
    row = int(np.flatnonzero((data.S == 0) & (rho < 0.5))[0])
    S = data.S.copy()
    S[row] = 1e8
    result = modular.fit_modular(replace(data, S=S))
    assert result.diagnostics["spill_rows_below_threshold"] >= 1
    assert float(result.params["sigma_S"]) < 2.0 * max(float(fit.params["sigma_S"]), 0.25)
    assert not modular.spill_amount_rows(replace(data, S=S), rho)[row]


def test_a_feature_constant_within_a_stage_is_pinned_there(job, tables):
    # Skew varies across the job, but the scan only ran in the low-skew runs: its skew
    # coefficient is confounded with its intercept and must stay at zero.
    runs, stages, tasks = tables
    half = runs["run_id"].iloc[len(runs) // 2:]
    runs = runs.assign(d_skew=np.where(runs["run_id"].isin(half), 0.5, 0.1))
    stages = stages[~(stages["run_id"].isin(half) & (stages["stage_signature"] == "scan"))]
    built = build_job("kmeans", "iterative_ml", runs, stages, features=("skew",),
                      iteration_param="max_iter")
    result = modular.fit_modular(build_fit_data(built, runs, stages, tasks))
    scan = built.index["scan"]
    assert result.params["phi_in"][scan].tolist() == [0.0]
    assert result.pinned["phi_in"][scan].all()


def test_historical_runs_are_down_weighted(job, truth, tables):
    runs, stages, tasks = tables
    marked = runs.assign(source=["historical"] * 3 + ["profiling"] * (len(runs) - 3))
    data = build_fit_data(job, marked, stages, tasks)
    assert data.weight[:3].tolist() == [HISTORICAL_WEIGHT] * 3
    assert data.weight[3:].min() == 1.0


def test_model_checks_flag_bad_fits(data, fit):
    bad = {k: np.array(v, copy=True) for k, v in fit.params.items()}
    bad["theta1"] = bad["theta1"] * 100.0
    report = modular.model_checks(data, bad)
    assert report["stages_over_mape_limit"]
    assert report["implausible_theta1"]


def test_joint_refinement_never_worsens_its_objective(data, fit):
    refined = joint.refine(data, fit, max_iter=60)
    assert refined.diagnostics["joint_loss"] < refined.diagnostics["joint_start_loss"]
    for name, pinned in fit.pinned.items():
        if name.startswith("sigma_"):
            continue
        np.testing.assert_allclose(np.asarray(refined.params[name])[pinned],
                                   np.asarray(fit.params[name])[pinned])


def test_interference_betas_are_recovered():
    rng = np.random.default_rng(0)
    L_node = rng.uniform(0, 3, 8)
    L_net = rng.uniform(0, 2e9, 8)
    L_disk = rng.uniform(0, 1e9, 8)
    solo = np.full(8, 100.0)
    shared = solo * (1.0 + 0.1 * L_node + 2e-10 * L_net + 5e-10 * L_disk)
    beta = modular.fit_interference(solo, shared, L_node, L_net, L_disk)
    assert beta["beta_c"] == pytest.approx(0.1, rel=1e-6)
    assert beta["beta_n"] == pytest.approx(2e-10, rel=1e-6)
    assert beta["beta_d"] == pytest.approx(5e-10, rel=1e-6)


def test_family_prior_and_cold_start(job, truth):
    posteriors = []
    for scale in (0.8, 1.0, 1.25):
        params = {k: np.array(v, copy=True) for k, v in truth.items()}
        params["theta1"] = params["theta1"] * scale
        posteriors.append(fwd.Posterior.from_point(job, params))
    prior = transfer.learn_family_prior("iterative_ml", posteriors)
    mu, sigma = prior.lookup("theta1", "iteration_body")
    assert np.exp(mu) == pytest.approx(truth["theta1"][1], rel=0.05)
    assert sigma >= transfer.MIN_LOG_SCALE

    cold = transfer.posterior_from_prior(job, prior, n_draws=200)
    cfg = Config(s=4 * GiB, m=4, machine=DEFAULT_MACHINE, M_e=24 * GiB, e=2, c_e=4,
                 p={"k": 8, "max_iter": 5}, d={"skew": 0.1})
    draws = fwd.run(cold, [cfg], 200)["T"]
    expected = fwd.run(fwd.Posterior.from_point(job, truth), [cfg], 1, noise=False)["T"]
    assert np.quantile(draws, 0.05) < expected.item() < np.quantile(draws, 0.95)


def test_machine_factor_is_relative_to_the_reference(job, truth):
    faster = {k: np.array(v, copy=True) for k, v in truth.items()}
    faster["theta1"] = faster["theta1"] * 0.5
    kappa = transfer.machine_factors({
        "a": [fwd.Posterior.from_point(job, truth)],
        "b": [fwd.Posterior.from_point(job, faster)],
    }, reference="a")
    assert kappa == {"a": 1.0, "b": pytest.approx(0.5)}


def test_overlap_check_flags_a_ridge():
    ridge = pd.DataFrame({"s": [1.0, 2.0, 4.0, 8.0], "m": [2, 4, 8, 16]})
    spread = pd.DataFrame({"s": [1.0, 1.0, 8.0, 8.0], "m": [2, 16, 2, 16]})
    assert transfer.check_overlap(ridge).weakly_identified
    assert not transfer.check_overlap(spread).weakly_identified


def test_unrecorded_cluster_load_is_detected():
    runs = pd.DataFrame({"source": ["historical", "profiling"], "cluster_load": [np.nan, 0.0]})
    assert not transfer.load_recorded(runs)


@pytest.mark.slow
def test_nuts_recovers_parameters_and_converges(data, fit, truth):
    post = bayes.fit_bayes(data, fit, num_warmup=250, num_samples=250, num_chains=2)
    assert post.samples["theta1"].shape == (500, 3)
    assert np.median(post.samples["theta1"][:, 1]) == pytest.approx(truth["theta1"][1], rel=0.05)
    assert np.median(post.samples["gamma1"]) == pytest.approx(truth["gamma1"], rel=0.1)
    # Pinned elements stay exactly at the modular value.
    assert np.ptp(post.samples["theta_r"][:, 0]) == 0.0
    # Spill terms are wider than the task-level compute terms, as the evidence is thinner.
    relative = post.samples["theta4"].std(0) / post.samples["theta4"].mean(0)
    assert relative.min() > 5 * post.samples["theta1"].std(0)[1] / truth["theta1"][1]


@pytest.mark.slow
def test_nuts_accepts_a_family_prior(data, fit):
    point = fwd.Posterior.from_point(data.job, fit.params)
    prior = transfer.learn_family_prior("iterative_ml", [point])
    post = bayes.fit_bayes(data, fit, prior, num_warmup=100, num_samples=100, num_chains=2)
    assert post.n_draws == 200
    assert np.isfinite(post.samples["theta1"]).all()
