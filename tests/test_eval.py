import numpy as np
import pandas as pd
import pytest

from tcpp.eval import harness
from tcpp.fit import modular
from tcpp.fit.data import build_fit_data
from tcpp.model import Config, GiB
from tcpp.query import forward as fwd
from tcpp.simulate import DEFAULT_MACHINE, simulate_runs


def test_metrics():
    assert harness.mape([110.0, 90.0], [100.0, 100.0]) == pytest.approx(0.1)
    assert harness.median_ape([100.0, 120.0, 200.0], [100.0, 100.0, 100.0]) == pytest.approx(0.2)
    assert harness.coverage([0.0, 0.0], [1.0, 1.0], [0.5, 2.0]) == 0.5
    assert harness.memory_requirement_error(12.0, 10.0) == pytest.approx(0.2)
    assert harness.deadline_regret(12.0, 10.0) == pytest.approx(0.2)


def test_profiling_cost_stops_at_the_first_run_under_target():
    assert harness.profiling_cost_to_target([5, 10, 20], [0.4, 0.14, 0.1]) == 10.0
    assert harness.profiling_cost_to_target([5], [0.4]) == float("inf")


def test_calibration_target_allows_for_the_number_of_test_runs():
    assert harness.calibration_ok(0.9, 40) and harness.calibration_ok(0.825, 40)
    assert not harness.calibration_ok(0.7, 40)
    assert not harness.calibration_ok(0.9, 10)  # too few runs to judge


@pytest.fixture(scope="module")
def grid(job, truth):
    base = dict(machine=DEFAULT_MACHINE, c_e=4, e=2, p={"k": 8, "max_iter": 4}, d={"skew": 0.1})
    cfgs = [Config(s=s * GiB, m=m, M_e=24 * GiB, **base)
            for s in (2, 4, 8, 16, 40, 100) for m in (2, 4, 8, 16)]
    return simulate_runs(job, truth, cfgs, seed=5)


def test_splits_partition_the_runs(grid):
    runs = grid[0]
    train, test = harness.interpolation_split(runs)
    assert len(train) + len(test) == len(runs) and not set(train.run_id) & set(test.run_id)
    train, test = harness.size_extrapolation_split(runs, s_target=200 * GiB)
    assert train["s"].max() <= 16 * GiB < test["s"].min()


def test_regime_split_keeps_memory_shrink_runs_in_training():
    runs = pd.DataFrame({"s": [1.0, 100.0, 1.0], "phase": ["B", "B", "A2"]})
    pressure = pd.Series([0.5, 2.0, 3.0])
    train, test = harness.regime_extrapolation_split(runs, pressure, 50.0)
    assert sorted(train.index) == [0, 2] and list(test.index) == [1]


def test_machine_transfer_split_holds_out_the_target_type():
    runs = pd.DataFrame({
        "job_id": ["x", "x", "y", "y", "y"],
        "machine_type": ["a", "c", "a", "b", "c"],
    })
    train, test = harness.machine_transfer_split(runs, "x", ("a", "b"), "a", "c")
    assert sorted(train.index) == [0, 2, 3] and list(test.index) == [1]


def test_cold_start_split_reveals_only_n_runs():
    runs = pd.DataFrame({"job_id": ["x"] * 5 + ["y"] * 2})
    train, test = harness.cold_start_split(runs, "x", 2)
    assert (train["job_id"] == "x").sum() == 2 and len(test) == 3


def test_ernest_recovers_its_own_form():
    runs = pd.DataFrame({
        "s": np.array([1.0, 2.0, 4.0, 8.0, 1.0, 8.0]) * GiB,
        "m": [1, 2, 4, 8, 8, 1],
    })
    s, m = runs["s"] / GiB, runs["m"]
    runs["T"] = 5.0 + 20.0 * s / m + 2.0 * np.log(m) + 0.5 * m
    fitted = harness.Ernest().fit(runs)
    np.testing.assert_allclose(fitted.coefficients, [5.0, 20.0, 2.0, 0.5], atol=1e-6)


def test_ernest_gpu_extrapolates_a_scaling_curve():
    N = np.array([1, 2, 4, 8])
    fitted = harness.ErnestGpu().fit(N, 1.0 + 10.0 / N)
    assert fitted.predict([16])[0] == pytest.approx(1.0 + 10.0 / 16, rel=0.05)


def test_black_box_sees_every_tier0_column():
    # Two runs alike in size, machines and M_e, one with spark.memory.fraction shrunk and
    # twice as slow: without f_spark the model could not tell them apart.
    runs = pd.DataFrame({"s": [1e9, 1e9, 2e9, 2e9] * 3, "m": 1, "M_e": 2 * GiB, "c_e": 8,
                         "e": 4, "f_spark": [0.6, 0.1] * 6, "p_k": 8.0,
                         "T": [10.0, 20.0, 15.0, 30.0] * 3})
    columns = harness.tier0_columns(runs)
    assert columns == ["s", "m", "M_e", "c_e", "e", "f_spark", "p_k"]
    fitted = harness.BlackBoxGbm().fit(runs)
    np.testing.assert_allclose(fitted.predict(runs.iloc[:4]), [10.0, 20.0, 15.0, 30.0], rtol=0.1)
    other = runs.drop(columns="p_k").assign(d_skew=0.5)  # another job's columns: NaN
    assert np.isnan(fitted.features(other)[:, -1]).all()
    assert "m" not in harness.BlackBoxGbm(exclude=("m",)).fit(runs).columns


def test_c3o_gbm_fits_runtime_and_black_box_its_log(grid):
    train, test = harness.interpolation_split(grid[0])
    c3o = harness.C3OGbm().fit(train).predict(test)
    black_box = harness.BlackBoxGbm().fit(train).predict(test)
    assert not np.allclose(c3o, black_box)


def test_every_baseline_runs_on_a_split(grid):
    train, test = harness.interpolation_split(grid[0])
    for name, model in harness.default_baselines().items():
        predicted = model.fit(train).predict(test)
        assert len(predicted) == len(test) and np.isfinite(predicted).all(), name


def test_memory_baselines(grid):
    train, test = harness.interpolation_split(grid[0])
    plain = harness.KsPlusMemory().fit(train)
    safe = harness.RuyaMemory().fit(train)
    assert (safe.predict(test) >= plain.predict(test)).all()


# C3O, as in dos-group/c3o's RuntimePrediction.


def c3o_runs(runtime, job="j", repeats=1):
    """Runs over scale-outs 2-12 and three data sizes, T = runtime(m, size, k)."""
    rows = [{"job_id": job, "m": m, "s": size, "p_k": k, "T": runtime(m, size, k)}
            for m in (2, 4, 6, 8, 10, 12) for size in (1.0, 2.0, 4.0) for k in (3.0, 5.0)
            for _ in range(repeats)]
    return pd.DataFrame(rows)


def test_c3o_features_put_scale_out_first_then_size():
    runs = c3o_runs(lambda m, s, k: 1.0).assign(p_other=np.nan, f_spark=0.6)
    assert harness.C3O._columns(runs) == ["m", "s", "f_spark", "p_k"]  # all-NaN dropped


def test_c3o_ernest_takes_the_size_as_its_problem_size():
    runs = c3o_runs(lambda m, s, k: 5.0 + 20.0 * s / m + 2.0 * np.log(m) + 0.5 * m)
    model = harness.C3O(models=("ernest",)).fit(runs)
    np.testing.assert_allclose(model.fitted["j"][2].coefficients, [5.0, 20.0, 2.0, 0.5],
                               atol=1e-6)


def test_c3o_speedup_comes_from_the_largest_group_and_stays_flat_beyond_it():
    X = np.array([[2, 1.0], [4, 1.0], [8, 1.0], [2, 2.0], [4, 2.0]])
    y = np.array([8.0, 4.0, 2.0, 99.0, 99.0])  # the size-2 group is ignored
    curve = harness._C3OScaleOut(harness._c3o_poly3()).fit(X, y)
    np.testing.assert_allclose(curve.predict(np.array([[2.0], [4.0], [8.0]])),
                               [1.0, 0.5, 0.25], atol=1e-9)
    assert curve.predict(np.array([[16.0]]))[0] == pytest.approx(0.25)  # flat beyond 8


def test_c3o_basic_optimistic_recovers_separable_runtimes():
    # The speedup is cubic in m and the runtime at the smallest scale-out linear in the
    # context, which is the basic optimistic model's own form.
    speedup = lambda m: 1.0 - 0.1 * (m - 2) + 0.005 * (m - 2) ** 2  # noqa: E731
    runs = c3o_runs(lambda m, s, k: (10.0 + 30.0 * s + 2.0 * k) * speedup(m))
    test = c3o_runs(lambda m, s, k: (10.0 + 30.0 * s + 2.0 * k) * speedup(m)).assign(s=3.0)
    test["T"] = (10.0 + 90.0 + 2.0 * test["p_k"]) * speedup(test["m"])
    predicted = harness.C3O(models=("basic_optimistic",)).fit(runs).predict(test)
    np.testing.assert_allclose(predicted, test["T"], rtol=1e-6)


def test_c3o_picks_its_model_by_leave_one_out_error_per_job():
    ernest = c3o_runs(lambda m, s, k: 5.0 + 20.0 * s / m + 0.5 * m, job="a")
    optimistic = c3o_runs(lambda m, s, k: (10.0 + 30.0 * s) * 12.0 / (10.0 + m), job="b")
    model = harness.C3O(models=("ernest", "basic_optimistic")).fit(
        pd.concat([ernest, optimistic]))
    assert model.chosen() == {"a": "ernest", "b": "basic_optimistic"}
    unseen = ernest.assign(job_id="c").iloc[:2]
    assert np.isnan(model.predict(unseen)).all()  # C3O has no runs of the job


def test_c3o_fits_the_median_of_repeated_configurations():
    runs = c3o_runs(lambda m, s, k: 5.0 + 20.0 * s / m, repeats=3)
    runs["T"] += np.tile([-1.0, 0.0, 50.0], len(runs) // 3)  # one slow repeat each
    model = harness.C3O(models=("ernest",)).fit(runs)
    np.testing.assert_allclose(model.fitted["j"][2].coefficients[:2], [5.0, 20.0], atol=1e-6)


def test_c3o_default_tries_all_four_models():
    runs = c3o_runs(lambda m, s, k: 5.0 + 20.0 * s / m)
    model = harness.C3O().fit(runs.sample(12, random_state=0))
    assert model.chosen()["j"] in harness.C3O_MODELS
    assert np.isfinite(model.predict(runs)).all()


def memory_series(run_id, share, executors=2, peak_per_gib=2e8, base=3e8):
    """An executor's memory: a base, then a step to a peak that grows with its input share."""
    rows = []
    for executor in range(executors):
        for t in range(20):
            used = base + (peak_per_gib * share if 5 <= t < 15 else 0.0)
            rows.append({"run_id": run_id, "executor_id": str(executor), "time": float(t),
                         "used": used})
        rows.append({"run_id": run_id, "executor_id": "driver", "time": 0.0, "used": 9e9})
    return rows


def test_ks_plus_predicts_memory_over_time_in_segments():
    runs = pd.DataFrame({"run_id": [f"r{i}" for i in range(4)],
                         "s": np.array([1.0, 2.0, 4.0, 8.0]) * GiB, "m": 1, "e": 2,
                         "T": [20.0, 30.0, 50.0, 90.0]})
    shares = runs["s"] / GiB / 2
    memory = pd.DataFrame([row for run, share in zip(runs["run_id"], shares, strict=True)
                           for row in memory_series(run, share)])
    model = harness.KsPlusSegments(memory, k=4).fit(runs)
    test = pd.DataFrame({"run_id": ["new"], "s": [16 * GiB], "m": [1], "e": [2]})
    ends, steps = model.predict_steps(test)
    # Segments 2 and 3 hold the step (t = 5-14 of 0-19); 1 and 4 the base. The driver's
    # 9 GB is not an executor's.
    np.testing.assert_allclose(steps[0], [3e8, 3e8 + 2e8 * 8, 3e8 + 2e8 * 8, 3e8], rtol=1e-6)
    assert model.predict(test)[0] == pytest.approx(3e8 + 2e8 * 8)
    assert ends[0, -1] == pytest.approx(10.0 + 20.0 * 8)  # T = 10 + 20 x share


def test_ruya_can_model_the_total_need_and_split_it_per_executor():
    runs = pd.DataFrame({"s": np.array([1.0, 2.0, 4.0]) * GiB, "m": 1, "e": 4,
                         "M_peak": 1.0, "M_total": [4e9, 8e9, 16e9]})
    total = harness.RuyaMemory(total=True).fit(runs)
    test = pd.DataFrame({"s": [8 * GiB], "m": [2], "e": [4]})
    assert total.predict(test)[0] == pytest.approx(32e9 / 8)
    with_gaps = runs.assign(M_total=[4e9, np.nan, 16e9])  # leases 1-3 recorded none
    assert harness.RuyaMemory(total=True).fit(with_gaps).predict(test)[0] == pytest.approx(4e9)


def test_evaluate_scores_the_model_against_the_baselines(job, truth, grid):
    train, test = harness.size_extrapolation_split(grid[0], s_target=200 * GiB)
    post = fwd.Posterior.from_point(job, truth)
    cfgs = [Config(s=row.s, m=row.m, machine=DEFAULT_MACHINE, M_e=row.M_e, e=2, c_e=4,
                   p={"k": 8, "max_iter": 4}, d={"skew": 0.1}) for row in test.itertuples()]
    report = harness.evaluate("size", train, test, lambda _: harness.predict_runs(post, cfgs))
    assert set(report.scores) == {"tcpp", *harness.default_baselines()}
    assert report.scores["tcpp"]["mape"] < 0.1  # the true parameters must score well
    assert report.scores["tcpp"]["mape"] < report.scores["c3o_gbm"]["mape"]


def test_family_report():
    runs = pd.DataFrame({"family": ["a", "a", "b"], "T": [10.0, 10.0, 10.0]})
    report = harness.report_by_family(runs, np.array([11.0, 11.0, 20.0]))
    assert report == {"a": pytest.approx(0.1), "b": pytest.approx(1.0)}


def test_no_regime_ablation_removes_the_memory_response(job, tables):
    fit = modular.fit_modular(build_fit_data(job, *tables))
    ablated = harness.no_regime(fit)
    assert fit.params["lam"].max() > 0  # the input is left alone
    cfg = Config(s=4 * GiB, m=1, machine=DEFAULT_MACHINE, M_e=1.7 * GiB, e=2, c_e=4,
                 p={"k": 8, "max_iter": 4}, d={"skew": 0.1})
    out = fwd.run(fwd.Posterior.from_point(job, ablated.params), [cfg], 1, noise=False)
    assert out["S_total"].item() == 0.0


def test_phase_a2_ablation_filters_runs():
    runs = pd.DataFrame({"phase": ["A", "A2", "B"]})
    assert harness.without_phase_a2(runs)["phase"].tolist() == ["A", "B"]


def test_whole_job_ablation_is_one_stage(job, grid):
    runs, stages, _ = grid
    collapsed, rows = harness.whole_job_tables(job, runs, stages)
    assert len(collapsed.stages) == 1 and len(rows) == len(runs)
    first_run = stages[stages.run_id == rows.run_id.iloc[0]]
    assert rows["V_in"].iloc[0] == pytest.approx(first_run["V_in"].sum())
    assert modular.fit_modular(build_fit_data(collapsed, runs, rows)).params["theta1"].shape == (1,)


def test_generic_functions_ablation_chains_through_mediators(grid):
    runs = harness.run_level_nodes(grid[0], grid[1])
    train, test = harness.interpolation_split(runs)
    model = harness.GenericNodes().fit(train)
    assert set(model.mediators) == set(harness.MEDIATORS)
    predicted = model.predict(test)
    assert len(predicted) == len(test) and np.isfinite(predicted).all()


def test_memory_requirement_scores_both_answers(job, truth):
    post = fwd.Posterior.from_point(job, truth)
    cfg = Config(s=8 * GiB, m=2, machine=DEFAULT_MACHINE, M_e=24 * GiB, e=2, c_e=4,
                 p={"k": 8, "max_iter": 2}, d={"skew": 0.1})
    scores = harness.memory_requirement_scores(post, [cfg], np.array([6 * GiB]), n_samples=40)
    assert set(scores) == {"tolerance", "zero_spill"}


# Baselines added after the freeze: intervals and the memory requirement


def _scaling_runs(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    s = rng.uniform(1, 20, n) * GiB
    m = rng.choice([1, 2, 4, 8], n).astype(float)
    T = (5.0 + 10.0 * s / GiB / m) * np.exp(rng.normal(0, 0.1, n))
    return pd.DataFrame({"job_id": "job", "s": s, "m": m, "T": T})


def test_jackknife_plus_covers_exchangeable_runs_at_about_90_percent():
    train, test = _scaling_runs(60, 0), _scaling_runs(400, 1)
    fitted = harness.PerJob(harness.Conformal(harness.Ernest())).fit(train)
    interval = fitted.predict_interval(test)
    assert np.all(interval["lo"] <= interval["p50"])
    assert np.all(interval["p50"] <= interval["hi"])
    assert 0.82 <= harness.coverage(interval["lo"], interval["hi"], test["T"]) <= 0.98
    cv = harness.Conformal(harness.Ernest(), folds=5).fit(train).predict_interval(test)
    assert 0.8 <= harness.coverage(cv["lo"], cv["hi"], test["T"]) <= 0.99


def test_jackknife_plus_is_unbounded_with_too_few_runs():
    interval = harness.Conformal(harness.Ernest()).fit(_scaling_runs(5, 0)).predict_interval(
        _scaling_runs(3, 1))
    assert np.all(interval["lo"] == 0.0) and np.all(np.isinf(interval["hi"]))


def test_quantile_gbm_orders_its_quantiles():
    train = _scaling_runs(80, 0).assign(M_e=8.0 * GiB, f_spark=0.6)
    interval = harness.QuantileGbm().fit(train).predict_interval(train.head(20))
    assert np.all(interval["lo"] <= interval["p50"])
    assert np.all(interval["p50"] <= interval["hi"])


def test_interval_score_charges_misses_by_two_over_alpha():
    scores = harness.interval_scores([10.0, 10.0], [9.0, 9.0], [11.0, 11.0], [10.0, 12.0])
    assert scores["coverage"] == 0.5
    assert scores["median_relative_width"] == pytest.approx(0.2)
    assert scores["interval_score"] == pytest.approx(np.mean([2 / 10, (2 + 20 * 1) / 12]))


class _Knee:
    """Runtime 100 s at M_e >= 4 GiB, 150 s below: a knee at 4 GiB."""

    def predict(self, frame):
        return np.where(frame["M_e"].to_numpy(float) >= 4 * GiB, 100.0, 150.0)


def test_a_runtime_baseline_answers_the_memory_requirement_at_its_knee():
    config = pd.DataFrame({"M_e": [9 * GiB], "f_spark": [0.6], "s": [GiB], "m": [8.0]})
    answer = harness.baseline_memory_requirement(_Knee(), config, floor_bytes=2 * GiB)
    assert 4 * GiB <= answer <= 4.1 * GiB
    assert harness.baseline_memory_requirement(
        harness.Ernest().fit(_scaling_runs(20, 0)), config, floor_bytes=2 * GiB) == 2 * GiB
