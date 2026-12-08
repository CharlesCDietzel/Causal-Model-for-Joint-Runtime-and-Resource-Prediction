"""Functional-form discovery: libraries, expressions, selection, stacking and guards."""

import os
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from tcpp.collect import signatures
from tcpp.eval import harness
from tcpp.fit import gpu as gpu_fit
from tcpp.fit import joint, modular
from tcpp.fit.data import build_fit_data
from tcpp.forms import gpu as gpu_forms
from tcpp.forms import library as lib
from tcpp.forms import optypes, rediscover, select, stacking, symbolic
from tcpp.forms.catalog import REFERENCE, Form, Forms, Unit
from tcpp.forms.expression import (
    FIXED_CANDIDATES,
    GC_SEED,
    SPILL_SEED,
    RegimeExpression,
    admissible,
    as_array,
    fit_constants,
)
from tcpp.mechanisms import gpu, tier1, tier2, tier3
from tcpp.mechanisms.gpu import GpuConfig, Interconnect
from tcpp.model import SAT_OFF, Config, GiB, Hardware, MiB
from tcpp.query import forward as fwd
from tcpp.query import guards, queries
from tcpp.simulate import DEFAULT_MACHINE, example_job, example_params, simulate_runs

# Libraries and operator types


def test_candidates_keep_anchors_and_put_the_reference_first():
    candidates = lib.STAGE_RUNTIME_LIBRARY.candidates()
    assert candidates[0] == lib.STAGE_RUNTIME_LIBRARY.reference
    assert all(lib.STAGE_RUNTIME_LIBRARY.anchors <= c for c in candidates)
    assert len(candidates) == 2**5  # six optional terms, warm-up fixed
    # Warm-up's stage-level column equals theta_0's, so only task data could judge it.
    assert all("warm" in c for c in candidates)


def test_coordination_subsets_hold_at_most_two_terms():
    candidates = lib.COORDINATION_LIBRARY.candidates()
    assert max(len(c) for c in candidates) == lib.MAX_COORDINATION_TERMS
    assert frozenset() in candidates


def test_exclusive_library_offers_alternatives():
    candidates = lib.INTERFERENCE_LIBRARY.candidates()
    assert candidates == [frozenset({"linear"}), frozenset({"queueing"})]


def test_unavailable_terms_are_left_out():
    candidates = lib.STEP_TIME_LIBRARY.candidates(
        lib.STEP_TIME_LIBRARY.names - {"optimizer"})
    assert not any("optimizer" in c for c in candidates)


@pytest.mark.parametrize("scopes, repeated, expected", [
    (["SortMergeJoin", "Exchange"], True, "join"),
    (["HashAggregate"], True, "aggregation"),
    (["Sort"], False, "sort"),
    (["mapPartitions"], True, "iteration_body"),
    (["Exchange"], True, "iteration_body"),
    (["Exchange"], False, "shuffle_map"),
    (["InsertIntoHadoopFsRelationCommand"], False, "output_write"),
])
def test_operator_types_follow_the_priority_order(scopes, repeated, expected):
    assert optypes.with_repetition(optypes.classify(scopes), repeated) == expected
    assert signatures.classify_stage(scopes) == optypes.classify(scopes)


# Mechanism terms


def test_library_terms_are_zero_by_default():
    th = {"theta0": 1.0, "theta1": 1e-8, "theta_r": 0.0, "theta4": 1.0, "theta5": 1.0,
          "theta2": 0.5, "theta3": 0.1}
    terms = tier3.runtime_terms(8e9, 4e9, 0.0, 0.1, 0.0, 40.0, 16.0, 4.0, 2e8, 1e9, th,
                                skew=0.3)
    assert terms["sort"] == terms["shuffle_local"] == terms["straggler"] == 0.0


def test_library_terms_match_their_equations():
    th = {"theta0": 0.0, "theta1": 0.0, "theta_sort": 2e-9, "theta_shl": 1.0, "theta_skew": 1e-8,
          "theta_mlogm": 0.3, "theta_m2": 0.01}
    V_in, V_sh, g, n, N, m, B_disk = 8e9, 4e9, 0.2, 40.0, 16.0, 4.0, 2e8
    terms = tier3.runtime_terms(V_in, V_sh, 0.0, g, 0.0, n, N, m, B_disk, 1e9, th, skew=0.5)
    w, v = max(n / N, 1.0), V_in / n
    assert terms["sort"] == pytest.approx(w * 2e-9 * v * np.log1p(v / MiB) / (1 - g))
    assert terms["shuffle_local"] == pytest.approx(w * V_sh / n / B_disk)
    assert terms["straggler"] == pytest.approx(1e-8 * 0.5 * v / (1 - g))
    assert terms["coordination"] == pytest.approx(0.3 * m * np.log(m) + 0.01 * m * m)


def test_queueing_interference_grows_faster_than_linear():
    linear = tier3.slowdown(0.5, 1.5)
    queueing = tier3.slowdown(0.5, 1.5, 1.0)
    assert linear == pytest.approx(1.75) and queueing == pytest.approx(4.0)
    assert tier3.slowdown(1.0, 5.0, 1.0) == pytest.approx(1 / tier3.MIN_SHARE)


def test_unknown_interference_form_is_rejected():
    with pytest.raises(ValueError, match="interference"):
        Hardware(interference="cubic")


def test_saturation_caps_volume_and_is_off_by_default():
    linear = tier1.log_volume(1.0, 1.0, np.zeros(1), 5.0, np.zeros(1))
    assert tier1.log_volume(1.0, 1.0, np.zeros(1), 5.0, np.zeros(1), SAT_OFF, 2.0) == linear
    assert tier1.log_volume(1.0, 1.0, np.zeros(1), 5.0, np.zeros(1), 1.0, 2.0) == 3.0


def test_hash_key_term_adds_distinct_keys_per_task():
    W = tier2.working_set(100.0, 4.0, 0.0, 1.0, 2.0, 0.0, 3.0, 40.0)
    assert W == pytest.approx(1.0 + 2.0 * 25.0 + 3.0 * 10.0)


# Expressions


def test_expression_parses_constants_and_complexity():
    expr = RegimeExpression("c2 + relu(1 - 1/rho)*heap", "log")
    assert expr.constant_indices == (2,)
    assert expr.n_constants == 1
    assert expr.complexity > 3


def test_expression_rejects_unknown_symbols_and_targets():
    with pytest.raises(ValueError, match="unknown symbols"):
        RegimeExpression("c0 + m", "log")
    with pytest.raises(ValueError, match="target"):
        RegimeExpression("c0", "linear")


def test_expression_evaluates_the_same_in_numpy_and_jax():
    rho = np.array([0.5, 1.5, 3.0])
    c = np.broadcast_to(as_array([-1.0, 2.0, 0.5]), (3, 3))
    for expr in (GC_SEED, SPILL_SEED):
        a = np.asarray(expr.node({"rho": rho, "heap": 4.0}, c))
        b = np.asarray(expr.node({"rho": jnp.asarray(rho), "heap": 4.0}, jnp.asarray(c)))
        assert np.allclose(a, b)
    assert np.asarray(SPILL_SEED.node({"rho": rho}, c))[0] < 1e-200  # protected log


def test_fit_constants_recovers_known_values():
    rng = np.random.default_rng(0)
    rho = rng.uniform(1.1, 4.0, 200)
    expr = RegimeExpression("c1 + log(relu(1 - 1/rho))*c2", "log")
    y = 0.7 + 1.3 * np.log(1 - 1 / rho) + rng.normal(0, 0.01, rho.size)
    constants, residual = fit_constants(expr, {"rho": rho}, y)
    assert constants[0] == 0.0
    assert constants[1:] == pytest.approx([0.7, 1.3], abs=0.02)
    assert np.std(residual) < 0.02


def test_admissibility_catches_each_failure():
    decreasing = RegimeExpression("c0 - c1*rho", "logit")
    assert "monotone" in admissible(decreasing, as_array([0.0, 1.0]), 3.0)
    # A step at rho = 1 is admissible for spill: the threshold model gates it below 1.
    step = RegimeExpression("c2", "log")
    assert admissible(step, as_array([0.0, 0.0, -0.2]), 3.0, requires_threshold=True) is None
    falling = RegimeExpression("c2 / rho", "log")
    assert "monotone" in admissible(falling, as_array([0.0, 0.0, 1.0]), 3.0,
                                    requires_threshold=True)
    assert admissible(SPILL_SEED, as_array([0.0]), 3.0, requires_threshold=True) is None
    assert admissible(GC_SEED, as_array([-3.0, 1.0, 0.0]), 3.0, {"heap": 2.0}) is None


# Reference behavior is unchanged


def test_reference_fit_pins_library_terms_at_zero(tables, job):
    data = build_fit_data(job, *tables)
    fit = modular.fit_modular(data)
    for name in ("theta_sort", "theta_shl", "theta_skew", "theta_mlogm", "theta_m2"):
        assert np.all(fit.params[name] == 0.0) and np.all(fit.pinned[name])
    assert np.all(fit.params["sat_in"] == SAT_OFF)
    assert np.all(fit.pinned["c_gc"]) and fit.params["form_gc"] == 0.0


# Selection engine


def _scorer(errors):
    return lambda c: select.Scored(np.asarray(errors[c], dtype=float), bic=0.0)


def test_selection_falls_back_below_three_jobs():
    unit = select.select_unit(
        "T_stage", "scan", ["a", "b"], {"a": 1, "b": 2}, {"j1": _scorer({"a": [0.1], "b": [0.0]})},
        100, "a", select._term_form)
    assert unit.fallback and "1 job" in unit.reason
    assert unit.top.terms == frozenset("a")


def test_one_standard_error_rule_prefers_the_smaller_form():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.1, 30)
    scorers = {f"j{i}": _scorer({"small": noise, "big": noise * 0.99}) for i in range(4)}
    unit = select.select_unit("T_stage", "scan", ["big", "small"], {"small": 1, "big": 2},
                              scorers, 100, "big", lambda c, **v: Form(terms=frozenset([c]), **v),
                              bootstrap=20)
    assert unit.top.terms == frozenset(["small"])
    assert unit.top.frequency == 1.0


def test_stacking_weights_favor_the_better_density():
    rng = np.random.default_rng(1)
    good, bad = rng.normal(0, 0.05, 200), rng.normal(0.3, 0.05, 200)
    weights = stacking.stacking_weights(stacking.log_densities(np.column_stack([good, bad])))
    assert weights[0] > 0.9 and weights.sum() == pytest.approx(1.0)


# Discovery on a simulated family


GC_TRUE = RegimeExpression("c0 + c1*rho", "logit")


def family_configs(s_target=200 * GiB):
    base = dict(machine=DEFAULT_MACHINE, c_e=4, e=2, p={"k": 8, "max_iter": 4}, d={"skew": 0.1})
    cfgs = [Config(s=f * s_target, m=1, M_e=48 * GiB, **base) for f in (0.005, 0.01, 0.02)]
    cfgs += [Config(s=0.02 * s_target, m=1, M_e=M, **base) for M in (3 * GiB, 1.7 * GiB)]
    cfgs += [Config(s=f * s_target, m=m, M_e=24 * GiB, **base)
             for f in (0.01, 0.02, 0.04, 0.08) for m in (2, 4, 8, 16)]
    return cfgs


@pytest.fixture(scope="module")
def family():
    """Four K-Means-like jobs whose truth uses m log m coordination and a non-seed GC form."""
    truth_forms = Forms(units=(Unit(lib.GC, "*", (Form(expression=GC_TRUE),)),))
    rng = np.random.default_rng(0)
    datasets = []
    for i in range(4):
        job = replace(example_job(), job_id=f"kmeans{i}")
        th = example_params(job)
        for name in ("theta1", "theta5", "omega1"):
            th[name] = th[name] * rng.lognormal(0, 0.3, th[name].shape)
        th["theta_mlogm"], th["theta2"], th["theta3"] = np.array(1.0), np.array(0.0), \
            np.array(0.0)
        th["c_gc"][:, 0, :2] = [-4.0, 0.8]
        runs, stages, tasks = simulate_runs(job, th, family_configs(), seed=10 + i,
                                            forms=truth_forms)
        datasets.append(build_fit_data(job, runs, stages, tasks))
    return datasets


@pytest.fixture(scope="module")
def discovered(family):
    extra = {lib.GC: [GC_TRUE, RegimeExpression("c0 + c1*rho*rho", "logit")]}
    return select.discover(family, extra, bootstrap=50, reviews={})


def test_terms_in_m_keep_their_reference_status_without_machine_counts():
    library = lib.STAGE_RUNTIME_LIBRARY
    candidates = library.candidates(machines=False)
    assert candidates[0] == library.reference
    assert all("shuffle_remote" in c for c in candidates)
    assert len(candidates) == len(library.candidates()) // 2


def test_discovery_on_two_machine_counts_falls_back_for_coordination(family):
    # Holding out m = 2 leaves one-machine runs, which cannot fit any term in m.
    two_counts = [c for c in family_configs() if c.m <= 2]
    few = [build_fit_data(d.job, *simulate_runs(
        d.job, example_params(d.job), two_counts, seed=40 + i)) for i, d in
        enumerate(family[:3])]
    assert select.machine_jobs(few) == 0 and select.machine_jobs(family) == 4
    forms = select.discover(few, bootstrap=5, regime=False)
    unit = forms.unit(lib.COORDINATION)
    assert unit.fallback and "machine count" in unit.reason
    for op_type in ("scan", "iteration_body", "aggregation"):
        assert all("shuffle_remote" in f.terms
                   for f in forms.unit(lib.STAGE_RUNTIME, op_type).forms)


def test_discovery_recovers_the_coordination_term(discovered):
    unit = discovered.unit(lib.COORDINATION)
    assert not unit.fallback
    # The truth wins selection; a superset near the stability cut may also be retained,
    # and stacking can weight it higher, so the top form is not asserted.
    most_selected = max(unit.forms, key=lambda f: f.frequency)
    assert most_selected.terms == frozenset({"m_log_m"}) and most_selected.frequency > 0.5
    assert all("m_log_m" in f.terms for f in unit.forms)


def test_discovery_recovers_the_gc_expression(discovered):
    unit = discovered.unit(lib.GC)
    assert unit.top.expression == GC_TRUE
    assert unit.reference_frequency < 0.5


def test_every_operator_type_gets_each_stage_node(discovered):
    for op_type in ("scan", "iteration_body", "aggregation"):
        for node in (lib.STAGE_RUNTIME, lib.WORKING_SET, lib.VOLUME):
            unit = discovered.unit(node, op_type)
            assert unit is not None and 1 <= len(unit.forms) <= 5
            assert sum(f.weight for f in unit.forms) == pytest.approx(1.0)


def test_inadmissible_candidates_are_rejected_with_a_reason(family):
    fits = {d.job.job_id: modular.fit_modular(d) for d in family}
    # Decreasing for large rho whatever the constants, so no fit can rescue it.
    falling = RegimeExpression("c0 + c1*rho - rho*rho", "logit")
    unit, rejected = symbolic.select_regime(lib.GC, family, fits, [falling], bootstrap=10,
                                            reviews={})
    assert any(text == falling.text and "monotone" in why for text, why in rejected)
    assert all(f.expression != falling for f in unit.forms)


def test_fit_with_discovered_forms_recovers_gc_constants(family, discovered):
    fit = modular.fit_modular(family[0], discovered)
    assert fit.params["c_gc"][1, 0, :2] == pytest.approx([-4.0, 0.8], abs=0.15)
    assert np.all(fit.pinned["gamma1"])
    top = discovered.unit(lib.COORDINATION).top.terms
    assert "m_log_m" in top
    for name, param in tier3.COORDINATION_PARAMS.items():
        assert bool(fit.pinned[param]) == (name not in top)


def test_stacked_posterior_mixes_unit_slices(family, discovered):
    post = stacking.fit_stacked(family[0], discovered, n_draws=200)
    assert post.forms == discovered and post.n_draws in (1, 200)
    out = fwd.run(post, family_configs()[-2:], 50)
    assert np.all(np.isfinite(out["T"])) and np.all(out["g"] > 0)


def test_mix_takes_a_unit_from_its_alternative_fit(family):
    data = family[0]
    forms = Forms(units=(Unit(lib.COORDINATION, "*", (
        Form(terms=frozenset({"m"}), weight=0.5), Form(terms=frozenset({"m_log_m"}), weight=0.5),
    )),))
    post = stacking.fit_stacked(data, forms, n_draws=400, seed=3)
    uses_alternative = post.samples["theta_mlogm"] > 0
    assert 0.3 < uses_alternative.mean() < 0.7
    assert np.all(post.samples["theta3"][uses_alternative] == 0.0)
    assert np.all(post.samples["theta_mlogm"][~uses_alternative] == 0.0)


def test_joint_refinement_keeps_forms_and_indices(family, discovered):
    fit = modular.fit_modular(family[0], discovered)
    refined = joint.refine(family[0], fit, max_iter=5)
    assert refined.forms == discovered
    assert refined.params["form_gc"] == fit.params["form_gc"]


def test_library_report_lists_every_unit(discovered):
    report = rediscover.library_report(discovered)
    assert len(report) == len(discovered.units)
    row = report[(report.node == lib.COORDINATION)].iloc[0]
    assert not row.reference_on_top


def test_contains_terms_matches_up_to_a_constant():
    names = ("v", "m", "N")
    assert rediscover.contains_terms("c0 + 2*log(m) + c1*m", rediscover.ERNEST_TERMS, names) == \
        {"log_m": True, "m": True}
    assert rediscover.contains_terms("log(m)**2", rediscover.ERNEST_TERMS, names)["log_m"] is False
    allreduce = rediscover.ALLREDUCE_TERMS
    assert rediscover.contains_terms("1.3*g - 1.3*g/N + c", allreduce, ("c", "g", "N"))[
        "allreduce"]
    assert not rediscover.contains_terms("1.3*g - 0.7*g/N", allreduce, ("c", "g", "N"))[
        "allreduce"]


# Guards and ablations


def test_reference_form_flag_names_fallback_units(job, truth):
    forms = Forms(units=(Unit(lib.STAGE_RUNTIME, "scan", (Form(),), fallback=True),))
    post = fwd.Posterior.from_point(job, truth, forms=forms)
    flags = guards.check_forms(post, family_configs()[0])
    assert [f.code for f in flags] == ["reference_form"]
    assert "T_stage (scan)" in flags[0].message


def test_form_disagreement_flag_fires_when_forms_diverge(job, truth):
    slow = {k: np.array(v, copy=True) for k, v in truth.items()}
    slow["theta_m2"] = np.array(5.0)
    base = fwd.Posterior.from_point(job, truth)
    other = fwd.Posterior.from_point(job, slow)
    post = replace(base, components={(lib.COORDINATION, "*"): [base, other]})
    cfg = family_configs()[-1].with_(m=64)
    codes = [f.code for f in queries.predict(post, cfg, n_samples=100).flags]
    assert "form_disagreement" in codes


def test_form_ablations(discovered):
    assert harness.ablate_forms(discovered, "reference_forms") is REFERENCE
    single = harness.ablate_forms(discovered, "single_form")
    assert all(len(u.forms) == 1 and u.top.weight == 1.0 for u in single.units)


def test_no_regime_ablation_drops_regime_expressions(family, discovered):
    fit = modular.fit_modular(family[0], discovered)
    assert not harness.no_regime(fit).forms.expressions(lib.GC)


# Interference


def test_interference_selection_finds_the_queueing_form():
    rng = np.random.default_rng(2)
    L_net = np.linspace(0.1, 1.6, 6)
    zeros = np.zeros_like(L_net)
    solo = np.full(L_net.size, 100.0)
    shared = solo / (1.0 - 0.5 * L_net) * rng.lognormal(0, 0.005, L_net.size)
    chosen = modular.select_interference(solo, shared, zeros, L_net, zeros)
    assert chosen["form"] == "queueing"
    assert chosen["beta_n"] == pytest.approx(0.5, rel=0.05)


def test_interference_falls_back_with_few_pairs():
    chosen = modular.select_interference([10.0, 10.0], [11.0, 12.0], [1.0, 2.0], [0, 0], [0, 0])
    assert chosen["form"] == "linear" and chosen["fallback"]


# GPU


GPU_TRUTH = {**gpu.DEFAULT_GPU_PARAMS, "theta_0": 0.02, "theta_c": 1.2, "theta_d": 2e-4,
             "theta_a": 1.5, "theta_l": 5e-3, "omega": 0.3, "A": 40e6, "G0": 1.5 * GiB}
TABLE = Interconnect.from_measurements({(2, 1): 40e9, (4, 1): 121e9, (4, 2): 12e9})


def gpu_runs(P, phi, rng, truth=GPU_TRUTH):
    cfgs = [GpuConfig(dataset_size=1e6, epochs=1, b=b, P=P, phi=phi, n_g=n_g, m=m,
                      R_gpu=32 * GiB, F_gpu=1.5e13, interconnect=TABLE)
            for b in (16, 32, 64) for n_g, m in ((1, 1), (2, 1), (4, 1), (4, 2))]
    T = np.array([gpu.step_time(c, truth) for c in cfgs]) * rng.lognormal(0, 0.01, len(cfgs))
    G = np.array([gpu.working_set(c, truth["A"], truth["G0"]) for c in cfgs])
    return gpu_fit.GpuRuns(cfgs, T, G * rng.lognormal(0, 0.01, len(cfgs)),
                           np.zeros(len(cfgs), dtype=bool))


def test_gpu_selection_finds_additive_loading():
    rng = np.random.default_rng(4)
    truth = {**GPU_TRUTH, "busy_sum": 1.0, "theta_d": 1e-3}
    runs = {f"model{i}": gpu_runs(P, phi, rng, truth)
            for i, (P, phi) in enumerate(((25e6, 4e9), (110e6, 2e10), (60e6, 8e9)))}
    step, activation = gpu_forms.select_gpu(runs, bootstrap=20)
    assert not step.fallback and "load_additive" in step.top.terms
    assert activation.top.terms == frozenset({"per_sample"})
    post = gpu_forms.fit_gpu_stacked(runs["model0"], step, activation, n_draws=100)
    report = gpu_fit.predict_gpu(post, runs["model0"].cfgs[-1], n_samples=100)
    observed = runs["model0"].T_step[-1]
    assert report["T_step"]["p50"] == pytest.approx(observed, rel=0.05)


def test_gpu_reference_fit_is_unchanged_by_the_library():
    rng = np.random.default_rng(5)
    runs = gpu_runs(25e6, 4e9, rng)
    th = gpu_fit.fit_gpu_modular(runs)
    for name in ("theta_n", "theta_o", "omega_slope", "busy_sum", "a1", "a2"):
        assert th[name] == 0.0
    assert th["theta_c"] == pytest.approx(GPU_TRUTH["theta_c"], rel=0.05)


def test_sequence_length_terms_enter_the_working_set():
    cfg = GpuConfig(dataset_size=1, epochs=1, b=8, P=0.0, phi=1.0, n_g=1, m=1, R_gpu=GiB,
                    F_gpu=1.0, interconnect=TABLE, seq_len=512)
    assert gpu.working_set(cfg, 1.0, 0.0, a1=2.0, a2=3.0) == pytest.approx(
        8 * (1.0 + 2.0 * 512 + 3.0 * 512**2))


# NumPyro and PySR


@pytest.mark.slow
def test_nuts_samples_only_the_chosen_regime_constants(family, discovered):
    from tcpp.fit.bayes import fit_bayes

    fit = modular.fit_modular(family[0], discovered)
    post = fit_bayes(family[0], fit, num_warmup=100, num_samples=100, num_chains=1)
    assert post.forms == discovered
    c = post.samples["c_gc"]
    assert np.std(c[:, 1, 0, 0]) > 0  # chosen form, constant c0: sampled
    assert np.std(c[:, 1, 0, 2]) == 0  # c2 is unused by c0 + c1*rho
    assert np.all(post.samples["form_gc"] == 0)


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("TCPP_PYSR"),
                    reason="set TCPP_PYSR=1 to run PySR (installs Julia on first use)")
def test_pysr_search_returns_parsable_expressions(family):
    fits = {d.job.job_id: modular.fit_modular(d) for d in family}
    found = symbolic.search(lib.GC, family, fits, niterations=5, populations=4)
    assert found and all(e.target == "logit" for e in found)


def test_fixed_candidates_compete_and_duplicates_are_dropped(family):
    fits = {d.job.job_id: modular.fit_modular(d) for d in family}
    # The same function as the fixed "c0", written with an extra constant.
    shifted = RegimeExpression("c0 - 3.5", "logit")
    unit, rejected = symbolic.select_regime(lib.GC, family, fits, [shifted], bootstrap=10,
                                            reviews={})
    assert any(text == shifted.text and "same function as c0" in why
               for text, why in rejected)
    texts = {f.expression.text for f in unit.forms}
    fixed = {e.text for e in FIXED_CANDIDATES[lib.GC]}
    assert texts <= fixed | {GC_SEED.text}


def test_a_job_with_one_executor_memory_is_not_scored_for_gc(family):
    one_heap = [c for c in family_configs() if c.M_e == 24 * GiB]
    job = family[0].job
    data = build_fit_data(job, *simulate_runs(job, example_params(job), one_heap, seed=60))
    fit = modular.fit_modular(data)
    rows, _, _ = symbolic.regime_rows(lib.GC, data, fit)
    assert symbolic.heap_levels(data, rows) == 1 < symbolic.MIN_HEAP_LEVELS
    assert symbolic.regime_scorer(lib.GC, data, fit)[0](GC_SEED) is None
    assert symbolic.regime_scorer(lib.GC, family[0], modular.fit_modular(family[0]))[0](
        GC_SEED) is not None


def test_a_reviewed_form_replaces_selections_top_when_admissible():
    from tcpp.forms import symbolic
    from tcpp.forms.catalog import Form, Unit
    from tcpp.forms.expression import FIXED_CANDIDATES
    from tcpp.forms.optypes import JOB_LEVEL

    constant, heap = FIXED_CANDIDATES["gc"][0], FIXED_CANDIDATES["gc"][2]
    selected = Unit("gc", JOB_LEVEL, (Form(expression=constant, frequency=0.9),
                                      Form(expression=heap, frequency=0.6)))
    unit = symbolic.apply_review("gc", selected, [constant, heap])
    assert [f.label for f in unit.forms] == [heap.text] and unit.top.frequency == 0.6
    assert "selection's top form was c0" in unit.reason
    # Not admissible on these data: selection stands, and the review must be repeated.
    unit = symbolic.apply_review("gc", selected, [constant])
    assert unit.top.label == "c0" and "review again" in unit.reason
