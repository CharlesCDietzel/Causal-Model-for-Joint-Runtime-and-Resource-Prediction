"""Modular fitting: each node on its observed parents, in topological order.

These point estimates initialize the NumPyro model. The six-column stage NNLS survives only
as an initialization for stages without task metrics, and as the Ernest baseline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares, nnls

from tcpp.fit.data import FitData
from tcpp.forms import library as lib
from tcpp.forms.catalog import REFERENCE, Choice, Forms
from tcpp.forms.expression import NONFINITE_GAP, fit_constants
from tcpp.forms.optypes import JOB_LEVEL
from tcpp.mechanisms import tier1, tier2, tier3
from tcpp.model import (
    SAT_OFF,
    UNMEASURED_M_BASE,
    GiB,
    MiB,
    array_namespace,
    default_params,
    param_specs,
)

SIGMA_FLOOR = 0.01
LOG_EPS = 1e-12
MAPE_LIMIT = 0.25
THROUGHPUT_RANGE = (1e6, 2e9)  # bytes per second per core implied by theta_1
MAX_EXPANSION = 64.0  # largest plausible in-memory expansion factor omega_1
# The peak-memory fit's priors, as extra residuals beside the log peaks scaled by
# PEAK_LOG_SCALE: a job with a few runs, or none at the cap, keeps beta_garbage near the
# middle of the exponents leases 1-3 and the smoke lease showed (0.28-0.56) and its cap at
# the heap.
PEAK_LOG_SCALE = 0.2
BETA_GARBAGE_PRIOR = (0.5, 0.25)
CAP_OFFSET_PRIOR = (0.0, 2 * GiB)
GAMMA_GARBAGE_PRIOR = (0.0, 1.0)
# The least sigma_M: the root mean square of every job's leave-one-configuration-out log
# gaps (`_peak_held_out_gaps`), pooled over the 136 training runs of 8 jobs in the store
# on 2026-12-07. A job with 2-4 configurations (TPC-DS query 25: in sample 0.019) cannot
# estimate its own spread.
PEAK_SIGMA_FLOOR = 0.15


@dataclass
class ModularFit:
    params: dict[str, np.ndarray]
    # True where a parameter is not identifiable and must stay at its current value.
    pinned: dict[str, np.ndarray] = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    forms: Forms = REFERENCE
    # Which retained form each unit uses in this fit (default: the top form).
    choice: dict = field(default_factory=dict)
    # True where a parameter belongs to a term outside the selected form (held at zero).
    off: dict[str, np.ndarray] = field(default_factory=dict)


def fit_modular(data: FitData, forms: Forms | None = None,
                choice: Choice | None = None) -> ModularFit:
    """Point estimates for every node, using the selected forms (reference forms by default).

    ``choice`` picks a retained form other than the top one for some units, which is how
    the stacking fits each alternative.
    """
    params = default_params(data.job)
    pinned = {
        name: np.zeros(spec.shape, dtype=bool) for name, spec in param_specs(data.job).items()
    }
    fit = ModularFit(params, pinned, forms=forms or REFERENCE, choice=dict(choice or {}))
    _apply_forms(data, fit)
    _fit_tier1(data, fit)
    _fit_working_set(data, fit)
    _fit_memory_base(data, fit)
    _fit_spill_and_gc(data, fit)
    _fit_runtime(data, fit)
    _fit_noise(data, fit)
    fit.diagnostics.update(model_checks(data, fit.params, fit.forms))
    return fit


def stage_terms(data: FitData, fit: ModularFit, node: str, k: int) -> frozenset[str]:
    """Active library terms of stage k for a stage-scoped node."""
    stage = data.job.stages[k]
    op_type = fit.forms.unit_type(stage.stage_type, data.job.family)
    if node == lib.VOLUME:
        default = lib.volume_library(data.job.features).reference
    else:
        default = {lib.STAGE_RUNTIME: lib.STAGE_RUNTIME_LIBRARY,
                   lib.WORKING_SET: lib.WORKING_SET_LIBRARY}[node].reference
    return fit.forms.terms(node, op_type, fit.choice.get((node, op_type), 0), default)


def job_terms(fit: ModularFit, node: str) -> frozenset[str]:
    default = lib.COORDINATION_LIBRARY.reference if node == lib.COORDINATION else None
    return fit.forms.terms(node, JOB_LEVEL, fit.choice.get((node, JOB_LEVEL), 0), default)


def _apply_forms(data: FitData, fit: ModularFit) -> None:
    """Pin the parameters of every term outside the selected forms at zero (or no cap)."""
    th, pinned = fit.params, fit.pinned
    fit.off = {name: np.zeros(np.shape(value), dtype=bool) for name, value in th.items()}

    def turn_off(name, index=()):
        th[name][index] = SAT_OFF if name.startswith("sat_") else 0.0
        pinned[name][index] = True
        fit.off[name][index] = True

    for k in range(len(data.job.stages)):
        for node, library in ((lib.STAGE_RUNTIME, lib.STAGE_RUNTIME_LIBRARY),
                              (lib.WORKING_SET, lib.WORKING_SET_LIBRARY)):
            for name in library.inactive_params(stage_terms(data, fit, node, k)):
                turn_off(name, k)
        volume_terms = stage_terms(data, fit, lib.VOLUME, k)
        if "saturation" not in volume_terms:
            for name in lib.SATURATION.params:
                turn_off(name, k)
        for j, feature in enumerate(data.job.features):
            if f"z:{feature}" not in volume_terms:
                for volume in ("in", "sh", "out"):
                    turn_off(f"phi_{volume}", (k, j))

    coordination = job_terms(fit, lib.COORDINATION)
    for name in lib.COORDINATION_LIBRARY.inactive_params(coordination):
        th[name] = np.array(0.0)
        pinned[name] = np.array(True)
        fit.off[name] = np.array(True)

    # Symbolic-regression forms: only the chosen form's constants are free; the index is
    # never sampled. Unused reference parameters are pinned where they stop mattering.
    for name in ("c_gc", "c_spill", "form_gc", "form_spill"):
        pinned[name][...] = True
    for node in (lib.GC, lib.SPILL):
        if fit.forms.expressions(node):
            th[f"form_{node}"] = np.array(float(fit.choice.get((node, JOB_LEVEL), 0)))
    if fit.forms.expressions(lib.GC):
        for name in ("gamma0", "gamma1", "gamma2", "g_max"):
            pinned[name][...] = True
    if fit.forms.expressions(lib.SPILL):
        pinned["lam"][...] = True


def _active_features(data: FitData) -> np.ndarray:
    """z columns that vary and are not just log s again (record count usually is)."""
    z, log_s = data.x["z"], data.x["log_s"]
    active = np.zeros(z.shape[1], dtype=bool)
    for j in range(z.shape[1]):
        if np.ptp(z[:, j]) < 1e-9:
            continue
        collinear = np.ptp(log_s) > 1e-9 and abs(np.corrcoef(z[:, j], log_s)[0, 1]) > 0.999
        active[j] = not collinear
    return active


def _robust_loglinear(log_y, log_s, z, weight):
    """Huber regression of log y on log s and z with b >= 0: (a, b, phi)."""
    Z = z.shape[1]
    if np.ptp(log_s) < 1e-9:
        # One input size says nothing about b; keep the linear default.
        b = 1.0
        return float(np.mean(log_y - b * log_s)), b, np.zeros(Z), True

    def residual(theta):
        fitted = theta[0] + theta[1] * log_s + z @ theta[2:]
        return np.sqrt(weight) * (log_y - fitted)

    start = np.concatenate([[np.mean(log_y - log_s), 1.0], np.zeros(Z)])
    lower = np.concatenate([[-np.inf, 0.0], np.full(Z, -np.inf)])
    result = least_squares(residual, start, bounds=(lower, np.inf), loss="huber", f_scale=0.1)
    return float(result.x[0]), float(result.x[1]), result.x[2:], False


def _fit_saturating(log_y, log_s, z, log_dr, weight, linear):
    """min(a + b log s + phi z, sat + log(D r)), started from the linear fit."""
    a, b, phi = linear
    Z = z.shape[1]

    def residual(theta):
        fitted = np.minimum(theta[0] + theta[1] * log_s + z @ theta[2:2 + Z],
                            theta[-1] + log_dr)
        return np.sqrt(weight) * (log_y - fitted)

    start = np.concatenate([[a, b], phi, [np.max(log_y - log_dr)]])
    lower = np.concatenate([[-np.inf, 0.0], np.full(Z, -np.inf), [-np.inf]])
    result = least_squares(residual, start, bounds=(lower, np.inf), loss="huber", f_scale=0.1)
    x = result.x
    return float(x[0]), float(x[1]), x[2:2 + Z], float(x[-1])


def _fit_tier1(data: FitData, fit: ModularFit) -> None:
    active = _active_features(data)
    Z = data.x["z"].shape[1]
    th, pinned = fit.params, fit.pinned
    for volume, observed in (("in", data.V_in), ("sh", data.V_sh), ("out", data.V_out)):
        pinned[f"phi_{volume}"][:, ~active] = True
        for k in range(len(data.job.stages)):
            rows = (data.k == k) & (observed > 0)
            if not rows.any():
                # A stage generating its data reads nothing; the 1 GiB default would invent
                # input for it. Shuffle and output volumes are masked by the stage flags.
                th[f"a_{volume}"][k] = th[f"b_{volume}"][k] = 0.0
                pinned[f"a_{volume}"][k] = pinned[f"b_{volume}"][k] = True
                pinned[f"phi_{volume}"][k] = True
                th[f"sat_{volume}"][k] = SAT_OFF
                pinned[f"sat_{volume}"][k] = True
                continue
            r = data.r[rows]
            # A feature constant over this stage's runs (a stage some runs never reach) is
            # confounded with the intercept here, even if it varies across the job.
            varies = np.ptp(data.x["z"][r], axis=0) > 1e-9 if Z else np.zeros(0, dtype=bool)
            use = active & varies & ~fit.off[f"phi_{volume}"][k]
            pinned[f"phi_{volume}"][k, ~use] = True
            z = data.x["z"][r][:, use]
            log_y, log_s = np.log(observed[rows]), data.x["log_s"][r]
            a, b, phi, fixed_b = _robust_loglinear(log_y, log_s, z, data.weight[r])
            if not fit.off[f"sat_{volume}"][k] and not fixed_b:
                a, b, phi, sat = _fit_saturating(
                    log_y, log_s, z, data.x["log_dr"][r], data.weight[r], (a, b, phi))
                th[f"sat_{volume}"][k] = sat
            th[f"a_{volume}"][k], th[f"b_{volume}"][k] = a, b
            full = np.zeros(Z)
            full[use] = phi
            th[f"phi_{volume}"][k] = full
            pinned[f"b_{volume}"][k] = fixed_b
            if fixed_b:
                th[f"sat_{volume}"][k] = SAT_OFF
                pinned[f"sat_{volume}"][k] = True

    # Total cached bytes, from runs whose cache was not evicted (saturated readings are capped).
    pinned["phi_c"][~active] = True
    per_run = np.zeros(data.n_runs)
    np.maximum.at(per_run, data.r, data.C)
    has_cache = per_run > 0
    if not data.job.cached or not has_cache.any():
        pinned["a_c"] = np.array(True)
        pinned["b_c"] = np.array(True)
        pinned["phi_c"][:] = True
        return
    unsaturated = has_cache & (per_run < 0.95 * data.x["U_e"])
    use = unsaturated if unsaturated.any() else has_cache
    total = per_run[use] * data.x["m"][use] * data.x["e"][use]
    z = data.x["z"][use][:, active]
    a, b, phi, fixed_b = _robust_loglinear(
        np.log(total), data.x["log_s"][use], z, data.weight[use])
    th["a_c"], th["b_c"] = np.array(a), np.array(b)
    th["phi_c"] = np.zeros(Z)
    th["phi_c"][active] = phi
    pinned["b_c"] = np.array(fixed_b)
    fit.diagnostics["cache_from_saturated_runs"] = not unsaturated.any()


def _fit_stage_working_set(v, y, skew, censored, omega2, scale0, skew_varies,
                           keys=None, keys_free=False):
    """omega_0..3 for one stage from task log peaks y, and the residuals of exact tasks.

    ``keys`` is D r / n per task, the hash-table candidate's feature.
    """
    scales = np.array([scale0, 1.0, 1.0, 1.0])
    keys = np.zeros_like(v) if keys is None else keys

    def residual(theta):
        w0, w1, w2, w3 = theta * scales
        predicted = np.log(tier2.working_set(v, 1.0, skew, w0, w1, w2, w3, keys) + 1.0)
        gap = y - predicted
        # Spilling tasks are capped, so they only say that W is at least this large.
        return np.where(censored, np.maximum(gap, 0.0), gap)

    ratio = float(np.median(np.exp(y) / np.maximum(v, 1.0)))
    start = np.array([0.1, np.clip(ratio, 1e-3, 0.9 * MAX_EXPANSION), omega2, 0.0])
    # Fixed buffers on tiny tasks look like a huge expansion factor. The cap sends that
    # memory to omega_0; left free, it would scale with V and fake a memory cliff.
    upper = np.array([np.inf, MAX_EXPANSION, np.inf if skew_varies else 1e-12,
                      MAX_EXPANSION if keys_free else 1e-12])
    result = least_squares(residual, start, bounds=(0.0, upper), loss="huber", f_scale=0.3)
    return result.x * scales, residual(result.x)[~censored]


def _fit_working_set(data: FitData, fit: ModularFit) -> None:
    th, pinned = fit.params, fit.pinned
    scale0 = param_specs(data.job)["omega0"].scale
    skew = data.x["skew"]
    skew_varies = np.ptp(skew) > 1e-9
    spilled_row = data.S > 0
    sigma_residuals = []

    for k in range(len(data.job.stages)):
        rows = (data.t_k == k) & (data.t_memory > 0)
        if not rows.any():
            # Map-only stages report no execution memory: their working set is really zero.
            for name in ("omega0", "omega1", "omega2", "omega3"):
                th[name][k] = 0.0
                pinned[name][k] = True
            continue
        v, y = data.t_v_in[rows], np.log(data.t_memory[rows])
        task_skew = skew[data.t_r[rows]]
        censored = spilled_row[data.t_row[rows]]
        keys = data.x["dr"][data.t_r[rows]] / data.n[data.t_row[rows]]
        skew_free = skew_varies and not fit.off["omega2"][k]
        keys_free = bool(np.any(keys > 0)) and not fit.off["omega3"][k]
        if not skew_free:
            pinned["omega2"][k] = True
            th["omega2"][k] = 0.0
        if not keys_free:
            pinned["omega3"][k] = True
            th["omega3"][k] = 0.0
        omega, gaps = _fit_stage_working_set(
            v, y, task_skew, censored, th["omega2"][k], scale0, skew_free, keys, keys_free)
        th["omega0"][k], th["omega1"][k], th["omega2"][k], th["omega3"][k] = omega
        sigma_residuals.append(gaps)

    if sigma_residuals:
        pooled = np.concatenate(sigma_residuals)
        if pooled.size > 1:
            th["sigma_W"] = np.array(max(float(np.std(pooled)), SIGMA_FLOOR))


def observed_pressure(data: FitData, th: dict) -> np.ndarray:
    """rho per stage execution, from observed V and n but fitted W and C.

    Observed W is capped once a stage spills, which is exactly when rho matters, so the
    fitted working set stands in for it (with the same reasoning for evicted cache).
    """
    xp = array_namespace(*th.values())
    r = data.r
    W = working_set_rows(data, th)
    C = cached_per_executor(data, th)[r]
    return xp.asarray(tier2.memory_pressure(concurrent_rows(data), W, C, data.x["U_e"][r]))


def concurrent_rows(data: FitData) -> np.ndarray:
    """Each stage execution's tasks at once per executor, from its observed task count."""
    r = data.r
    return tier2.concurrent_tasks(data.n, data.x["c_e"][r], data.x["m"][r], data.x["e"][r])


def working_set_rows(data: FitData, th: dict):
    """Fitted W per stage execution, from observed V and n."""
    r, k = data.r, data.k
    return tier2.working_set(data.V_in, data.n, data.x["skew"][r], th["omega0"][k],
                             th["omega1"][k], th["omega2"][k], th["omega3"][k],
                             data.x["dr"][r])


def regime_inputs(data: FitData, th: dict, rho=None) -> dict:
    """The dimensionless inputs of the regime expressions, per stage execution."""
    r = data.r
    xp = array_namespace(*th.values())
    rho = observed_pressure(data, th) if rho is None else rho
    # Floored as tier2's mechanisms floor it: a stage with no working set (rho = 0, 216
    # of 1,088 GC rows) otherwise reads log(rho) as log(1e-300).
    rho = xp.maximum(rho, tier2.MIN_PRESSURE)
    C = cached_per_executor(data, th)[r]
    return {"rho": rho, "rho_c": C / data.x["U_e"][r], "skew": data.x["skew"][r],
            "heap": data.x["M_e"][r] / xp.maximum(th["M_base"], 1.0)}


def cached_per_executor(data: FitData, th: dict):
    if not data.job.cached:
        return np.zeros(data.n_runs)
    xp = array_namespace(*th.values())
    log_total = tier1.log_volume(th["a_c"], th["b_c"], th["phi_c"], data.x["log_s"], data.x["z"])
    return xp.exp(log_total) / (data.x["m"] * data.x["e"])


def recompute_fraction(data: FitData, th: dict):
    """Share of cached partitions recomputed, per stage execution."""
    reads = data.job.static["reads_cache"][data.k]
    C = cached_per_executor(data, th)[data.r]
    return reads * tier2.h(C / data.x["U_e"][data.r], th["tau"])


def spill_amount_rows(data: FitData, rho: np.ndarray) -> np.ndarray:
    """Spilled stage executions that a spill-amount expression is fitted to: those at rho > 1.

    Amount forms are checked and used above rho = 1 only; spill at rho <= 1 (from a hot
    partition, or an underestimated W) is the threshold model's to explain. Fitting an
    amount there would read log 0 for forms that vanish at 1, such as the seed, which drags
    the constants and the noise scale.
    """
    return (data.S > 0) & (rho > 1.0)


def _fit_spill_and_gc(data: FitData, fit: ModularFit) -> None:
    th, pinned = fit.params, fit.pinned
    K = len(data.job.stages)
    rho = observed_pressure(data, th)
    st = data.job.static
    base = np.where(st["writes_shuffle"][data.k] > 0, data.V_sh, data.V_in)
    spilled = data.S > 0
    fit.diagnostics["spill_observed"] = bool(spilled.any())

    spill_forms = fit.forms.expressions(lib.SPILL)
    if spilled.any() and spill_forms:
        _fit_spill_threshold(data, fit, rho, spilled)
        amount = spill_amount_rows(data, rho)
        fit.diagnostics["spill_rows_below_threshold"] = int((spilled & ~amount).sum())
        if amount.any():
            log_y = np.log(data.S[amount] / np.maximum(base[amount], 1.0))
            _fit_regime(data, fit, lib.SPILL, spill_forms, amount, log_y, rho)
    elif spilled.any():
        # Without both outcomes the threshold is not identifiable, only the amount is.
        tau_free = (~spilled).any()
        amount_rows = spill_amount_rows(data, rho)
        fit.diagnostics["spill_rows_below_threshold"] = int((spilled & ~amount_rows).sum())
        seen = np.isin(np.arange(K), data.k[amount_rows])
        tau_prior = float(np.log(th["tau"]))

        def residual(theta):
            tau = np.exp(theta[0])
            lam = np.exp(theta[1:])
            amount = np.maximum(tier2.spill_amount(rho, lam[data.k], base), 1.0)
            gap = (np.log(data.S[amount_rows]) - np.log(amount[amount_rows]))
            p = np.clip(tier2.spill_probability(rho, tau), 1e-9, 1.0 - 1e-9)
            deviance = -(np.where(spilled, np.log(p), np.log(1.0 - p)))
            # Runs either side of rho = 1 separate perfectly, which would send tau to zero.
            return np.concatenate([gap, np.sqrt(deviance), [0.1 * (theta[0] - tau_prior)]])

        start = np.concatenate([[np.log(th["tau"])], np.log(np.maximum(th["lam"], 1e-3))])
        lower = np.concatenate([[np.log(0.01) if tau_free else start[0] - 1e-9],
                                np.full(K, -12.0)])
        upper = np.concatenate([[np.log(2.0) if tau_free else start[0] + 1e-9], np.full(K, 6.0)])
        result = least_squares(residual, start, bounds=(lower, upper), method="trf")
        th["tau"] = np.array(float(np.exp(result.x[0])))
        lam = np.exp(result.x[1:])
        # Stages that never spilled above rho = 1 borrow the job's typical spill rate.
        if seen.any():
            th["lam"] = np.where(seen, lam, float(np.median(lam[seen])))
        pinned["tau"] = np.array(not tau_free)
        gaps = residual(result.x)[: int(amount_rows.sum())]
        if gaps.size > 1:
            th["sigma_S"] = np.array(max(float(np.std(gaps)), SIGMA_FLOOR))
    else:
        pinned["tau"] = np.array(True)

    observed = data.g > 0
    gc_forms = fit.forms.expressions(lib.GC)
    if gc_forms and observed.any():
        g = np.clip(data.g[observed], 1e-6, 1.0 - 1e-6)
        _fit_regime(data, fit, lib.GC, gc_forms, observed, np.log(g / (1.0 - g)), rho)
        return
    if not observed.any():
        th["gamma0"][:] = -8.0
        pinned["gamma0"][:] = True
        for name in ("gamma1", "gamma2", "g_max"):
            pinned[name] = np.array(True)
        return

    M_e = data.x["M_e"][data.r][observed]
    rows_rho = rho[observed]
    rows_k = data.k[observed]
    log_g = np.log(data.g[observed])

    def gc_residual(theta):
        gamma0, gamma1, gamma2, g_max = theta[:K], theta[K], theta[K + 1], theta[K + 2]
        predicted = tier2.gc_fraction(rows_rho, M_e, gamma0[rows_k], gamma1, gamma2, g_max)
        gap = log_g - np.log(np.maximum(predicted, LOG_EPS))
        # Weak pull to the defaults: gamma_1 and g_max are unidentified until GC nears its cap.
        return np.concatenate([gap, [0.02 * (gamma1 - 2.0), 0.02 * gamma2, 0.2 * (g_max - 0.5)]])

    start = np.concatenate([th["gamma0"], [th["gamma1"], th["gamma2"], th["g_max"]]])
    lower = np.concatenate([np.full(K, -30.0), [0.0, -5.0, 0.02]])
    upper = np.concatenate([np.full(K, 15.0), [20.0, 5.0, 0.98]])
    result = least_squares(gc_residual, start, bounds=(lower, upper), method="trf")
    th["gamma0"] = result.x[:K]
    th["gamma1"], th["gamma2"], th["g_max"] = (np.array(v) for v in result.x[K:K + 3])
    gaps = gc_residual(result.x)[: observed.sum()]
    if gaps.size > 1:
        th["sigma_g"] = np.array(max(float(np.std(gaps)), SIGMA_FLOOR))


def _fit_spill_threshold(data: FitData, fit: ModularFit, rho, spilled) -> None:
    """tau from the zero-inflation part alone, when an expression models the amount."""
    th = fit.params
    if spilled.all():
        fit.pinned["tau"] = np.array(True)
        return
    tau_prior = float(np.log(th["tau"]))

    def residual(theta):
        p = np.clip(tier2.spill_probability(rho, np.exp(theta[0])), 1e-9, 1.0 - 1e-9)
        deviance = -np.where(spilled, np.log(p), np.log(1.0 - p))
        return np.concatenate([np.sqrt(deviance), [0.1 * (theta[0] - tau_prior)]])

    result = least_squares(residual, [tau_prior], bounds=(np.log(0.01), np.log(2.0)))
    th["tau"] = np.array(float(np.exp(result.x[0])))


def _fit_regime(data: FitData, fit: ModularFit, node: str, expressions, rows, y, rho) -> None:
    """Constants of every retained expression, per stage, from rows in the target space.

    Every form gets constants so that a single fit can serve any draw's form; only the chosen
    form's constants are left free for NUTS. Stages without rows borrow the median constants.
    """
    th, pinned = fit.params, fit.pinned
    name = f"c_{node}"
    inputs = regime_inputs(data, th, rho)
    chosen = int(th[f"form_{node}"])
    stages = data.k[rows]
    gaps = []
    for j, expr in enumerate(expressions):
        seen = []
        for k in range(len(data.job.stages)):
            mask = stages == k
            if not mask.any():
                continue
            subset = {key: np.asarray(value)[rows][mask] for key, value in inputs.items()}
            constants, residual = fit_constants(expr, subset, y[mask])
            th[name][k, j] = constants
            seen.append(k)
            if j == chosen:
                gaps.append(residual)
                pinned[name][k, j, list(expr.constant_indices)] = False
        if seen:
            median = np.median(th[name][seen, j], axis=0)
            for k in set(range(len(data.job.stages))) - set(seen):
                th[name][k, j] = median
    if gaps:
        pooled = np.concatenate(gaps)
        outside = np.abs(pooled) >= NONFINITE_GAP
        fit.diagnostics[f"{node}_rows_outside_form"] = int(outside.sum())
        pooled = pooled[~outside]
        sigma = "sigma_S" if node == lib.SPILL else "sigma_g"
        if pooled.size > 1:
            th[sigma] = np.array(max(float(np.std(pooled)), SIGMA_FLOOR))


def _bandwidths(data: FitData):
    x = data.x
    return tier3.effective_bandwidths(
        x["B_disk"], x["B_net"], x["beta_d"], x["beta_n"], x["L_disk"], x["L_net"],
        x["queueing"])


def _speed(data: FitData):
    x = data.x
    return tier3.compute_speed(x["kappa"], x["beta_c"], x["L_node"], x["queueing"])


def task_features_rows(data: FitData, th: dict, rows=None):
    """Per-task features of the sampled tasks (all, or a boolean subset)."""
    rows = np.ones(data.t_k.size, dtype=bool) if rows is None else rows
    B_disk, B_net = _bandwidths(data)
    r_row = recompute_fraction(data, th)
    t_r, t_row = data.t_r[rows], data.t_row[rows]
    return tier3.task_features(
        data.t_v_in[rows], data.t_v_sh[rows], data.t_spill[rows], data.g[t_row], r_row[t_row],
        data.x["m"][t_r], B_disk[t_r], B_net[t_r], data.t_first[rows])


MEAN_PASSES = 3


def mean_nnls(design, y, scale, passes=MEAN_PASSES, floor=1e-3):
    """NNLS for E[y] with error relative to the fitted mean (a gamma-GLM working weight).

    Starts from error relative to ``scale`` and reweights by the prediction. Runtimes add
    up, so the mean is what matters; error relative to each observation would pull the
    fit toward the short ones when the outcome is bimodal, as a join's scans are when
    either may run first and pay the JVM warm-up.
    """
    solution = np.zeros(design.shape[1])
    for _ in range(passes):
        scaled = design / scale[:, None]
        norm = np.maximum(np.linalg.norm(scaled, axis=0), 1e-30)
        solution = nnls(scaled / norm, y / scale)[0] / norm
        scale = np.maximum(design @ solution, floor * np.mean(y))
    return solution


def _fit_runtime(data: FitData, fit: ModularFit) -> None:
    """Per-task terms from task durations, then theta_0 with the coordination terms shared."""
    th = fit.params
    K = len(data.job.stages)
    B_disk, B_net = _bandwidths(data)
    speed = _speed(data)
    r_row = recompute_fraction(data, th)
    specs = param_specs(data.job)

    for k in range(K):
        rows = data.t_k == k
        if not rows.any():
            _fit_stage_nnls(data, fit, k)
            continue
        t_r = data.t_r[rows]
        features = task_features_rows(data, th, rows)
        names = [n for n, p in tier3.TASK_PARAMS.items() if not fit.off[p][k]]
        y = data.t_duration[rows]
        design = np.column_stack([
            features[n] * (speed[t_r] if n in tier3.SPEED_SCALED else 1.0) for n in names])
        # Stage time and busy slot-time sum task durations, so the mean task must be right.
        solution = mean_nnls(design, y, y)
        for column, name in enumerate(names):
            param = tier3.TASK_PARAMS[name]
            if np.any(design[:, column]):
                th[param][k] = solution[column]
            elif name == "recompute":
                th[param][k] = th["theta1"][k]
            else:
                # A column that was all zeros says nothing, so its default stands, not zero.
                th[param][k] = specs[param].default
        fit.pinned["theta_r"][k] = not data.job.stages[k].reads_cache or fit.off["theta_r"][k]

    th["theta4"] = np.minimum(th["theta4"], SPILL_COST_MAX)
    _fit_stage_overheads(data, fit, r_row, B_disk, B_net, speed)


# Upper bound on theta_4, the time per spilled byte over the disk's byte time. Within a
# stage, the tasks that spill are its largest, and on Phase A step 2's tiny spills a fixed
# cost per spilling task looks like a cost per byte: query 25's joins took theta_4 = 40-65
# from 0.1 GiB of spill (stage +0.2 s, run unchanged), and predicted 16-40% slowdowns on
# 5-10 GiB at full size where its stages took 2-4% longer. Spilling a byte costs at most
# writing it, merging it and reading it back: a few disk passes (Sort fitted 3.8).
SPILL_COST_MAX = 4.0


def _fit_stage_nnls(data: FitData, fit: ModularFit, k: int) -> None:
    """Six-column NNLS for a stage with no task metrics, such as a historical run."""
    th = fit.params
    rows = data.k == k
    r = data.r[rows]
    B_disk, B_net = _bandwidths(data)
    design = tier3.nnls_features(
        data.V_in[rows], data.V_sh[rows], data.S[rows], data.g[rows], data.n[rows],
        data.x["N"][r], data.x["m"][r], B_disk[r], B_net[r])
    y = data.T_k[rows]
    scaled = design / y[:, None]
    norm = np.maximum(np.linalg.norm(scaled, axis=0), 1e-30)
    solution = nnls(scaled / norm, np.ones_like(y))[0] / norm
    th["theta1"][k], th["theta4"][k], th["theta5"][k] = solution[[1, 4, 5]]
    th["theta_r"][k] = solution[1]


def _fit_stage_overheads(data: FitData, fit: ModularFit, r_row, B_disk, B_net, speed) -> None:
    """theta_0 and the straggler term per stage, with the coordination terms shared."""
    th = fit.params
    K = len(data.job.stages)
    r, k = data.r, data.k
    stage_params = {name: th[name][k] for name in tier3.TASK_PARAMS.values()}
    terms = tier3.runtime_terms(
        data.V_in, data.V_sh, data.S, data.g, r_row, data.n, data.x["N"][r], data.x["m"][r],
        B_disk[r], B_net[r], stage_params | {"theta0": 0.0}, speed[r], data.x["skew"][r])
    # Known given the task terms: theta_skew is left out, so the straggler term is the
    # recompute tail alone.
    wave_time = sum(terms[name] for name in tier3.TASK_PARAMS) + terms["straggler"]
    y = data.T_k - wave_time
    m = data.x["m"][r]

    straggler = speed[r] * data.x["skew"][r] * data.V_in / data.n / (1.0 - data.g)
    straggler_free = np.array([not fit.off["theta_skew"][i] for i in range(K)])
    straggler_columns = np.eye(K)[k][:, straggler_free] * straggler[:, None]
    coordination = [name for name, param in tier3.COORDINATION_PARAMS.items()
                    if not fit.off[param]]
    features = {"log_m": np.log(m), "m": m, "m_log_m": m * np.log(m), "m2": m * m}
    coordination_columns = np.column_stack([features[n] for n in coordination]) \
        if coordination else np.zeros((len(y), 0))
    if np.ptp(m) < 1e-9:
        # With one machine count, coordination terms cannot be told from theta_0.
        coordination_columns = np.zeros_like(coordination_columns)
    design = np.column_stack([np.eye(K)[k], straggler_columns, coordination_columns])
    # Relative to the fitted stage time (wave_time is known, so it joins the scale).
    scale = data.T_k
    for _ in range(MEAN_PASSES):
        scaled = design / scale[:, None]
        norm = np.maximum(np.linalg.norm(scaled, axis=0), 1e-30)
        solution = nnls(scaled / norm, y / scale)[0] / norm
        scale = np.maximum(wave_time + design @ solution, 1e-3)
    th["theta0"] = solution[:K]
    th["theta_skew"][straggler_free] = solution[K:K + straggler_free.sum()]
    for name, value in zip(coordination, solution[K + straggler_free.sum():], strict=True):
        th[tier3.COORDINATION_PARAMS[name]] = np.array(value)

    predicted = (wave_time + th["theta0"][k] + th["theta_skew"][k] * straggler
                 + tier3.coordination(m, th))
    fit.diagnostics["stage_log_residuals"] = np.log(data.T_k) - np.log(predicted)
    th["theta_drv"] = np.array(max(float(np.median(data.T - data.makespans())), 0.0))


def _fit_memory_base(data: FitData, fit: ModularFit) -> None:
    """M_base from the plugin's measurements, then the garbage and the cap from the peaks.

    M_peak = min(M_e + M_cap_offset, M_base + live + M_garbage (s_exec / 1 GiB)^beta_garbage),
    with live = min(U_e, max_k c_e W_k + C) from the working-set fit. M_base is the median
    of the job's measurements, or UNMEASURED_M_BASE without any (leases 1-3), and is
    pinned: the joint and Bayesian fits keep it. Until December 2026 an unmeasured M_base
    took the whole excess, garbage included. The other three come from one least-squares
    fit on the log peaks with weak priors on beta_garbage and M_cap_offset; the cap's
    offset moves from zero only where a run's peak is held below the garbage's growth.
    sigma_M is the log residuals' spread.
    """
    th, pinned = fit.params, fit.pinned
    measured = data.M_base_measured[np.isfinite(data.M_base_measured)] \
        if data.M_base_measured.size else np.empty(0)
    th["M_base"] = np.array(float(np.median(measured)) if measured.size else UNMEASURED_M_BASE)
    pinned["M_base"] = np.array(True)
    observed = data.M_peak > 0
    if not observed.any():
        for name in ("M_garbage", "beta_garbage", "M_cap_offset", "gamma_garbage"):
            pinned[name] = np.array(True)
        return
    if not data.job.cached:
        pinned["gamma_garbage"] = np.array(True)
    W = working_set_rows(data, th)
    largest = np.zeros(data.n_runs)
    np.maximum.at(largest, data.r, W * concurrent_rows(data))
    C = cached_per_executor(data, th)
    live = np.minimum(tier3.live_bound(data.x["M_e"]), largest + C)
    floor = (float(th["M_base"]) + live)[observed]
    M_e = data.x["M_e"][observed]
    volume = np.maximum(data.x["s_exec"][observed], 1.0) / GiB
    evicted = (float(data.job.cached) * tier2.excess(C / data.x["U_e"]))[observed]
    largest_executor = data.x["largest_executor"][observed]
    peak = data.M_peak[observed]

    def garbage(z):
        log_scale, beta, _, gamma = z
        return (np.exp(log_scale) * volume**beta * (1.0 + gamma * evicted)
                * largest_executor)

    # The cap's offset is in GiB: in bytes, a finite-difference step at zero moves nothing.
    def predicted(z):
        return np.minimum(M_e + z[2] * GiB, floor + garbage(z))

    def residuals(z):
        gaps = np.log(peak) - np.log(np.maximum(predicted(z), 1.0))
        return np.concatenate([
            gaps / PEAK_LOG_SCALE,
            [(z[1] - BETA_GARBAGE_PRIOR[0]) / BETA_GARBAGE_PRIOR[1]],
            [(z[2] * GiB - CAP_OFFSET_PRIOR[0]) / CAP_OFFSET_PRIOR[1]],
            [(z[3] - GAMMA_GARBAGE_PRIOR[0]) / GAMMA_GARBAGE_PRIOR[1]],
        ])

    # Start from the runs far below their heap, where the cap cannot bind.
    free = peak < 0.5 * M_e
    excess = np.maximum((peak - floor)[free] if free.any() else peak - floor, MiB)
    start = np.log(float(np.median(excess / np.sqrt(volume[free] if free.any() else volume))))
    low, high = np.log(MiB), np.log(1024 * GiB)

    def solve(rows):
        """The four constants, fitted on the observed runs ``rows`` selects."""
        def kept(z):
            return residuals_on(z, rows)
        # gamma_garbage is held at zero where nothing is evicted (no cache, no pressure).
        gamma_high = 10.0 if evicted[rows].any() else 1e-9
        return least_squares(
            kept, [float(np.clip(start, low + 1, high - 1)), BETA_GARBAGE_PRIOR[0], 0.0, 0.0],
            bounds=([low, 0.0, -0.9 * float(M_e.min()) / GiB, 0.0],
                    [high, 1.0, 4.0, gamma_high])).x

    def residuals_on(z, rows):
        full = residuals(z)
        return np.concatenate([full[:peak.size][rows], full[peak.size:]])

    z = solve(np.ones(peak.size, dtype=bool))
    log_scale, beta, offset, gamma = z
    th["M_garbage"] = np.array(float(np.exp(log_scale)))
    th["beta_garbage"] = np.array(float(beta))
    th["M_cap_offset"] = np.array(float(offset) * GiB)
    th["gamma_garbage"] = np.array(float(gamma) if evicted.any() else 0.0)
    gaps = np.log(peak) - np.log(np.maximum(predicted(z), 1.0))
    dof = max(gaps.size - 3 - int(evicted.any()), 1)
    in_sample = float(np.sqrt(np.sum(gaps**2) / dof))
    held_out = _peak_held_out_gaps(data, observed, peak, solve, predicted)
    out_of_sample = float(np.sqrt(np.mean(held_out**2))) if held_out.size else 0.0
    th["sigma_M"] = np.array(max(in_sample, out_of_sample, PEAK_SIGMA_FLOOR))
    fit.diagnostics["memory_capped_runs"] = int(np.sum(M_e + offset * GiB < floor + garbage(z)))
    fit.diagnostics["memory_sigma"] = {"in_sample": in_sample, "out_of_sample": out_of_sample}


# What makes two runs one configuration, for leaving configurations out.
CONFIGURATION = ("s", "m", "e", "c_e", "M_e", "f_spark")


def _peak_held_out_gaps(data: FitData, observed, peak, solve, predicted) -> np.ndarray:
    """Log gaps of each configuration's peaks, predicted from a fit without it.

    The in-sample spread understated the error at new configurations: 90% intervals from
    it covered 44-70% of the development runs' peaks. Configurations, not runs, are left
    out, so a replicate cannot stand in for its twin.
    """
    keys = np.column_stack([data.x[name] for name in CONFIGURATION])[observed]
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.ravel()
    if np.unique(group).size < 3:
        return np.empty(0)
    gaps = np.empty(peak.size)
    for g in np.unique(group):
        out = group == g
        z = solve(~out)
        gaps[out] = np.log(peak[out]) - np.log(np.maximum(predicted(z)[out], 1.0))
    return gaps


# Rows of the pooled stage-time spread each stage's own spread is shrunk toward: a stage
# seen in a few runs takes mostly the pooled value.
STAGE_SIGMA_PRIOR_ROWS = 5.0


def stage_sigmas(within: np.ndarray, k: np.ndarray, K: int, pooled: float,
                 K_eff: float) -> np.ndarray:
    """Each stage's log stage-time spread per execution, shrunk toward ``pooled``.

    ``within`` are stage log residuals less their run's mean; removing the mean takes
    1/K_eff of each row's variance, which the divisor gives back. One shared value let a
    job's noisiest small stages set the noise of its large ones.
    """
    sigma = np.empty(K)
    for stage in range(K):
        rows = within[k == stage]
        n = rows.size
        spread = np.sum(rows**2) / max(n * (1.0 - 1.0 / K_eff), 1.0) if n else pooled**2
        sigma[stage] = np.sqrt((n * spread + STAGE_SIGMA_PRIOR_ROWS * pooled**2)
                               / (n + STAGE_SIGMA_PRIOR_ROWS))
    return np.maximum(sigma, SIGMA_FLOOR)


def _fit_noise(data: FitData, fit: ModularFit) -> None:
    th = fit.params
    residuals = fit.diagnostics.pop("stage_log_residuals")
    run_mean = np.zeros(data.n_runs)
    counts = np.bincount(data.r, minlength=data.n_runs)
    np.add.at(run_mean, data.r, residuals)
    run_mean /= np.maximum(counts, 1)
    within = residuals - run_mean[data.r]
    K_eff = max(float(np.mean(counts)), 1.0)
    dof = max(within.size - data.n_runs, 1)
    sigma_T = float(np.sqrt(np.sum(within**2) / dof))
    th["sigma_T"] = stage_sigmas(within, data.k, len(data.job.stages), sigma_T, K_eff)
    # Correlated stage residuals identify the per-run effect.
    between = float(np.var(run_mean)) - sigma_T**2 / K_eff
    th["sigma_eta"] = np.array(max(np.sqrt(max(between, 0.0)), SIGMA_FLOOR))

    volume_gaps = []
    for name, observed in (("in", data.V_in), ("sh", data.V_sh)):
        rows = observed > 0
        fitted = tier1.log_volume(th[f"a_{name}"][data.k[rows]], th[f"b_{name}"][data.k[rows]],
                                  th[f"phi_{name}"][data.k[rows]], data.x["log_s"][data.r[rows]],
                                  data.x["z"][data.r[rows]])
        volume_gaps.append(np.log(observed[rows]) - fitted)
    gaps = np.concatenate(volume_gaps)
    if gaps.size > 2:
        th["sigma_V"] = np.array(max(float(np.std(gaps)), SIGMA_FLOOR))

    if data.t_duration.size > 2:
        speed = _speed(data)
        t_k, t_r = data.t_k, data.t_r
        features = task_features_rows(data, th)
        stage_params = {p: th[p][t_k] for p in tier3.TASK_PARAMS.values()}
        predicted = tier3.task_cost(features, stage_params, speed[t_r])
        gap = np.log(data.t_duration) - np.log(np.maximum(predicted, 1e-9))
        th["sigma_task"] = np.array(max(float(np.std(gap)), SIGMA_FLOOR))

    if data.n_runs > 1:
        gap = np.log(data.T) - np.log(data.makespans() + th["theta_drv"])
        th["sigma_job"] = np.array(max(float(np.std(gap)), SIGMA_FLOOR))


def model_checks(data: FitData, th: dict, forms: Forms | None = None) -> dict:
    """Stages over the MAPE limit, and theta_1 values that are physically implausible."""
    from tcpp.query.forward import Posterior, run

    post = Posterior.from_point(data.job, th, data.hardware, forms=forms)
    out = run(post, data.cfgs, n_samples=1, noise=False)
    predicted = out["T_k"][:, 0]
    observed = data.stage_run_mean(data.T_k)
    with np.errstate(invalid="ignore", divide="ignore"):
        errors = np.abs(predicted - observed) / observed
    mape = np.nanmean(errors, axis=0)
    signatures = [s.signature for s in data.job.stages]
    implausible = []
    for k, signature in enumerate(signatures):
        theta1 = float(th["theta1"][k])
        if theta1 > 0 and not THROUGHPUT_RANGE[0] <= 1.0 / theta1 <= THROUGHPUT_RANGE[1]:
            implausible.append(signature)
    return {
        "stage_mape": dict(zip(signatures, mape.tolist(), strict=True)),
        "stages_over_mape_limit": [s for s, e in zip(signatures, mape, strict=True)
                                   if e > MAPE_LIMIT],
        "implausible_theta1": implausible,
    }


def fit_interference(
    solo_T: np.ndarray,
    shared_T: np.ndarray,
    L_node: np.ndarray,
    L_net: np.ndarray,
    L_disk: np.ndarray,
    form: str = "linear",
) -> dict[str, float]:
    """beta_c, beta_n, beta_d from solo/co-located calibration pairs of one configuration.

    Treats the slowdown of a pair as additive in the loads, which holds to first order and
    is enough to anchor the betas. NNLS keeps them non-negative. For the linear form the
    slowdown is 1 + sum beta L; for the queueing form it is 1 / (1 - sum beta L), so
    1 - solo / shared is linear in the loads.
    """
    ratio = np.asarray(shared_T) / np.asarray(solo_T)
    target = ratio - 1.0 if form == "linear" else 1.0 - 1.0 / ratio
    design = np.column_stack([L_node, L_net, L_disk])
    norm = np.maximum(np.linalg.norm(design, axis=0), 1e-30)
    beta = nnls(design / norm, target)[0] / norm
    return {"beta_c": float(beta[0]), "beta_n": float(beta[1]), "beta_d": float(beta[2])}


MIN_INTERFERENCE_PAIRS = 3


def predicted_slowdown(betas: dict, L_node, L_net, L_disk, form: str) -> np.ndarray:
    load = (betas["beta_c"] * np.asarray(L_node) + betas["beta_n"] * np.asarray(L_net)
            + betas["beta_d"] * np.asarray(L_disk))
    if form == "linear":
        return 1.0 + load
    return 1.0 / np.maximum(1.0 - load, tier3.MIN_SHARE)


def select_interference(solo_T, shared_T, L_node, L_net, L_disk) -> dict:
    """Linear or queueing slowdown, chosen on the calibration pair with the highest load.

    Fitting on the lighter pairs and predicting the heaviest is the forward-chaining rule
    applied to load. Below MIN_INTERFERENCE_PAIRS pairs the linear reference form stands.
    """
    solo_T, shared_T = np.asarray(solo_T, float), np.asarray(shared_T, float)
    loads = [np.asarray(v, float) for v in (L_node, L_net, L_disk)]
    if solo_T.size < MIN_INTERFERENCE_PAIRS:
        return {"form": "linear", "fallback": True,
                **fit_interference(solo_T, shared_T, *loads, form="linear")}
    total = sum(v / max(float(np.max(v)), 1e-30) for v in loads)
    held = total >= total.max() * (1 - 1e-9)
    errors = {}
    for form in ("linear", "queueing"):
        betas = fit_interference(solo_T[~held], shared_T[~held], *(v[~held] for v in loads),
                                 form=form)
        predicted = solo_T[held] * predicted_slowdown(betas, *(v[held] for v in loads), form)
        errors[form] = float(np.mean((np.log(predicted) - np.log(shared_T[held])) ** 2))
    # Ties go to the reference form.
    form = "queueing" if errors["queueing"] < errors["linear"] else "linear"
    return {"form": form, "fallback": False, "held_out_error": errors,
            **fit_interference(solo_T, shared_T, *loads, form=form)}
