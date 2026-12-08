"""The Monte Carlo forward pass: do(x), then push parameters and noise through the graph."""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from tcpp.forms import library as lib
from tcpp.forms.catalog import REFERENCE, Forms
from tcpp.mechanisms import tier1, tier2, tier3
from tcpp.model import Config, Hardware, Job, config_arrays, stack_configs

NOISE_KEYS = ("V_in", "V_sh", "V_out", "S", "g", "T")


def _regime(expressions, index, inputs, constants):
    """The node value of the expression a draw selects, by its (float) form index."""
    values = jnp.stack([e.node(inputs, constants[:, j, :]) for j, e in enumerate(expressions)])
    return jnp.take(values, jnp.asarray(index).astype(jnp.int32), axis=0)


def stage_noise(eps, sigma, repeats):
    """Log noise on a stage's total time, from one draw ``eps`` ~ N(0, sigma) per stage.

    The fit sets stage times so that the mean is right (`modular.mean_nnls`), so the noise
    keeps the mean, exp(eps - sigma^2 / 2), where it used to keep the median: with one
    job-wide sigma of 0.69, query 25's 17 stages summed to a median 22% above its runs.
    ``sigma`` is per execution, and a stage repeated n times sums n draws, whose log
    spread is about sigma / sqrt(n).
    """
    n = jnp.maximum(repeats, 1.0)
    return eps / jnp.sqrt(n) - 0.5 * sigma**2 / n


def structural_pass(job: Job, x, th, noise=None, tasks=None, forms: Forms = REFERENCE):
    """One forward pass through the tiers for a single parameter draw.

    ``forms`` supplies the symbolic-regression expressions; library forms need nothing here,
    because absent terms have zero parameters.

    With ``noise=None`` this is the deterministic mean path, which the joint refinement
    differentiates. Passing ``noise`` adds the node noise and the zero-inflated spill draw.
    ``tasks`` overrides the predicted task counts: their ceil makes the loss discontinuous
    in V, which breaks line searches, and they are known exactly at observed configs.
    """
    st = job.static
    zero = 0.0 * x["log_s"]
    e = noise or {}
    eps = lambda key: e.get(key, zero)  # noqa: E731

    # Tier 1
    def volume(name):
        return tier1.log_volume(th[f"a_{name}"], th[f"b_{name}"], th[f"phi_{name}"],
                                x["log_s"], x["z"], th[f"sat_{name}"], x["log_dr"])

    V_in = jnp.exp(volume("in") + eps("V_in"))
    V_sh = st["writes_shuffle"] * jnp.exp(volume("sh") + eps("V_sh"))
    V_out = st["writes_output"] * jnp.exp(volume("out") + eps("V_out"))
    n = tasks if tasks is not None else tier1.tasks(
        x["scan_bytes"], x["scan_file_bytes"], x["N"], x["partition_bytes"],
        x["shuffle_partitions"], st["is_input"], st["is_shuffle"], st["fixed_tasks"])
    C_total = float(job.cached) * jnp.exp(
        tier1.log_volume(th["a_c"], th["b_c"], th["phi_c"], x["log_s"], x["z"]))

    # Tier 2
    W = tier2.working_set(V_in, n, x["skew"], th["omega0"], th["omega1"], th["omega2"],
                          th["omega3"], x["dr"])
    C = tier2.cache_per_executor(C_total, x["m"], x["e"])
    concurrent = tier2.concurrent_tasks(n, x["c_e"], x["m"], x["e"])
    rho = tier2.memory_pressure(concurrent, W, C, x["U_e"])
    base = tier2.spill_base(V_in, V_sh, st["writes_shuffle"])
    inputs = {"rho": jnp.maximum(rho, tier2.MIN_PRESSURE), "rho_c": C / x["U_e"],
              "skew": x["skew"],
              "heap": x["M_e"] / jnp.maximum(th["M_base"], 1.0)}
    spill_forms = forms.expressions(lib.SPILL)
    if spill_forms:
        amount = base * _regime(spill_forms, th["form_spill"], inputs, th["c_spill"])
    else:
        amount = tier2.spill_amount(rho, th["lam"], base)
    if noise is None:
        S = amount * tier2.spill_probability(rho, th["tau"])
    else:
        spills = e["u_spill"] < tier2.spill_probability(rho, th["tau"])
        S = spills * amount * jnp.exp(eps("S"))
    gc_forms = forms.expressions(lib.GC)
    if gc_forms:
        g = _regime(gc_forms, th["form_gc"], inputs, th["c_gc"])
    else:
        g = tier2.gc_fraction(rho, x["M_e"], th["gamma0"], th["gamma1"], th["gamma2"],
                              th["g_max"])
    g = jnp.clip(g * jnp.exp(eps("g")), 0.0, tier2.MAX_GC_FRACTION)
    # Share of cached partitions recomputed per iteration, from cache pressure.
    r = st["reads_cache"] * tier2.h(C / x["U_e"], th["tau"])

    # Tier 3
    B_disk, B_net = tier3.effective_bandwidths(
        x["B_disk"], x["B_net"], x["beta_d"], x["beta_n"], x["L_disk"], x["L_net"],
        x["queueing"])
    speed = tier3.compute_speed(x["kappa"], x["beta_c"], x["L_node"], x["queueing"])
    terms = tier3.runtime_terms(V_in, V_sh, S, g, r, n, x["N"], x["m"], B_disk, B_net, th, speed,
                                x["skew"])
    stage = zero if noise is None else stage_noise(e["T"], th["sigma_T"], x["repeats"])
    run_effect = jnp.exp(e.get("eta", zero) + stage)
    T_k = sum(terms.values()) * run_effect
    u_k = tier3.cpu_utilization(terms, T_k, n, x["N"])

    weighted = T_k * x["repeats"]
    busy = tier3.slot_time(terms, n, x["N"]) * run_effect * x["repeats"]
    T = th["theta_drv"] + job.makespan(weighted, busy)
    return {
        "T": T,
        "T_k": T_k,
        "busy": busy,
        "M_peak": tier3.peak_memory(
            th["M_base"], tier3.live_bound(x["M_e"]), concurrent, W, C,
            tier3.garbage_memory(th["M_garbage"], th["beta_garbage"], x["s_exec"],
                                 th["gamma_garbage"],
                                 float(job.cached) * tier2.excess(C / x["U_e"]),
                                 x["largest_executor"]),
            x["M_e"] + th["M_cap_offset"]) * jnp.exp(e.get("M", zero)),
        "M_req_zero_spill": tier3.zero_spill_memory(concurrent, W, C, x["f_spark"]),
        "S_total": jnp.sum(S * x["repeats"]),
        "u": jnp.sum(u_k * weighted) / jnp.sum(weighted),
        "V_in": V_in,
        "V_sh": V_sh,
        "V_out": V_out,
        "n": n,
        "W": W,
        "C": C * jnp.ones(()),
        "rho": rho,
        "S": S,
        "g": g,
        "r": r,
        "u_k": u_k,
        **{f"term_{name}": value * run_effect for name, value in terms.items()},
    }


def draw_noise(job: Job, th, key):
    K = len(job.stages)
    keys = jax.random.split(key, len(NOISE_KEYS) + 3)
    sigma = {"V_in": "sigma_V", "V_sh": "sigma_V", "V_out": "sigma_V",
             "S": "sigma_S", "g": "sigma_g", "T": "sigma_T"}
    noise = {
        name: th[sigma[name]] * jax.random.normal(keys[i], (K,))
        for i, name in enumerate(NOISE_KEYS)
    }
    noise["u_spill"] = jax.random.uniform(keys[-2], (K,))
    noise["eta"] = th["sigma_eta"] * jax.random.normal(keys[-1], ())
    # Run-level: the peak is one value per run.
    noise["M"] = th["sigma_M"] * jax.random.normal(keys[-3], ())
    return noise


_COMPILED: dict[tuple[Job, Forms, bool], object] = {}


def _compiled(job: Job, stochastic: bool, forms: Forms = REFERENCE):
    """Jitted pass over (configs, parameter draws). Keyed by job and forms, both static."""
    cached = _COMPILED.get((job, forms, stochastic))
    if cached is not None:
        return cached

    def one(x, th, key):
        noise = draw_noise(job, th, key) if stochastic else None
        return structural_pass(job, x, th, noise, forms=forms)

    over_draws = jax.vmap(one, in_axes=(None, 0, 0))
    fn = jax.jit(jax.vmap(over_draws, in_axes=(0, None, None)))
    _COMPILED[(job, forms, stochastic)] = fn
    return fn


@dataclass
class Posterior:
    """Parameter draws of shape (draws, ...), from NUTS or a single point estimate.

    ``forms`` is the catalog the draws were fitted under. Stacked posteriors mix draws fitted
    with different retained forms (see tcpp.forms.stacking); ``components`` then holds one
    posterior per (unit, form), for the form-disagreement guard.
    """

    job: Job
    samples: dict[str, np.ndarray]
    hardware: Hardware = field(default_factory=Hardware)
    diagnostics: dict = field(default_factory=dict)
    forms: Forms = REFERENCE
    components: dict = field(default_factory=dict)

    @property
    def n_draws(self) -> int:
        return len(next(iter(self.samples.values())))

    @classmethod
    def from_point(cls, job: Job, params: dict, hardware: Hardware | None = None,
                   forms: Forms | None = None, **diagnostics):
        samples = {k: np.asarray(v, dtype=float)[None] for k, v in params.items()}
        return cls(job, samples, hardware or Hardware(), diagnostics, forms or REFERENCE)

    def point(self) -> dict[str, np.ndarray]:
        return {k: np.median(v, axis=0) for k, v in self.samples.items()}


def run(
    post: Posterior,
    cfgs: list[Config],
    n_samples: int = 1000,
    seed: int = 0,
    noise: bool = True,
) -> dict[str, np.ndarray]:
    """All nodes for each config, shaped (configs, n_samples, ...).

    The same seed reuses the same draws for every config, which gives a paired comparison
    for do(x) vs do(x').
    """
    rng = np.random.default_rng(seed)
    index = rng.integers(0, post.n_draws, size=n_samples)
    draws = {k: v[index] for k, v in post.samples.items()}
    keys = jax.random.split(jax.random.PRNGKey(seed), n_samples)
    x = stack_configs([config_arrays(post.job, cfg, post.hardware) for cfg in cfgs])
    fn = _compiled(post.job, noise, post.forms)
    return {k: np.asarray(v) for k, v in fn(x, draws, keys).items()}


def summarize(values: np.ndarray) -> dict[str, float | np.ndarray]:
    """P50, P95 and the 90% interval over the draw axis (the first one)."""
    q05, q50, q95 = np.quantile(values, [0.05, 0.5, 0.95], axis=0)
    return {"p50": q50, "p95": q95, "lo": q05, "hi": q95}
