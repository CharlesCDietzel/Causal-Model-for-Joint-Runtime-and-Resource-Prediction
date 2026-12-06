"""Form uncertainty: stacking weights over retained forms, and draws that mix them.

Weights come from forward-chaining held-out log predictive density (Yao et al., 2018), not
leave-one-out, which would reward interpolation. Each Monte Carlo draw then picks one form per
unit with those weights. The likelihood factorizes along the graph on observed parents, so a
unit's parameters can be taken from a fit that used its chosen form while the other units
keep their top form.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from tscm.forms import library as lib
from tscm.forms.catalog import Forms, Unit, UnitKey
from tscm.model import Job

SIGMA_FLOOR = 1e-3


def log_densities(errors: np.ndarray) -> np.ndarray:
    """Gaussian log density of held-out log errors, (rows, forms), each form with its own sigma."""
    errors = np.asarray(errors, dtype=float)
    sigma = np.maximum(np.sqrt(np.mean(errors**2, axis=0)), SIGMA_FLOOR)
    return -0.5 * (errors / sigma) ** 2 - np.log(sigma) - 0.5 * np.log(2.0 * np.pi)


def stacking_weights(log_density: np.ndarray) -> np.ndarray:
    """Simplex weights maximizing sum_i log sum_k w_k p_k(y_i)."""
    log_density = np.asarray(log_density, dtype=float)
    K = log_density.shape[1]
    if K == 1:
        return np.ones(1)

    def objective(free):
        log_w = free - logsumexp(free)
        return -float(np.sum(logsumexp(log_density + log_w, axis=1)))

    result = minimize(objective, np.zeros(K), method="L-BFGS-B")
    return softmax(result.x)


def unit_slices(job: Job, forms: Forms, unit: Unit) -> list[tuple[str, tuple]]:
    """(parameter, index) pairs a unit owns in a job's parameter table."""
    names = lib.UNIT_PARAMS[unit.node]
    if unit.node not in lib.STAGE_SCOPED:
        return [(name, ()) for name in names]
    stages = [k for k, s in enumerate(job.stages)
              if forms.unit_type(s.stage_type, job.family) == unit.op_type]
    return [(name, (k,)) for name in names for k in stages]


def mix(base, alternatives: dict[UnitKey, list], n_draws: int = 1000, seed: int = 0):
    """A Posterior whose draws mix forms unit by unit.

    ``base`` was fitted with every unit at its top form. ``alternatives[key][j]`` was fitted
    with unit ``key`` at form j + 1. The result keeps every component for the guards.
    """
    from tscm.query.forward import Posterior

    rng = np.random.default_rng(seed)
    forms = base.forms
    pick = rng.integers(0, base.n_draws, n_draws)
    samples = {name: np.array(values[pick], copy=True) for name, values in base.samples.items()}
    components: dict[UnitKey, list] = {}
    for key, posts in alternatives.items():
        unit = forms.unit(*key)
        components[key] = [base, *posts]
        weights = np.array([f.weight for f in unit.forms[: len(posts) + 1]])
        chosen = rng.choice(len(weights), size=n_draws, p=weights / weights.sum())
        for j, post in enumerate(posts, start=1):
            rows = np.flatnonzero(chosen == j)
            if rows.size == 0:
                continue
            source = rng.integers(0, post.n_draws, rows.size)
            for name, index in unit_slices(base.job, forms, unit):
                target = samples[name]
                target[(rows, *index)] = post.samples[name][(source, *index)]
    diagnostics = {**base.diagnostics, "stacked_units": [list(k) for k in alternatives]}
    return Posterior(base.job, samples, base.hardware, diagnostics, forms, components)


def fit_stacked(data, forms: Forms, bayes: bool = False, n_draws: int = 1000, seed: int = 0,
                **nuts):
    """Fit the top forms, then each alternative of each stackable unit, and mix the draws.

    That is 1 + sum over units of (forms - 1) fits, rather than one per combination.
    With ``bayes`` each fit is a NUTS run; otherwise point estimates.
    """
    from tscm.fit.modular import fit_modular
    from tscm.query.forward import Posterior

    def fitted(choice):
        fit = fit_modular(data, forms, choice)
        if bayes:
            from tscm.fit.bayes import fit_bayes

            return fit_bayes(data, fit, seed=seed, **nuts)
        return Posterior.from_point(data.job, fit.params, data.hardware, forms,
                                    **fit.diagnostics)

    base = fitted({})
    relevant = {(s.stage_type if forms.group_by == "operator" else data.job.family)
                for s in data.job.stages}
    alternatives = {}
    for unit in forms.stackable():
        if unit.node in lib.STAGE_SCOPED and unit.op_type not in relevant:
            continue
        alternatives[unit.key] = [fitted({unit.key: j}) for j in range(1, len(unit.forms))]
    if not alternatives:
        return replace(base, forms=forms)
    return mix(base, alternatives, n_draws, seed)


def form_disagreement(post, cfg, n_samples: int = 200, seed: int = 0) -> list[dict]:
    """Units whose retained forms' P50 runtimes differ by more than the top form's interval.

    Each component is run alone, so the comparison is between pure forms, not mixtures.
    """
    from tscm.query.forward import run

    report = []
    for key, components in post.components.items():
        runtimes = [run(c, [cfg], n_samples, seed)["T"][0] for c in components]
        p50 = [float(np.median(t)) for t in runtimes]
        low, high = np.quantile(runtimes[0], [0.05, 0.95])
        spread = max(p50) - min(p50)
        if spread > high - low:
            report.append({"unit": key, "p50": p50, "interval": (float(low), float(high))})
    return report
