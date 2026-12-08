"""Form selection: forward-chaining scores, the one-standard-error rule, bootstrap stability.

For each unit (node and operator type) every candidate form is fitted per job on all runs but
the largest profiled input (and, separately, the largest machine count) and scored on the
runs held out. Candidates within one standard error of the best go to the smallest one, BIC
breaking ties. Resampling whole jobs 200 times gives each candidate's selection frequency;
those winning at least 10% of resamples are retained (at most 5), weighted by stacking.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from tcpp.fit.data import FitData
from tcpp.fit.modular import (
    ModularFit,
    _fit_saturating,
    _robust_loglinear,
    fit_modular,
    recompute_fraction,
)
from tcpp.forms import library as lib
from tcpp.forms.catalog import Form, Forms, Unit
from tcpp.forms.optypes import JOB_LEVEL
from tcpp.forms.stacking import log_densities, stacking_weights
from tcpp.mechanisms import tier3
from tcpp.model import MAX_FORMS

MIN_JOBS = 3
# Machine counts a job needs before its runs can judge terms in m: the machine fold holds
# out the largest count, and fitting a term in m needs two counts left. With m in {1, 2}
# the fold leaves one-machine runs only, where remote shuffle is zero and every
# coordination term is constant, so forward chaining always prefers dropping them.
MIN_MACHINE_COUNTS = 3
MIN_INSTANCES = 20
STABILITY = 0.10
BOOTSTRAP = 200
ERROR_CAP = 10.0  # a non-finite held-out log error counts as this


@dataclass
class Scored:
    """Forward-chaining result of one candidate on one job."""

    held_out: np.ndarray  # log errors on held-out rows, in a fixed row order per job
    bic: float


ScoreFn = Callable[[Hashable], Scored | None]


@dataclass
class Choice:
    winner: Hashable
    mse: dict
    se: dict


def _choose(candidates, sizes, scores, weights) -> Choice:
    """One-standard-error rule over jobs weighted by ``weights`` (bootstrap counts)."""
    mse, se, bic = {}, {}, {}
    for c in candidates:
        squared = np.concatenate([np.repeat(scores[j][c].held_out ** 2, int(w))
                                  for j, w in weights.items() if w > 0])
        mse[c] = float(np.mean(squared)) if squared.size else np.inf
        se[c] = float(np.std(squared) / np.sqrt(max(squared.size, 1)))
        bic[c] = float(sum(w * scores[j][c].bic for j, w in weights.items()))
    best = min(candidates, key=lambda c: mse[c])
    eligible = [c for c in candidates if mse[c] <= mse[best] + se[best]]
    order = {c: i for i, c in enumerate(candidates)}
    winner = min(eligible, key=lambda c: (sizes[c], bic[c], order[c]))
    return Choice(winner, mse, se)


def select_unit(
    node: str,
    op_type: str,
    candidates: Sequence[Hashable],
    sizes: dict,
    scorers: dict[str, ScoreFn],
    instances: int,
    reference: Hashable,
    make_form: Callable[..., Form],
    seed: int = 0,
    bootstrap: int = BOOTSTRAP,
) -> Unit:
    """Select the retained forms of one unit. ``scorers`` maps job id to a scoring function."""
    candidates = list(dict.fromkeys(candidates))
    scores: dict[str, dict] = {}
    for job_id, score in scorers.items():
        results = {c: score(c) for c in candidates}
        if any(r is None for r in results.values()):
            continue
        for r in results.values():
            r.held_out = np.where(np.isfinite(r.held_out),
                                  np.clip(r.held_out, -ERROR_CAP, ERROR_CAP), ERROR_CAP)
        if all(r.held_out.size for r in results.values()):
            scores[job_id] = results

    fallback = make_form(reference)
    if len(scores) < MIN_JOBS or instances < MIN_INSTANCES:
        reason = (f"{len(scores)} job(s) and {instances} stage instance(s) with held-out data; "
                  f"selection needs {MIN_JOBS} and {MIN_INSTANCES}")
        return Unit(node, op_type, (fallback,), fallback=True, reason=reason,
                    jobs=len(scores), instances=instances)

    jobs = list(scores)
    full = _choose(candidates, sizes, scores, {j: 1 for j in jobs})
    rng = np.random.default_rng(seed)
    wins: dict = {c: 0 for c in candidates}
    for _ in range(bootstrap):
        counts = rng.multinomial(len(jobs), np.full(len(jobs), 1.0 / len(jobs)))
        wins[_choose(candidates, sizes, scores, dict(zip(jobs, counts, strict=True))).winner] += 1
    frequency = {c: wins[c] / bootstrap for c in candidates}
    retained = sorted((c for c in candidates if frequency[c] >= STABILITY),
                      key=lambda c: (-frequency[c], full.mse[c]))[:MAX_FORMS]
    if not retained:
        retained = [full.winner]

    errors = np.column_stack([np.concatenate([scores[j][c].held_out for j in jobs])
                              for c in retained])
    weights = stacking_weights(log_densities(errors))
    # The top form is the one draws use most: highest stacking weight, then frequency.
    ranked = sorted(zip(retained, weights, strict=True),
                    key=lambda cw: (-round(float(cw[1]), 6), -frequency[cw[0]]))
    forms = tuple(make_form(c, weight=float(w), frequency=frequency[c], score=full.mse[c])
                  for c, w in ranked)
    return Unit(node, op_type, forms, reference_frequency=frequency.get(reference, 0.0),
                jobs=len(jobs), instances=instances)


def _term_form(terms, **values) -> Form:
    return Form(terms=frozenset(terms), **values)


# Folds


def folds(data: FitData, by_machines: bool = True) -> list[np.ndarray]:
    """Held-out run masks: the largest profiled input, then the largest machine count.

    A fold is used only if it leaves at least two runs to fit on.
    """
    result = []
    s, m = np.array([c.s for c in data.cfgs]), data.x["m"]
    axes = [s, m] if by_machines else [s]
    for values in axes:
        if np.ptp(values) <= 0:
            continue
        held = values >= values.max() * (1 - 1e-9)
        if (~held).sum() >= 2:
            result.append(held)
    return result


def _bic(errors: np.ndarray, p: int) -> float:
    n = max(errors.size, 1)
    rss = max(float(np.sum(errors**2)), 1e-12)
    return n * np.log(rss / n) + p * np.log(n)


def _relative_nnls(design, y):
    """NNLS minimizing relative error, with column normalization."""
    scaled = design / y[:, None]
    norm = np.maximum(np.linalg.norm(scaled, axis=0), 1e-30)
    return nnls(scaled / norm, np.ones_like(y))[0] / norm


def _weighted_nnls(design, target, y):
    """NNLS on (design theta - target) / y: relative error in the stage runtime y."""
    weight = 1.0 / y
    scaled = design * weight[:, None]
    norm = np.maximum(np.linalg.norm(scaled, axis=0), 1e-30)
    return nnls(scaled / norm, target * weight)[0] / norm


def _stage_rows(data: FitData, forms: Forms, op_type: str) -> np.ndarray:
    types = np.array([forms.unit_type(s.stage_type, data.job.family) == op_type
                      for s in data.job.stages])
    return types[data.k]


# Scorers for the Spark nodes. Each sees observed parents (V, S, g, n), as the modular fit
# does, so a node's form is judged on its own equation.


def _wave_features(data: FitData, fit: ModularFit) -> dict[str, np.ndarray]:
    x, r = data.x, data.r
    B_disk, B_net = tier3.effective_bandwidths(
        x["B_disk"], x["B_net"], x["beta_d"], x["beta_n"], x["L_disk"], x["L_net"],
        x["queueing"])
    speed = tier3.compute_speed(x["kappa"], x["beta_c"], x["L_node"], x["queueing"])[r]
    r_row = recompute_fraction(data, fit.params)
    w = tier3.waves(data.n, x["N"][r])
    per_task = tier3.task_features(data.V_in / data.n, data.V_sh / data.n, data.S / data.n,
                                   data.g, r_row, x["m"][r], B_disk[r], B_net[r], first=1.0 / w)
    columns = {name: w * per_task[name] * (speed if name in tier3.SPEED_SCALED else 1.0)
               for name in tier3.TASK_PARAMS}
    columns["recompute"] = columns["recompute"] + speed * per_task["compute"] * \
        tier3.recompute_tail(r_row, data.n, x["N"][r])
    columns["straggler"] = speed * x["skew"][r] * per_task["compute"]
    return columns


_TERM_COLUMN = {"compute": "compute", "task": "task", "warm": "warm", "recompute": "recompute",
                "sort": "sort",
                "spill": "spill", "shuffle_remote": "shuffle", "shuffle_local": "shuffle_local",
                "straggler": "straggler"}


def stage_runtime_scorer(data: FitData, fit: ModularFit, forms: Forms, op_type: str) -> ScoreFn:
    rows = _stage_rows(data, forms, op_type)
    columns = _wave_features(data, fit)
    coordination = tier3.coordination(data.x["m"][data.r], fit.params)
    held = folds(data)

    def score(terms) -> Scored | None:
        if not rows.any() or not held:
            return None
        names = [_TERM_COLUMN[t] for t in sorted(terms) if t in _TERM_COLUMN]
        errors, residuals = [], []
        for k in np.unique(data.k[rows]):
            stage = rows & (data.k == k)
            design = np.column_stack([np.ones(stage.sum())]
                                     + [columns[n][stage] for n in names])
            y = data.T_k[stage]
            target = y - coordination[stage]
            run_of = data.r[stage]
            for mask in held:
                test = mask[run_of]
                if test.all() or not test.any():
                    continue
                theta = _weighted_nnls(design[~test], target[~test], y[~test])
                predicted = design[test] @ theta + coordination[stage][test]
                errors.append(np.log(np.maximum(predicted, 1e-9)) - np.log(y[test]))
            theta = _weighted_nnls(design, target, y)
            predicted = design @ theta + coordination[stage]
            residuals.append(np.log(np.maximum(predicted, 1e-9)) - np.log(y))
        if not errors:
            return None
        p = len(names) + 1
        return Scored(np.concatenate(errors),
                      sum(_bic(e, p) for e in residuals))

    return score


def coordination_scorer(data: FitData, fit: ModularFit) -> ScoreFn:
    """Job-level coordination terms, with the stage terms at the fitted reference values."""
    th, r, k = fit.params, data.r, data.k
    K = len(data.job.stages)
    columns = _wave_features(data, fit)
    wave_time = sum(th[param][k] * columns[name] for name, param in tier3.TASK_PARAMS.items())
    m = data.x["m"][r]
    features = {"log_m": np.log(m), "m": m, "m_log_m": m * np.log(m), "m2": m * m}
    held = folds(data)

    def score(terms) -> Scored | None:
        if not held:
            return None
        names = sorted(terms)
        design = np.column_stack([np.eye(K)[k]] + [features[n] for n in names]) \
            if names else np.eye(K)[k]
        target = data.T_k - wave_time
        errors = []
        for mask in held:
            test = mask[r]
            train = ~test
            local = design.copy()
            if np.ptp(m[train]) < 1e-9:
                local[:, K:] = 0.0
            theta = _weighted_nnls(local[train], target[train], data.T_k[train])
            predicted = wave_time[test] + local[test] @ theta
            errors.append(np.log(np.maximum(predicted, 1e-9)) - np.log(data.T_k[test]))
        theta = _weighted_nnls(design, target, data.T_k)
        residual = np.log(np.maximum(wave_time + design @ theta, 1e-9)) - np.log(data.T_k)
        return Scored(np.concatenate(errors), _bic(residual, K + len(names)))

    return score


def working_set_scorer(data: FitData, fit: ModularFit, forms: Forms, op_type: str) -> ScoreFn:
    types = np.array([forms.unit_type(s.stage_type, data.job.family) == op_type
                      for s in data.job.stages])
    spilled = data.S > 0
    rows = (data.t_memory > 0) & types[data.t_k] & ~spilled[data.t_row]
    t_r = data.t_r
    v = data.t_v_in
    columns = {
        "base": np.ones_like(v),
        "per_task": v,
        "skew": v * data.x["skew"][t_r],
        "hash_keys": data.x["dr"][t_r] / data.n[data.t_row],
    }
    held = folds(data, by_machines=False)

    def score(terms) -> Scored | None:
        if not rows.any() or not held:
            return None
        names = sorted(terms)
        errors, residuals = [], []
        for k in np.unique(data.t_k[rows]):
            stage = rows & (data.t_k == k)
            design = np.column_stack([columns[n][stage] for n in names])
            y = data.t_memory[stage]
            for mask in held:
                test = mask[t_r[stage]]
                if test.all() or not test.any():
                    continue
                theta = _relative_nnls(design[~test], y[~test])
                errors.append(np.log(np.maximum(design[test] @ theta, 1.0)) - np.log(y[test]))
            theta = _relative_nnls(design, y)
            residuals.append(np.log(np.maximum(design @ theta, 1.0)) - np.log(y))
        if not errors:
            return None
        return Scored(np.concatenate(errors), sum(_bic(e, len(names)) for e in residuals))

    return score


def volume_scorer(data: FitData, forms: Forms, op_type: str) -> ScoreFn:
    stages = [k for k, s in enumerate(data.job.stages)
              if forms.unit_type(s.stage_type, data.job.family) == op_type]
    features = list(data.job.features)
    held = folds(data, by_machines=False)
    log_s, z, log_dr = data.x["log_s"], data.x["z"], data.x["log_dr"]

    def fit_one(terms, train, log_y, runs):
        use = [j for j, f in enumerate(features) if f"z:{f}" in terms
               and np.ptp(z[runs[train], j]) > 1e-9]
        zz = z[runs][:, use]
        a, b, phi, fixed = _robust_loglinear(log_y[train], log_s[runs[train]], zz[train],
                                             np.ones(train.sum()))
        sat = None
        if "saturation" in terms and not fixed:
            a, b, phi, sat = _fit_saturating(log_y[train], log_s[runs[train]], zz[train],
                                             log_dr[runs[train]], np.ones(train.sum()),
                                             (a, b, phi))

        def predict(mask):
            linear = a + b * log_s[runs[mask]] + zz[mask] @ phi
            return linear if sat is None else np.minimum(linear, sat + log_dr[runs[mask]])

        return predict, 2 + len(use) + (sat is not None)

    def score(terms) -> Scored | None:
        if not stages or not held:
            return None
        errors, bic = [], 0.0
        for k in stages:
            for observed in (data.V_in, data.V_sh, data.V_out):
                per_run = np.nan_to_num(data.stage_run_mean(observed))[:, k]
                runs = np.flatnonzero(per_run > 0)
                if runs.size < 3:
                    continue
                log_y = np.log(per_run[runs])
                for mask in held:
                    test = mask[runs]
                    if test.all() or not test.any() or (~test).sum() < 2:
                        continue
                    predict, _ = fit_one(terms, ~test, log_y, runs)
                    errors.append(predict(test) - log_y[test])
                everything = np.ones(runs.size, dtype=bool)
                predict, p = fit_one(terms, everything, log_y, runs)
                bic += _bic(predict(everything) - log_y, p)
        if not errors:
            return None
        return Scored(np.concatenate(errors), bic)

    return score


# Orchestration


def op_types(datasets: Sequence[FitData], forms: Forms) -> list[str]:
    seen = []
    for data in datasets:
        for s in data.job.stages:
            t = forms.unit_type(s.stage_type, data.job.family)
            if t not in seen:
                seen.append(t)
    return seen


def machine_jobs(datasets: Sequence[FitData]) -> int:
    """Jobs whose runs span at least MIN_MACHINE_COUNTS machine counts."""
    return sum(np.unique(d.x["m"]).size >= MIN_MACHINE_COUNTS for d in datasets)


def _instances(datasets, forms, op_type) -> int:
    return int(sum(_stage_rows(d, forms, op_type).sum() for d in datasets))


def discover(
    datasets: Sequence[FitData],
    regime_candidates: dict[str, list] | None = None,
    group_by: str = "operator",
    seed: int = 0,
    bootstrap: int = BOOTSTRAP,
    regime: bool = True,
    reviews=None,
) -> Forms:
    """Functional-form discovery over profiling data pooled across jobs.

    Pass only training runs: discovery must never see a test split. ``regime_candidates``
    maps "gc" and "spill" to expressions from a symbolic-regression search (see
    tcpp.forms.symbolic.search); the seeds are always added. ``reviews`` are the human
    reviews of regime forms to honor, by default `reviewed.REVIEWED`; {} for selection
    alone.
    """
    from tcpp.forms import symbolic

    shell = Forms(group_by=group_by)
    base = {d.job.job_id: fit_modular(d) for d in datasets}
    by_id = {d.job.job_id: d for d in datasets}
    total = sum(d.r.size for d in datasets)
    # Terms in m need jobs profiled on 3 machine counts or more; until MIN_JOBS have been,
    # they keep their reference form rather than being dropped for lack of evidence.
    machines = machine_jobs(datasets) >= MIN_JOBS

    if machines:
        coordination_candidates = lib.COORDINATION_LIBRARY.candidates()
        coordination = select_unit(
            lib.COORDINATION, JOB_LEVEL, coordination_candidates,
            {c: len(c) for c in coordination_candidates},
            {j: coordination_scorer(by_id[j], base[j]) for j in by_id},
            total, lib.COORDINATION_LIBRARY.reference, _term_form, seed, bootstrap)
    else:
        coordination = Unit(
            lib.COORDINATION, JOB_LEVEL, (_term_form(lib.COORDINATION_LIBRARY.reference),),
            fallback=True, instances=total, jobs=len(datasets),
            reason=f"{machine_jobs(datasets)} job(s) ran on {MIN_MACHINE_COUNTS} or more "
                   f"machine counts; terms in m need {MIN_JOBS}")
    units = [coordination]
    with_coordination = Forms(units=(coordination,), group_by=group_by)
    refit = {d.job.job_id: fit_modular(d, with_coordination) for d in datasets}

    features = tuple(dict.fromkeys(f for d in datasets for f in d.job.features))
    volume_library = lib.volume_library(features)
    for op_type in op_types(datasets, shell):
        instances = _instances(datasets, shell, op_type)
        for library, make in (
            (lib.STAGE_RUNTIME_LIBRARY,
             lambda d, t: stage_runtime_scorer(d, refit[d.job.job_id], shell, t)),
            (lib.WORKING_SET_LIBRARY,
             lambda d, t: working_set_scorer(d, base[d.job.job_id], shell, t)),
            (volume_library, lambda d, t: volume_scorer(d, shell, t)),
        ):
            candidates = library.candidates(machines=machines)
            units.append(select_unit(
                library.node, op_type, candidates, {c: len(c) for c in candidates},
                {d.job.job_id: make(d, op_type) for d in datasets}, instances,
                library.reference, _term_form, seed, bootstrap))

    notes = []
    if regime:
        extra = regime_candidates or {}
        for node in (lib.GC, lib.SPILL):
            unit, rejected = symbolic.select_regime(
                node, datasets, base, extra.get(node, []), seed, bootstrap,
                symbolic.REVIEWED if reviews is None else reviews)
            units.append(unit)
            notes.extend(f"{node}: {text} rejected, {why}" for text, why in rejected)
    return Forms(units=tuple(units), group_by=group_by, notes=tuple(notes))
