"""Form selection for GPU training: the step-time and activation libraries.

The same engine as the Spark nodes, with one model per job. The step time is one unit, whose
terms cover the phases (loading, compute, communication, optimizer step). Folds hold out the
runs at the largest GPU count and, separately, the largest batch size.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from tcpp.fit.gpu import GpuPosterior, GpuRuns, _fit_memory, _fit_step_time, fit_gpu_modular
from tcpp.forms import library as lib
from tcpp.forms.catalog import Unit
from tcpp.forms.select import BOOTSTRAP, Scored, _bic, _term_form, select_unit
from tcpp.mechanisms import gpu

STEP_UNIT = "step"


def _subset(runs: GpuRuns, mask: np.ndarray) -> GpuRuns:
    return GpuRuns([c for c, keep in zip(runs.cfgs, mask, strict=True) if keep],
                   runs.T_step[mask], runs.G_peak[mask], runs.oom[mask])


def gpu_folds(runs: GpuRuns, axes=("N", "b")) -> list[np.ndarray]:
    result = []
    for axis in axes:
        values = np.array([float(getattr(c, axis)) for c in runs.cfgs])
        if np.ptp(values) <= 0:
            continue
        held = values >= values.max()
        if (~held).sum() >= 2:
            result.append(held)
    return result


def step_scorer(runs: GpuRuns):
    timed = np.isfinite(runs.T_step) & (runs.T_step > 0)
    held = gpu_folds(runs)

    def predict(th, mask):
        return np.log(np.maximum(
            [gpu.step_time(c, th) for c, keep in zip(runs.cfgs, mask, strict=True) if keep],
            1e-9))

    def score(terms) -> Scored | None:
        errors = []
        for mask in held:
            train, test = timed & ~mask, timed & mask
            if train.sum() < 2 or not test.any():
                continue
            th = dict(gpu.DEFAULT_GPU_PARAMS)
            _fit_step_time(_subset(runs, train), th, terms)
            errors.append(predict(th, test) - np.log(runs.T_step[test]))
        if not errors:
            return None
        th = dict(gpu.DEFAULT_GPU_PARAMS)
        _fit_step_time(_subset(runs, timed), th, terms)
        residual = predict(th, timed) - np.log(runs.T_step[timed])
        return Scored(np.concatenate(errors), _bic(residual, len(terms) + 1))

    return score, int(timed.sum())


def activation_scorer(runs: GpuRuns):
    measured = ~runs.oom
    held = gpu_folds(runs, axes=("b",))

    def predict(th, mask):
        return np.log([gpu.working_set(c, th["A"], th["G0"], th["alpha_ckpt"], th["a1"],
                                       th["a2"])
                       for c, keep in zip(runs.cfgs, mask, strict=True) if keep])

    def score(terms) -> Scored | None:
        errors = []
        for mask in held:
            train, test = measured & ~mask, measured & mask
            if train.sum() < 2 or not test.any():
                continue
            th = dict(gpu.DEFAULT_GPU_PARAMS)
            _fit_memory(_subset(runs, train), th, terms)
            errors.append(predict(th, test) - np.log(runs.G_peak[test]))
        if not errors:
            return None
        th = dict(gpu.DEFAULT_GPU_PARAMS)
        _fit_memory(_subset(runs, measured), th, terms)
        residual = predict(th, measured) - np.log(runs.G_peak[measured])
        return Scored(np.concatenate(errors), _bic(residual, len(terms) + 1))

    return score, int(measured.sum())


def select_gpu(runs_by_model: Mapping[str, GpuRuns], seed: int = 0,
               bootstrap: int = BOOTSTRAP) -> tuple[Unit, Unit]:
    """(step-time unit, activation unit) over every model's step-limited runs."""
    every = [c for runs in runs_by_model.values() for c in runs.cfgs]
    available = set(lib.STEP_TIME_LIBRARY.names)
    if not all(c.B_mem for c in every):
        available.discard("optimizer")
    step_candidates = lib.STEP_TIME_LIBRARY.candidates(frozenset(available))
    activation_available = set(lib.ACTIVATION_LIBRARY.names)
    if not any(c.seq_len for c in every):
        activation_available -= {"seq", "seq2"}
    activation_candidates = lib.ACTIVATION_LIBRARY.candidates(frozenset(activation_available))

    units = []
    for node, candidates, reference, make in (
        (lib.STEP_TIME, step_candidates, lib.STEP_TIME_LIBRARY.reference, step_scorer),
        (lib.ACTIVATION, activation_candidates, lib.ACTIVATION_LIBRARY.reference,
         activation_scorer),
    ):
        scorers, instances = {}, 0
        for model, runs in runs_by_model.items():
            scorers[model], count = make(runs)
            instances += count
        units.append(select_unit(node, STEP_UNIT, candidates, {c: len(c) for c in candidates},
                                 scorers, instances, reference, _term_form, seed, bootstrap))
    return units[0], units[1]


def fit_gpu_stacked(runs: GpuRuns, step: Unit, activation: Unit, n_draws: int = 1000,
                    seed: int = 0) -> GpuPosterior:
    """Point fits for every retained form of each unit, mixed with the stacking weights.

    The step-time and activation nodes share no parameters, so each draw picks its two forms
    independently and takes each node's parameters from the fit that used its form.
    """
    rng = np.random.default_rng(seed)
    top_step, top_activation = step.top.terms, activation.top.terms
    step_fits = [fit_gpu_modular(runs, f.terms, top_activation) for f in step.forms]
    activation_fits = [fit_gpu_modular(runs, top_step, f.terms) for f in activation.forms]
    memory_params = ("A", "G0", "alpha_ckpt", "a1", "a2", "sigma_G", "tau_g")

    def weights(unit):
        w = np.array([f.weight for f in unit.forms])
        return w / w.sum()

    pick_step = rng.choice(len(step_fits), n_draws, p=weights(step))
    pick_activation = rng.choice(len(activation_fits), n_draws, p=weights(activation))
    names = list(step_fits[0])
    samples = {}
    for name in names:
        source = activation_fits if name in memory_params else step_fits
        pick = pick_activation if name in memory_params else pick_step
        samples[name] = np.array([source[i][name] for i in pick], dtype=float)
    point = {**step_fits[0], **{p: activation_fits[0][p] for p in memory_params}}
    return GpuPosterior(samples, point, {"step_forms": [f.label for f in step.forms],
                                         "activation_forms": [f.label for f in activation.forms]})


def top_forms(step: Unit, activation: Unit) -> tuple[frozenset, frozenset]:
    """The forms a single (unstacked) fit should use; reference forms when a unit fell back."""
    return (step.top.terms if not step.fallback else lib.STEP_TIME_LIBRARY.reference,
            activation.top.terms if not activation.fallback else lib.ACTIVATION_LIBRARY.reference)

