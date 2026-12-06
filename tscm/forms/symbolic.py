"""Symbolic regression for the regime functions: spill amount and GC fraction.

These have no published functional form, so candidates come from a search (PySR) rather than
a term library. The seeds, the reference forms rewritten for each target, are always
candidates. Every candidate is fitted with constants per job and stage, checked for
admissibility, then selected with the same forward-chaining and stability rules as library
forms, here holding out each job's highest-pressure run.

The recompute fraction is not searched: no metric observes it directly (it only shows inside
task durations, times theta_r), so it keeps its reference form.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from tscm.fit.data import FitData
from tscm.fit.modular import ModularFit, regime_inputs, spill_amount_rows
from tscm.forms import library as lib
from tscm.forms.catalog import Form, Unit
from tscm.forms.expression import (
    CONSTANTS,
    GC_SEED,
    INPUTS,
    SPILL_SEED,
    RegimeExpression,
    admissible,
    fit_constants,
)
from tscm.forms.optypes import JOB_LEVEL
from tscm.forms.select import BOOTSTRAP, Scored, _bic, select_unit

SEEDS = {lib.GC: GC_SEED, lib.SPILL: SPILL_SEED}
TARGETS = {lib.GC: "logit", lib.SPILL: "log"}
MAX_COMPLEXITY = 15


def regime_rows(node: str, data: FitData, fit: ModularFit):
    """(rows mask, target y, inputs per row) for one job, in the node's target space."""
    inputs = {k: np.asarray(v) for k, v in regime_inputs(data, fit.params).items()}
    if node == lib.GC:
        rows = data.g > 0
        g = np.clip(data.g[rows], 1e-6, 1.0 - 1e-6)
        y = np.log(g / (1.0 - g))
    else:
        rows = spill_amount_rows(data, inputs["rho"])
        writes = data.job.static["writes_shuffle"][data.k[rows]]
        base = np.where(writes > 0, data.V_sh[rows], data.V_in[rows])
        y = np.log(data.S[rows] / np.maximum(base, 1.0))
    return rows, y, {k: v[rows] for k, v in inputs.items()}


def _per_stage_fit(expr, stages, inputs, y, train):
    """Constants per stage from ``train`` rows; stages without training rows are skipped."""
    constants = {}
    for k in np.unique(stages[train]):
        mask = train & (stages == k)
        subset = {name: values[mask] for name, values in inputs.items()}
        constants[int(k)] = fit_constants(expr, subset, y[mask])[0]
    return constants


def _predict(expr, constants, stages, inputs, rows):
    values = np.full(rows.sum(), np.nan)
    for k, c in constants.items():
        mask = stages[rows] == k
        subset = {name: v[rows][mask] for name, v in inputs.items()}
        values[mask] = np.asarray(expr(subset, np.broadcast_to(c, (mask.sum(), c.size))))
    return values


def regime_scorer(node: str, data: FitData, fit: ModularFit):
    rows, y, inputs = regime_rows(node, data, fit)
    stages, runs = data.k[rows], data.r[rows]

    def score(expr: RegimeExpression) -> Scored | None:
        if np.unique(runs).size < 2:
            return None
        peak = np.zeros(data.n_runs)
        np.maximum.at(peak, runs, inputs["rho"])
        held = runs == int(np.argmax(peak))
        constants = _per_stage_fit(expr, stages, inputs, y, ~held)
        predicted = _predict(expr, constants, stages, inputs, held)
        known = np.isfinite(predicted)
        if not known.any():
            return None
        full = _per_stage_fit(expr, stages, inputs, y, np.ones_like(held))
        everything = np.ones_like(held)
        residual = _predict(expr, full, stages, inputs, everything) - y
        p = expr.n_constants * len(full)
        return Scored(predicted[known] - y[held][known], _bic(residual, p))

    return score, rows.sum()


def check(node: str, expr: RegimeExpression, data: FitData, fit: ModularFit) -> str | None:
    """Admissibility of ``expr`` with each stage's constants fitted on all the job's rows."""
    rows, y, inputs = regime_rows(node, data, fit)
    if not rows.any():
        return None
    stages = data.k[rows]
    constants = _per_stage_fit(expr, stages, inputs, y, np.ones(rows.sum(), dtype=bool))
    for k, c in constants.items():
        mask = stages == k
        others = {name: float(np.median(inputs[name][mask])) for name in INPUTS if name != "rho"}
        reason = admissible(expr, c, float(inputs["rho"][mask].max()), others,
                            requires_threshold=node == lib.SPILL)
        if reason is not None:
            return f"{reason} (job {data.job.job_id}, stage {data.job.stages[k].signature})"
    return None


def select_regime(
    node: str,
    datasets: Sequence[FitData],
    fits: dict[str, ModularFit],
    extra: Sequence[RegimeExpression] = (),
    seed: int = 0,
    bootstrap: int = BOOTSTRAP,
) -> tuple[Unit, list[tuple[str, str]]]:
    """Retained expressions for a regime node, and the candidates rejected with reasons."""
    seed_expr = SEEDS[node]
    candidates = [seed_expr] + [e for e in extra if e != seed_expr]
    rejected = []
    for expr in list(candidates):
        if expr.target != TARGETS[node]:
            rejected.append((expr.text, f"targets {expr.target}, not {TARGETS[node]}"))
        elif expr.complexity > MAX_COMPLEXITY and expr.origin != "seed":
            rejected.append((expr.text, f"complexity {expr.complexity} > {MAX_COMPLEXITY}"))
        else:
            reasons = [check(node, expr, d, fits[d.job.job_id]) for d in datasets]
            reason = next((r for r in reasons if r is not None), None)
            if reason is None:
                continue
            rejected.append((expr.text, reason))
        candidates.remove(expr)

    scorers, instances = {}, 0
    for data in datasets:
        score, count = regime_scorer(node, data, fits[data.job.job_id])
        scorers[data.job.job_id] = score
        instances += int(count)

    def make(expr, **values):
        return Form(expression=expr, **values)

    if not candidates:
        unit = Unit(node, JOB_LEVEL, (make(seed_expr),), fallback=True,
                    reason="no admissible expression", instances=instances)
        return unit, rejected
    unit = select_unit(node, JOB_LEVEL, candidates, {e: e.complexity for e in candidates},
                       scorers, instances, seed_expr, make, seed, bootstrap)
    return unit, rejected


# PySR search. One expression shared by all jobs, with up to three constants per job and
# stage, through a template spec that indexes the constants by category.

UNARY = ("log", "exp", "relu")
BINARY = ("+", "-", "*", "/")


def template_search(X: np.ndarray, y: np.ndarray, names: Sequence[str], category: np.ndarray,
                    n_constants: int = len(CONSTANTS), seed: int = 0, **pysr_options):
    """Run PySR on f(inputs, c0[category], ...), and return its equations as text.

    Each returned string uses ``names`` and c0, c1, ... for the per-category constants.
    """
    from pysr import PySRRegressor, TemplateExpressionSpec

    category = np.asarray(category, dtype=int)
    _, category = np.unique(category, return_inverse=True)
    n_categories = int(category.max()) + 1
    constants = CONSTANTS[:n_constants]
    arguments = ", ".join([*names, *(f"{c}[category]" for c in constants)])
    spec = TemplateExpressionSpec(
        combine=f"f({arguments})",
        expressions=["f"],
        variable_names=[*names, "category"],
        parameters={c: n_categories for c in constants},
    )
    options = dict(binary_operators=list(BINARY), unary_operators=list(UNARY),
                   maxsize=MAX_COMPLEXITY, niterations=40, random_state=seed,
                   deterministic=True, parallelism="serial", progress=False, verbosity=0,
                   temp_equation_file=True)
    options.update(pysr_options)
    model = PySRRegressor(expression_spec=spec, **options)
    # Julia indexes from 1.
    model.fit(np.column_stack([X, category + 1]), y)
    arguments = [*names, *constants]
    return [_from_template(str(text), arguments) for text in model.equations_["equation"]]


def _from_template(text: str, arguments: Sequence[str]) -> str:
    """'f = #1 * #5' (or '#1 * #5') with #i the i-th argument of f, as plain text."""
    body = text.split(";")[0]
    body = body.split("=", 1)[1] if re.match(r"^\s*f\s*=", body) else body
    return re.sub(r"#(\d+)", lambda m: arguments[int(m.group(1)) - 1], body).strip()


def search(node: str, datasets: Sequence[FitData], fits: dict[str, ModularFit],
           seed: int = 0, **pysr_options) -> list[RegimeExpression]:
    """Candidate expressions for a regime node from PySR, over all jobs' pooled rows.

    Run it on training runs only. Needs the ``symbolic`` extra, which installs Julia on
    first use.
    """
    X, y, category = [], [], []
    offset = 0
    for data in datasets:
        rows, target, inputs = regime_rows(node, data, fits[data.job.job_id])
        if not rows.any():
            continue
        X.append(np.column_stack([inputs[name] for name in INPUTS]))
        y.append(target)
        category.append(offset + data.k[rows])
        offset += len(data.job.stages)
    if not X:
        return []
    texts = template_search(np.vstack(X), np.concatenate(y), INPUTS, np.concatenate(category),
                            seed=seed, **pysr_options)
    expressions = []
    for text in texts:
        try:
            expressions.append(RegimeExpression(text, TARGETS[node]))
        except (ValueError, TypeError, SyntaxError):
            continue
    return expressions
