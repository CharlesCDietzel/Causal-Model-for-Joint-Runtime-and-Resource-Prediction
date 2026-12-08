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
from dataclasses import replace

import numpy as np

from tcpp.fit.data import FitData
from tcpp.fit.modular import ModularFit, regime_inputs, spill_amount_rows
from tcpp.forms import library as lib
from tcpp.forms.catalog import Form, Unit
from tcpp.forms.expression import (
    CONSTANTS,
    FIXED_CANDIDATES,
    GC_SEED,
    INPUTS,
    SPILL_SEED,
    RegimeExpression,
    admissible,
    fit_constants,
)
from tcpp.forms.optypes import JOB_LEVEL
from tcpp.forms.reviewed import REVIEWED
from tcpp.forms.select import BOOTSTRAP, Scored, _bic, select_unit

SEEDS = {lib.GC: GC_SEED, lib.SPILL: SPILL_SEED}
TARGETS = {lib.GC: "logit", lib.SPILL: "log"}
MAX_COMPLEXITY = 15
# A job is scored in the GC unit only if its GC rows span this many executor memories.
# Its GC fraction's heap term is identified only between heaps, and Phase A step 2 moves
# rho by shrinking spark.memory.fraction, which leaves the heap alone: GC fraction's slope
# on log rho within a stage was about 0 (|c1| <= 0.15). Jobs with one heap (logistic
# regression, PageRank, query 25 on 2026-12-07) test size, not the regime, and their tiny
# g made logit errors of 1.4-3.5 that let the one-SE rule admit a constant half the time.
MIN_HEAP_LEVELS = 2
# Candidates whose fitted values agree on every row within this relative tolerance are
# one function written two ways ("c0" and "c0 - 3.569"); the simpler is kept. Duplicates
# split bootstrap wins: the GC unit's top form had frequency 0.46 on 2026-12-07.
EQUIVALENCE_TOLERANCE = 1e-4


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


def heap_levels(data: FitData, rows: np.ndarray) -> int:
    """Distinct executor memories among the runs of ``rows``."""
    return int(np.unique(data.x["M_e"][data.r[rows]]).size)


def regime_scorer(node: str, data: FitData, fit: ModularFit):
    rows, y, inputs = regime_rows(node, data, fit)
    stages, runs = data.k[rows], data.r[rows]
    varies = node != lib.GC or heap_levels(data, rows) >= MIN_HEAP_LEVELS

    def score(expr: RegimeExpression) -> Scored | None:
        if np.unique(runs).size < 2 or not varies:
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
    reviews=REVIEWED,
) -> tuple[Unit, list[tuple[str, str]]]:
    """Retained expressions for a regime node, and the candidates rejected with reasons.

    ``reviews`` are the human reviews to honor (`apply_review`); {} for selection alone.
    """
    seed_expr = SEEDS[node]
    candidates = list(dict.fromkeys([seed_expr, *FIXED_CANDIDATES[node], *extra]))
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

    candidates, duplicates = _distinct(node, candidates, datasets, fits)
    rejected.extend(duplicates)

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
    return apply_review(node, unit, candidates, reviews), rejected


def apply_review(node: str, unit: Unit, candidates: Sequence[RegimeExpression],
                 reviews=REVIEWED) -> Unit:
    """``unit`` with the reviewed form on top, if it is admissible (`reviewed.REVIEWED`).

    The reviewed form keeps the bootstrap frequency it won (0 if it was not retained) and
    replaces the retained forms. Selection's own top form is named in the reason.
    """
    review = reviews.get(node)
    if review is None or unit.fallback or unit.top.label == review.text:
        return unit
    chosen = next((e for e in candidates if e.text == review.text), None)
    if chosen is None:
        return replace(unit, reason=f"reviewed form {review.text} ({review.date}) is not "
                                    "admissible on these data: review again")
    won = next((f for f in unit.forms if f.label == review.text), None)
    form = Form(expression=chosen, weight=1.0, frequency=won.frequency if won else 0.0,
                score=won.score if won else float("nan"))
    return replace(unit, forms=(form,), reason=f"reviewed {review.date}; selection's top "
                                               f"form was {unit.top.label}")


def _fitted_values(node: str, expr: RegimeExpression, datasets, fits) -> np.ndarray:
    """``expr`` with per-stage constants fitted on all rows, over every job's rows."""
    values = []
    for data in datasets:
        rows, y, inputs = regime_rows(node, data, fits[data.job.job_id])
        if not rows.any():
            continue
        stages = data.k[rows]
        constants = _per_stage_fit(expr, stages, inputs, y, np.ones(rows.sum(), dtype=bool))
        values.append(_predict(expr, constants, stages, inputs, np.ones(rows.sum(), dtype=bool)))
    return np.concatenate(values) if values else np.empty(0)


def _distinct(node: str, candidates: list, datasets, fits) -> tuple[list, list]:
    """Candidates with duplicates up to constants removed, the simplest of each kept.

    The seed and the fixed candidates win ties of complexity, by their place in the list.
    """
    fitted = {e: _fitted_values(node, e, datasets, fits) for e in candidates}
    kept, dropped = [], []
    for expr in sorted(candidates, key=lambda e: (e.complexity, candidates.index(e))):
        twin = next((k for k in kept if fitted[k].shape == fitted[expr].shape and np.allclose(
            fitted[expr], fitted[k], rtol=EQUIVALENCE_TOLERANCE,
            atol=EQUIVALENCE_TOLERANCE)), None)
        if twin is None:
            kept.append(expr)
        else:
            dropped.append((expr.text, f"the same function as {twin.text} on every row"))
    return [e for e in candidates if e in kept], dropped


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
