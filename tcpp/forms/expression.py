"""Closed-form expressions for the regime functions, from symbolic regression or the seeds.

An expression is stored as text and compiled to a function that runs under numpy and JAX
alike, so one object serves the modular fit, NumPyro and the jitted forward pass. Inputs are
dimensionless groups only, which makes every expression unit-consistent by construction.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from functools import cached_property, reduce

import numpy as np
import sympy

from tcpp.model import MAX_CONSTANTS, array_namespace

# Dimensionless inputs: memory pressure, cache pressure C / U_storage, key skew, heap ratio.
INPUTS = ("rho", "rho_c", "skew", "heap")
CONSTANTS = tuple(f"c{i}" for i in range(MAX_CONSTANTS))
TINY = 1e-300  # protected log: log(x) is read as log(max(x, TINY))

_SYMBOLS = {name: sympy.Symbol(name, real=True) for name in INPUTS + CONSTANTS}


def _relu(x):
    return sympy.Max(x, 0)


_PARSE_NAMES = {**_SYMBOLS, "relu": _relu, "max": sympy.Max, "min": sympy.Min,
                "sigmoid": lambda x: 1 / (1 + sympy.exp(-x))}


@dataclass(frozen=True)
class RegimeExpression:
    """f(rho, rho_c, skew, heap; c0, c1, c2) as text, with how it maps to the node.

    ``target`` says what f predicts: "logit" (the node is sigmoid(f), for fractions) or
    "log" (the node is exp(f) times its base, for spill amounts).
    """

    text: str
    target: str
    origin: str = "pysr"  # "seed" for the reference form rewritten for the target

    def __post_init__(self):
        if self.target not in ("logit", "log"):
            raise ValueError(f"unknown target {self.target!r}")
        unknown = {s.name for s in self.sympy.free_symbols} - set(INPUTS + CONSTANTS)
        if unknown:
            raise ValueError(f"expression {self.text!r} uses unknown symbols {sorted(unknown)}")

    @cached_property
    def sympy(self) -> sympy.Expr:
        return sympy.sympify(self.text, locals=_PARSE_NAMES)

    @cached_property
    def constant_indices(self) -> tuple[int, ...]:
        """Positions of the constants the expression uses (PySR may skip c0)."""
        return tuple(i for i, name in enumerate(CONSTANTS)
                     if _SYMBOLS[name] in self.sympy.free_symbols)

    @property
    def n_constants(self) -> int:
        return len(self.constant_indices)

    @cached_property
    def complexity(self) -> int:
        """Node count of the expression tree, PySR's notion of size."""
        return sum(1 for _ in sympy.preorder_traversal(self.sympy))

    def __call__(self, inputs: dict, constants):
        """f at ``inputs`` (by name, broadcastable) and constants of shape (..., >= n_constants).

        Missing inputs default to zero, except heap, which defaults to 1.
        """
        values = {name: inputs.get(name, 1.0 if name == "heap" else 0.0) for name in INPUTS}
        for i, name in enumerate(CONSTANTS):
            values[name] = constants[..., i]
        return _evaluate(self.sympy, values)

    def node(self, inputs: dict, constants):
        """The node value: sigmoid(f) for a logit target, exp(f) for a log target."""
        f = self(inputs, constants)
        xp = array_namespace(f)
        if self.target == "logit":
            return 1.0 / (1.0 + xp.exp(-xp.clip(f, -500.0, 500.0)))
        return xp.exp(xp.clip(f, -700.0, 700.0))


def _evaluate(expr: sympy.Expr, values: dict):
    """Evaluate a SymPy tree with numpy or jax.numpy, whichever the inputs use."""
    xp = array_namespace(*values.values())
    if expr.is_Symbol:
        return values[expr.name]
    if expr.is_Number:
        return float(expr)
    args = [_evaluate(a, values) for a in expr.args]
    if expr.is_Add:
        return reduce(operator.add, args)
    if expr.is_Mul:
        return reduce(operator.mul, args)
    if expr.is_Pow:
        base, exponent = args
        if expr.exp == -1:
            return 1.0 / base
        return base**exponent
    if isinstance(expr, sympy.log):
        return xp.log(xp.maximum(args[0], TINY))
    if isinstance(expr, sympy.exp):
        return xp.exp(xp.clip(args[0], -700.0, 700.0))
    if isinstance(expr, sympy.Max):
        return reduce(xp.maximum, args)
    if isinstance(expr, sympy.Min):
        return reduce(xp.minimum, args)
    if isinstance(expr, sympy.Abs):
        return xp.abs(args[0])
    raise ValueError(f"operator {type(expr).__name__} is not supported in regime expressions")


# The reference forms, rewritten for the symbolic-regression targets. They are always in the
# candidate list, so a search can only replace them by beating them.

GC_SEED = RegimeExpression("c0 + c1*log(rho) + c2*log(heap)", "logit", origin="seed")
SPILL_SEED = RegimeExpression("c0 + log(relu(1 - 1/rho))", "log", origin="seed")
RECOMPUTE_SEED = RegimeExpression("c0 + log(relu(1 - 1/rho_c))", "log", origin="seed")

# Fixed candidates offered beside the seeds and the search's, whatever the search returns.
# The GC seed's term subsets: the seed's constants are fitted per stage without sign
# limits, and one stage with a falling rho slope (21 of 56 did on 2026-12-07) makes it
# inadmissible for every job, which left selection to pick among whatever PySR offered,
# a pool that changed with every change to the store. Spill: a flat amount, and one that
# saturates above rho = 1; the seed falls to zero as rho -> 1+, where the measured spill
# per byte barely moved with rho (log SD 0.01 for the aggregation, 0.27 for the join).
FIXED_CANDIDATES = {
    "gc": tuple(RegimeExpression(text, "logit", origin="reference")
                for text in ("c0", "c0 + c1*log(rho)", "c0 + c2*log(heap)")),
    "spill": tuple(RegimeExpression(text, "log", origin="reference")
                   for text in ("c0", "c0 - c1/rho")),
}


def as_array(constants) -> np.ndarray:
    """Pad constants to MAX_CONSTANTS, the width of the c_gc and c_spill tables."""
    values = np.zeros(MAX_CONSTANTS)
    values[: len(constants)] = constants
    return values


RIDGE = 1e-3  # pull toward zero: spill rows per stage can be fewer than constants


# Residual standing in for a non-finite one, such as an observed spill where the expression
# predicts none (log 0). Large enough to dominate a fit's loss, but excluded from noise
# estimates, where it would stand for an error that was never measured.
NONFINITE_GAP = 1e3


def fit_constants(expr: RegimeExpression, inputs: dict, y: np.ndarray,
                  start: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares constants of ``expr`` for one category, and the residuals y - f.

    ``y`` is in the target space (logit or log). Returns padded constants.
    """
    from scipy.optimize import least_squares

    used = list(expr.constant_indices)
    y = np.asarray(y, dtype=float)
    if not used or y.size == 0:
        return as_array([]), y - np.asarray(expr(inputs, as_array([])[None]), dtype=float)

    def place(c):
        values = np.zeros(len(CONSTANTS))
        values[used] = c
        return values

    def residual(c):
        padded = np.broadcast_to(place(c), (y.size, len(CONSTANTS)))
        gap = y - np.asarray(expr(inputs, padded), dtype=float)
        gap = np.where(np.isfinite(gap), gap, NONFINITE_GAP)
        return np.concatenate([gap, np.sqrt(RIDGE) * np.asarray(c)])

    x0 = np.zeros(len(used)) if start is None else np.asarray(start, dtype=float)[used]
    result = least_squares(residual, x0, method="trf", loss="soft_l1", f_scale=1.0)
    return place(result.x), residual(result.x)[: y.size]


MONOTONE_TOLERANCE = 1e-6
ADMISSIBLE_RANGE = 10.0  # rho is checked up to this multiple of the largest observed rho


def admissible(expr: RegimeExpression, constants: np.ndarray, rho_max: float,
               others: dict | None = None, requires_threshold: bool = False) -> str | None:
    """Why ``expr`` at these constants is inadmissible, or None if it passes.

    Checks over rho in [0, 10 x rho_max] (above 1 for threshold nodes such as spill amount):
    monotone non-decreasing in rho, and never NaN or infinite. A threshold node's value
    need not fall to zero as rho -> 1+: a step at rho = 1 is allowed, since Spark's spill
    is close to one. The threshold model, P(S > 0) logistic in rho, keeps spill near zero
    at rho <= 1 whatever the amount form.
    """
    low = 1.0 + 1e-6 if requires_threshold else 1e-3
    grid = np.linspace(low, max(ADMISSIBLE_RANGE * rho_max, 2.0), 400)
    inputs = {**(others or {}), "rho": grid}
    values = np.asarray(expr.node(inputs, np.broadcast_to(constants, (grid.size, len(constants)))),
                        dtype=float)
    values = np.broadcast_to(values, grid.shape)
    if not np.all(np.isfinite(values)):
        return "not finite over the checked range"
    scale = max(float(np.max(np.abs(values))), 1e-300)
    if np.any(np.diff(values) < -MONOTONE_TOLERANCE * scale):
        return "not monotone non-decreasing in rho"
    return None
