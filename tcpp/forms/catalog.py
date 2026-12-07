"""The outcome of form discovery: which forms each unit keeps, and with what weight.

``Forms`` is immutable and hashable, so it can key the forward pass's compiled-function
cache and travel with a Posterior. An empty ``Forms`` means the reference forms everywhere.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from tcpp.forms import library as lib
from tcpp.forms.expression import RegimeExpression
from tcpp.forms.optypes import JOB_LEVEL

UnitKey = tuple[str, str]  # (node, operator type), with JOB_LEVEL for job-level units


@dataclass(frozen=True)
class Form:
    """One retained form of a unit: a term subset, or an expression for regime units."""

    terms: frozenset[str] = frozenset()
    expression: RegimeExpression | None = None
    weight: float = 1.0
    frequency: float = 1.0  # share of bootstrap resamples it won
    score: float = float("nan")  # forward-chaining mean squared log error

    @property
    def label(self) -> str:
        if self.expression is not None:
            return self.expression.text
        return "+".join(sorted(self.terms))


@dataclass(frozen=True)
class Unit:
    node: str
    op_type: str
    forms: tuple[Form, ...]
    fallback: bool = False  # True: too little data, so the reference form is used
    reason: str = ""
    reference_frequency: float = 0.0  # for the rediscovery check
    jobs: int = 0
    instances: int = 0

    @property
    def key(self) -> UnitKey:
        return (self.node, self.op_type)

    @property
    def top(self) -> Form:
        return self.forms[0]


@dataclass(frozen=True)
class Forms:
    units: tuple[Unit, ...] = ()
    group_by: str = "operator"  # "operator" or, for the ablation, "family"
    notes: tuple[str, ...] = field(default=(), compare=False)

    def unit(self, node: str, op_type: str = JOB_LEVEL) -> Unit | None:
        return next((u for u in self.units if u.node == node and u.op_type == op_type), None)

    def terms(self, node: str, op_type: str = JOB_LEVEL, choice: int = 0,
              default: frozenset[str] | None = None) -> frozenset[str] | None:
        """Active terms of a unit's form ``choice``; ``default`` for fallback or unknown units."""
        unit = self.unit(node, op_type)
        if unit is None or unit.fallback or unit.top.expression is not None:
            return default
        return unit.forms[min(choice, len(unit.forms) - 1)].terms

    def expressions(self, node: str) -> tuple[RegimeExpression, ...]:
        """Retained expressions of a regime unit, empty when it uses its reference form."""
        unit = self.unit(node)
        if unit is None or unit.fallback:
            return ()
        return tuple(f.expression for f in unit.forms if f.expression is not None)

    def stackable(self) -> list[Unit]:
        """Units whose draws mix several forms."""
        return [u for u in self.units if not u.fallback and len(u.forms) > 1]

    def single(self) -> Forms:
        """Top form of every unit, weight one: the single-best-form ablation."""
        units = tuple(replace(u, forms=(replace(u.top, weight=1.0),)) for u in self.units)
        return replace(self, units=units)

    def unit_type(self, stage_type: str, family: str) -> str:
        """The op_type key a stage maps to under this catalog's grouping."""
        return family if self.group_by == "family" else stage_type


REFERENCE = Forms()


def reference_terms(node: str) -> frozenset[str]:
    libraries = {
        lib.STAGE_RUNTIME: lib.STAGE_RUNTIME_LIBRARY,
        lib.COORDINATION: lib.COORDINATION_LIBRARY,
        lib.WORKING_SET: lib.WORKING_SET_LIBRARY,
        lib.STEP_TIME: lib.STEP_TIME_LIBRARY,
        lib.ACTIVATION: lib.ACTIVATION_LIBRARY,
        lib.INTERFERENCE: lib.INTERFERENCE_LIBRARY,
    }
    return libraries[node].reference


Choice = Mapping[UnitKey, int]
