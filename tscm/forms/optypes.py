"""Operator types: the unit a functional form is shared by.

A Spark stage takes the first matching type in priority order: join, aggregation, sort,
iteration body (a repeated signature), shuffle-map, input scan, output write. GPU training
steps split into fixed phases.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

SPARK_TYPES = ("join", "aggregation", "sort", "iteration_body", "shuffle_map", "scan",
               "output_write", "other")
GPU_PHASES = ("data_loading", "forward_backward", "gradient_communication", "optimizer_step")
JOB_LEVEL = "*"  # the unit of job-level terms (coordination, regime functions)

# Patterns over operator names (SQL plan nodes and RDD scopes). Iteration body is not here:
# it comes from repetition, which the operator names cannot show.
_PATTERNS = (
    ("join", re.compile(r"join|cogroup", re.I)),
    ("aggregation", re.compile(r"aggregate|reducebykey|groupby|combine", re.I)),
    ("sort", re.compile(r"\bsort|sortby|takeordered", re.I)),
    ("shuffle_map", re.compile(r"exchange|shuffle|repartition", re.I)),
    ("scan", re.compile(r"scan|textfile|parquet|hadooprdd|filerdd", re.I)),
    ("output_write", re.compile(r"insertinto|saveas|write", re.I)),
)
# Types that outrank iteration body: a join repeated every iteration is still a join.
_ABOVE_ITERATION = frozenset({"join", "aggregation", "sort"})


def classify(scopes: Iterable[str]) -> str:
    """Operator type from the stage's operator names, ignoring repetition."""
    text = " ".join(scopes)
    for name, pattern in _PATTERNS:
        if pattern.search(text):
            return name
    return "other"


def with_repetition(observed: str, repeated: bool) -> str:
    """Apply the iteration-body rule to a type found from operator names."""
    if repeated and observed not in _ABOVE_ITERATION:
        return "iteration_body"
    return observed
