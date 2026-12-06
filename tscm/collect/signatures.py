"""Stage signatures, which match stages across runs whose stage ids differ.

SQL jobs hash the physical-plan operator chain, keeping operator names and key expressions
but not literal values. RDD jobs hash their operator scopes and lineage. Both hash whether
the stage is a Spark job's result stage or a shuffle-map stage. A signature repeating within
a job gets iteration indices 0, 1, 2 and so on.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable

from tscm.forms import optypes

_EXPR_ID = re.compile(r"#\d+L?")
_OBJECT_ID = re.compile(r"@[0-9a-f]{4,}\b")  # JVM identity hash, new in every application
_PLAN_ID = re.compile(r"\[(?:plan_id|id)=\d+\]|\(\d+\)|\*\(\d+\)|\bcodegen id\s*:\s*\d+")
_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?[LDFSBY]?(?![\w.])")
_PATH = re.compile(r"\b(?:hdfs|file|s3a?)://\S+|/[\w./-]+")
_SPACE = re.compile(r"\s+")


def normalize_plan(plan: str) -> str:
    """Strip what changes between runs: literals, expression ids, paths and statistics."""
    lines = []
    for line in plan.splitlines():
        if line.startswith(("== ", "(")) and "Statistics" in line:
            continue
        text = _PATH.sub("<path>", line)
        text = _QUOTED.sub("?", text)
        text = _PLAN_ID.sub("", text)
        text = _EXPR_ID.sub("", text)
        text = _OBJECT_ID.sub("", text)
        text = _NUMBER.sub("?", text)
        lines.append(_SPACE.sub(" ", text).strip())
    return "\n".join(line for line in lines if line)


def _digest(*parts: Iterable[str] | str) -> str:
    hasher = hashlib.sha256()
    for part in parts:
        hasher.update((part if isinstance(part, str) else "\x1f".join(part)).encode())
        hasher.update(b"\x1e")
    return hasher.hexdigest()[:16]


def stage_signature(
    scopes: list[str],
    rdd_types: list[str] | None = None,
    sql_plan: str | None = None,
    result_stage: bool = False,
) -> str:
    """Signature of one stage.

    ``scopes`` are the operator names of the stage's RDDs. Hashing them alongside the
    normalized plan separates the stages of a single SQL execution, which share a plan.
    RDD stages hash their scopes and lineage, the names and types of their RDDs. The
    stage's call site is left out: Spark takes it from the first frame outside Spark
    core, and in MLlib which frame that is varies between runs of one program (one
    K-Means stage was "rdd at Instrumentation.scala:62" in one run and "map at
    KMeans.scala:223" in another). RDD names are normalized like plans, since the RDD of a
    Dataset (Dataset.rdd, as MLlib uses) is named with the Dataset's plan, expression ids
    and file counts included.

    A result stage and a shuffle-map stage over the same operators are different work. A
    global sort's range-partitioner sample is a result stage that reads the whole input and
    writes nothing; the sort's map stage has the same plan and scopes but writes the
    shuffle. K-Means' caching pass and its iterations differ the same way. Without
    ``result_stage`` each pair shares a signature, and the fit averages the two.
    """
    kind = "result" if result_stage else "map"
    if sql_plan is not None:
        return _digest("sql", kind, sorted(scopes), normalize_plan(sql_plan))
    return _digest("rdd", kind, sorted(scopes),
                   sorted(normalize_plan(name) for name in rdd_types or []))


def assign_iterations(stages: list[tuple[int, str]]) -> dict[int, tuple[str, int]]:
    """Map stage id to (signature, iteration), for stages in submission order."""
    seen: dict[str, int] = defaultdict(int)
    result = {}
    for stage_id, signature in stages:
        result[stage_id] = (signature, seen[signature])
        seen[signature] += 1
    return result


def classify_stage(scopes: Iterable[str]) -> str:
    """Operator type for form discovery and the hierarchical priors (see tscm.forms.optypes)."""
    return optypes.classify(scopes)
