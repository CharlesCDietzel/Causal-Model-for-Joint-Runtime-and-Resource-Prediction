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

from tcpp.forms import optypes

_EXPR_ID = re.compile(r"#\d+L?")
_OBJECT_ID = re.compile(r"@[0-9a-f]{4,}\b")  # JVM identity hash, new in every application
# Spark ML's Identifiable.randomUID, e.g. LogisticRegression_4bfde0df7e08, new in every run;
# MLlib puts it in the names of the RDDs it caches ("<uid>: training blocks").
_ML_UID = re.compile(r"(?<=[A-Za-z]_)[0-9a-f]{12}\b")
_PLAN_ID = re.compile(r"\[(?:plan_id|id)=\d+\]|\(\d+\)|\*\(\d+\)|\bcodegen id\s*:\s*\d+")
_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?[LDFSBY]?(?![\w.])")
_PATH = re.compile(r"\b(?:hdfs|file|s3a?)://\S+|/[\w./-]+")
# A file index over several root paths prints the first and a count ("[file:/a/x.parquet,
# ... 3 entries]"); over one, the path alone. Query 25's small tables are one file at
# scale factors 1-2 and several from 8, so without this the same plan hashed differently.
_ENTRIES = re.compile(r", \.\.\. \d+ entries")
_SPACE = re.compile(r"\s+")
_TREE_PREFIX = re.compile(r"^[\s:+\-|]*")
_NODE_ID = re.compile(r"\((\d+)\)\s*$")
_BLOCK_ID = re.compile(r"^\((\d+)\) ")
_CACHE = "InMemoryRelation"
_CACHE_BUILDER = "CachedRDDBuilder("


def _column(line: str) -> int:
    return _TREE_PREFIX.match(line).end()


def _cut_nested_caches(plan: str) -> str:
    """Drop the lineage of cached relations that are read inside another cached relation.

    A cached relation prints the plan that built it, and that plan prints the plans of the
    caches it read. An iterative job that caches each iteration's result from the last one
    (PageRank's ranks) therefore prints every earlier iteration, so its plan, and with it
    the signature, grows every iteration and never repeats. A cache read inside a cache is
    input already computed, so only its output columns and storage level are kept. Plans
    with at most one level of caching (K-Means) are unchanged.
    """
    if plan.count(_CACHE) < 2:
        return plan
    lines = plan.splitlines()
    kept: list[str] = []
    removed: set[str] = set()
    nested: set[str] = set()  # node ids of cached relations read inside another one
    stack: list[tuple[int, bool]] = []  # (column, is a cache) of the current line's ancestors
    cut: int | None = None  # lines indented past this column are dropped
    tree = False  # inside the tree at the top of a formatted plan, or in a cached plan
    block: str | None = None  # node id of the current details block
    for line in lines:
        if line.startswith("== Physical Plan"):
            tree, stack, cut = True, [], None
            kept.append(line)
            continue
        if not line.strip():
            tree, block, cut = False, None, None
            kept.append(line)
            continue
        header = _BLOCK_ID.match(line)
        if header and not tree:
            block = header.group(1)
            stack, cut = [(-1, _CACHE in line)], None  # a cache block's plan is inside a cache
        if block in removed:
            continue
        if block in nested and not header:
            if line.startswith("Arguments:") and _CACHE_BUILDER in line:
                kept.append(line[:line.index(_CACHE_BUILDER)].rstrip(", "))
            continue  # the rest of a nested cache's block is its build plan
        if header:
            kept.append(line)
            continue
        column = _column(line)
        if cut is not None and column > cut:
            node = _NODE_ID.search(line)
            if tree and node:
                removed.add(node.group(1))
            continue
        cut = None
        while stack and stack[-1][0] >= column:
            stack.pop()
        is_cache = _CACHE in line
        if is_cache and any(cache for _, cache in stack):
            cut = column
            node = _NODE_ID.search(line)
            if tree and node:
                nested.add(node.group(1))
        stack.append((column, is_cache))
        kept.append(line)
    return "\n".join(kept) + ("\n" if plan.endswith("\n") else "")


def normalize_plan(plan: str) -> str:
    """Strip what changes between runs: literals, expression ids, ML uids, paths, statistics.

    Cached relations read inside another cached relation lose their lineage first
    (`_cut_nested_caches`).
    """
    lines = []
    for line in _cut_nested_caches(plan).splitlines():
        if line.startswith(("== ", "(")) and "Statistics" in line:
            continue
        text = _ENTRIES.sub("", line)
        text = _PATH.sub("<path>", text)
        text = _QUOTED.sub("?", text)
        text = _PLAN_ID.sub("", text)
        text = _EXPR_ID.sub("", text)
        text = _OBJECT_ID.sub("", text)
        text = _ML_UID.sub("", text)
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


_DETAIL_HEADER = re.compile(r"^\((\d+)\) (.+?)(?: \[codegen id : (\d+)\])?\s*$")
_TREE_NODE = re.compile(r"^(?P<prefix>[\s:+\-|]*)(?:\* )?(?P<name>.+?) \((?P<id>\d+)\)\s*$")
_CODEGEN_SCOPE = re.compile(r"^WholeStageCodegen \((\d+)\)$")


def _plan_tree(plan: str) -> dict[str, tuple[str, int | None, list[str]]]:
    """Node id -> (operator name, codegen id or None, child ids), from a formatted plan."""
    codegen = {}
    for line in plan.splitlines():
        header = _DETAIL_HEADER.match(line)
        if header:
            codegen[header.group(1)] = int(header.group(3)) if header.group(3) else None
    nodes: dict[str, tuple[str, int | None, list[str]]] = {}
    stack: list[tuple[int, str]] = []
    tree = False
    for line in plan.splitlines():
        if line.startswith("== Physical Plan"):
            tree = True
            continue
        if not tree:
            continue
        if not line.strip():
            break
        node = _TREE_NODE.match(line)
        if not node:
            continue
        column, node_id = len(node.group("prefix")), node.group("id")
        while stack and stack[-1][0] >= column:
            stack.pop()
        nodes[node_id] = (node.group("name").strip(), codegen.get(node_id), [])
        if stack:
            nodes[stack[-1][1]][2].append(node_id)
        stack.append((column, node_id))
    return nodes


def _codegen_regions(nodes) -> list[tuple[int, list[str], list[str]]]:
    """(codegen id, operator names, input node ids) of every compiled region of a plan.

    A region is a connected group of nodes with one codegen id. Ids restart in every
    cached relation's plan, so one id can name several regions.
    """
    parent = {child: node_id for node_id, (_, _, children) in nodes.items()
              for child in children}
    regions, seen = [], set()
    for node_id, (_, region_id, _) in nodes.items():
        if region_id is None or node_id in seen:
            continue
        members, todo = [], [node_id]
        while todo:
            current = todo.pop()
            if current in seen:
                continue
            seen.add(current)
            members.append(current)
            neighbours = nodes[current][2] + ([parent[current]] if current in parent else [])
            todo += [n for n in neighbours if nodes[n][1] == region_id]
        members.sort(key=int)
        inputs = [child for member in members for child in nodes[member][2]
                  if child not in members]
        regions.append((region_id, [nodes[m][0] for m in members], inputs))
    return regions


def _stage_regions(scopes: list[str], nodes) -> list[tuple[str, list]]:
    """Each scope of a stage with the codegen regions it names (none for other scopes).

    Region ids restart in every cached relation's plan, so one id can name several regions;
    a region ran in this stage only if its inputs did, so a candidate is kept when each
    input is a scope of the stage (a scan, a cache read, an exchange) or a region whose id
    is. If no candidate passes, all are kept.
    """
    regions = _codegen_regions(nodes)
    names_in_scope = {scope.strip() for scope in scopes}
    ids_in_scope = {int(m.group(1)) for m in map(_CODEGEN_SCOPE.match, scopes) if m}

    def ran_here(inputs: list[str]) -> bool:
        return all(nodes[i][1] in ids_in_scope if nodes[i][1] is not None
                   else nodes[i][0] in names_in_scope for i in inputs)

    result = []
    for scope in scopes:
        region = _CODEGEN_SCOPE.match(scope)
        if not region:
            result.append((scope, []))
            continue
        candidates = [r for r in regions if r[0] == int(region.group(1))]
        result.append((scope, [r for r in candidates if ran_here(r[2])] or candidates))
    return result


def stage_operators(scopes: Iterable[str], sql_plan: str | None = None) -> list[str]:
    """The operator names a stage ran.

    A SQL stage's RDD scopes name whole-stage-codegen regions ("WholeStageCodegen (5)"),
    exchanges and scans, not the joins, aggregates and sorts compiled into the regions. The
    formatted plan labels each operator with its region ("(11) SortMergeJoin [codegen id :
    5]"), so each region scope is replaced by its operators (`_stage_regions`).
    """
    scopes = list(scopes)
    if not sql_plan:
        return scopes
    names: list[str] = []
    for scope, chosen in _stage_regions(scopes, _plan_tree(sql_plan)):
        names += [name for r in chosen for name in r[1]] or [scope]
    return names


_LOCATION = re.compile(r"^Location: \w+.*?\[([^,\]]+)")


def _table_of(path: str) -> str:
    """The table a scan's first path belongs to: the directory of a part file, or the path."""
    last, _, rest = path.strip().rstrip("/").rpartition("/")[::-1]
    if "." in last or last.startswith("part-"):
        return rest.rpartition("/")[2]
    return last


def _scan_locations(plan: str) -> dict[str, str]:
    """Node id -> table, for every file scan in a formatted plan's details."""
    tables, block = {}, None
    for line in plan.splitlines():
        header = _DETAIL_HEADER.match(line)
        if header:
            block = header.group(1)
            continue
        location = _LOCATION.match(line)
        if location and block is not None:
            tables[block] = _table_of(location.group(1))
    return tables


def scan_table(scopes: Iterable[str], sql_plan: str | None = None) -> str | None:
    """The table whose files a SQL stage scans, or None if it scans none or several.

    A file scan is not compiled into a codegen region: it is the input of the region that
    reads its batches, so a stage's scans are the scan nodes feeding the regions it ran
    (`_stage_regions`). The table is the directory holding the scan's files (TPC-DS's
    store_sales, the points' rg8). A stage with a scan scope but no region falls back to
    the plan's only scanned table, if there is one.
    """
    scopes = list(scopes)
    if not sql_plan or not any(s.strip().startswith("Scan ") for s in scopes):
        return None
    locations = _scan_locations(sql_plan)
    nodes = _plan_tree(sql_plan)
    found = {locations[i] for _, chosen in _stage_regions(scopes, nodes)
             for region in chosen for i in region[2] if i in locations}
    if not found and len(set(locations.values())) == 1:
        found = set(locations.values())
    return found.pop() if len(found) == 1 else None


def classify_stage(scopes: Iterable[str], sql_plan: str | None = None) -> str:
    """Operator type for form discovery and the hierarchical priors (see tcpp.forms.optypes).

    SQL stages are typed by the operators inside their codegen regions (`stage_operators`).
    """
    return optypes.classify(stage_operators(scopes, sql_plan))
