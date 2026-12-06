"""Term libraries: candidate terms per node, each with a stated mechanism.

A candidate form is a subset of a library that contains its anchors. The reference form, the
equation in ARCHITECTURE.md's Structural functions, is one such subset. Terms enter linearly
(or, for the GPU combinators, as switches), so every candidate is fitted by the same NNLS
and NumPyro code with the absent terms' parameters pinned at zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

# Library nodes. Volume terms ("z:<feature>") are added per job from its features.
STAGE_RUNTIME = "T_stage"
COORDINATION = "T_coord"
WORKING_SET = "W"
VOLUME = "V"
STEP_TIME = "T_step"
ACTIVATION = "A"
INTERFERENCE = "interference"
GC = "gc"
SPILL = "spill"

MAX_COORDINATION_TERMS = 2  # Phase B has three values of m


@dataclass(frozen=True)
class Term:
    name: str
    params: tuple[str, ...]
    mechanism: str
    anchor: bool = False
    reference: bool = False
    # Identifiable only from runs on several machine counts: its feature is a function of
    # m alone, or vanishes at m = 1.
    machines: bool = False
    # Identifiable only from task durations: at stage level its column equals theta_0's,
    # so stage-time scoring cannot judge it.
    task_level: bool = False


@dataclass(frozen=True)
class Library:
    node: str
    terms: tuple[Term, ...]
    max_optional: int | None = None  # cap on optional terms in one subset
    exclusive: bool = False  # exactly one term: alternatives rather than a sum

    def term(self, name: str) -> Term:
        return next(t for t in self.terms if t.name == name)

    @property
    def names(self) -> frozenset[str]:
        return frozenset(t.name for t in self.terms)

    @property
    def anchors(self) -> frozenset[str]:
        return frozenset(t.name for t in self.terms if t.anchor)

    @property
    def reference(self) -> frozenset[str]:
        return frozenset(t.name for t in self.terms if t.reference)

    @property
    def machine_terms(self) -> frozenset[str]:
        return frozenset(t.name for t in self.terms if t.machines)

    def candidates(self, available: frozenset[str] | None = None,
                   machines: bool = True) -> list[frozenset[str]]:
        """Every subset containing the anchors, restricted to ``available`` terms.

        The reference form is always first, so ties and fallbacks resolve to it. Terms the
        selection data cannot judge keep the reference form's choice in every candidate:
        task-level terms always, and terms in m when ``machines`` is False.
        """
        fixed = frozenset(t.name for t in self.terms if t.task_level)
        if not machines:
            fixed |= self.machine_terms
        if fixed:
            return [c for c in self._subsets(available)
                    if c & fixed == self.reference & fixed]
        return self._subsets(available)

    def _subsets(self, available: frozenset[str] | None) -> list[frozenset[str]]:
        names = self.names if available is None else self.names & available
        if self.exclusive:
            ordered = sorted(names, key=lambda n: (n not in self.reference, n))
            return [frozenset({n}) for n in ordered]
        anchors = self.anchors & names
        optional = sorted(names - anchors)
        cap = len(optional) if self.max_optional is None else self.max_optional
        result = []
        for size in range(0, min(cap, len(optional)) + 1):
            for chosen in combinations(optional, size):
                result.append(anchors | frozenset(chosen))
        reference = self.reference & names
        result.sort(key=lambda s: (s != reference, len(s), sorted(s)))
        return result

    def params_of(self, terms: frozenset[str]) -> set[str]:
        return {p for t in self.terms if t.name in terms for p in t.params}

    def inactive_params(self, terms: frozenset[str]) -> set[str]:
        """Parameters of terms outside ``terms``; the fit pins them at zero."""
        return {p for t in self.terms if t.name not in terms for p in t.params}


STAGE_RUNTIME_LIBRARY = Library(STAGE_RUNTIME, (
    Term("fixed", ("theta0",), "Stage scheduling overhead", anchor=True, reference=True),
    Term("compute", ("theta1",), "Per-byte compute, inflated by GC", anchor=True,
         reference=True),
    Term("task", ("theta_task",), "Per-task overhead: launch, deserialization, opening the "
         "split; paid once per wave", reference=True),
    Term("warm", ("theta_warm",), "First-wave warm-up: JIT compilation, class loading, first "
         "reads; paid once per slot", reference=True, task_level=True),
    Term("recompute", ("theta_r",), "Recomputing evicted cached partitions (zero without "
         "cache)", anchor=True, reference=True),
    Term("spill", ("theta4",), "Spill write and reread (zero without spill)", anchor=True,
         reference=True),
    Term("sort", ("theta_sort",), "In-task sort or tree aggregation, n log n"),
    Term("shuffle_remote", ("theta5",), "Remote shuffle read, (m - 1)/m of the data",
         reference=True, machines=True),
    Term("shuffle_local", ("theta_shl",), "Local shuffle write to disk"),
    Term("straggler", ("theta_skew",), "Straggler: the last task holds the hot key"),
))

COORDINATION_LIBRARY = Library(COORDINATION, (
    Term("log_m", ("theta2",), "Tree aggregation and broadcast", reference=True, machines=True),
    Term("m", ("theta3",), "Serial per-machine driver work", reference=True, machines=True),
    Term("m_log_m", ("theta_mlogm",), "Driver-side merge of per-machine results", machines=True),
    Term("m2", ("theta_m2",), "All-to-all shuffle connection setup", machines=True),
), max_optional=MAX_COORDINATION_TERMS)

WORKING_SET_LIBRARY = Library(WORKING_SET, (
    Term("base", ("omega0",), "Fixed per-task buffers", anchor=True, reference=True),
    Term("per_task", ("omega1",), "In-memory expansion of the task's input", anchor=True,
         reference=True),
    Term("skew", ("omega2",), "Hot-key partitions hold more than their share",
         reference=True),
    Term("hash_keys", ("omega3",), "Hash table of the task's share of distinct keys"),
))

SATURATION = Term("saturation", ("sat_in", "sat_sh", "sat_out"),
                  "An aggregation emits at most one record per distinct key")


def volume_library(features: tuple[str, ...]) -> Library:
    """The Tier 1 library for a job: its z features as candidate terms, plus saturation.

    The power law in s is the anchor. The reference form uses every feature.
    """
    terms = [Term("power_law", ("a_in", "b_in", "a_sh", "b_sh", "a_out", "b_out"),
                  "Volume grows as a power of input size", anchor=True, reference=True)]
    terms += [Term(f"z:{f}", (), f"Data characteristic or parameter {f}", reference=True)
              for f in features]
    terms.append(SATURATION)
    return Library(VOLUME, tuple(terms))


STEP_TIME_LIBRARY = Library(STEP_TIME, (
    Term("fixed", ("theta_0",), "Per-step framework overhead", anchor=True, reference=True),
    Term("compute", ("theta_c",), "GPU compute, b Phi / F_gpu (roofline)", anchor=True,
         reference=True),
    Term("load", ("theta_d",), "Input loading, b / N_load", reference=True),
    Term("allreduce", ("theta_a",), "Ring all-reduce, 2(N-1)/N P beta_g / B_ic",
         reference=True),
    Term("latency_log", ("theta_l",), "All-reduce latency, tree: log N", reference=True),
    Term("latency_ring", ("theta_n",), "All-reduce latency, ring: 2(N - 1) steps"),
    Term("optimizer", ("theta_o",), "Memory-bound optimizer update, (P/z) beta_o / B_mem"),
    Term("load_additive", (), "No prefetch: loading adds to compute instead of overlapping"),
    Term("overlap_by_N", ("omega_slope",), "Overlap share omega varies with GPU count"),
))

ACTIVATION_LIBRARY = Library(ACTIVATION, (
    Term("per_sample", ("A",), "Activation bytes per sample", anchor=True, reference=True),
    Term("seq", ("a1",), "Activations linear in sequence length L"),
    Term("seq2", ("a2",), "Attention scores, L^2, when attention is not fused"),
))

INTERFERENCE_LIBRARY = Library(INTERFERENCE, (
    Term("linear", (), "Slowdown 1 + beta L", reference=True),
    Term("queueing", (), "M/M/1 queueing delay on a shared link, 1 / (1 - beta L)"),
), exclusive=True)

# Parameters per node, for stacking: a draw takes all of a unit's parameters from one form.
UNIT_PARAMS = {
    STAGE_RUNTIME: ("theta0", "theta1", "theta_task", "theta_warm", "theta_r", "theta_sort",
                    "theta4", "theta5", "theta_shl", "theta_skew"),
    COORDINATION: ("theta2", "theta3", "theta_mlogm", "theta_m2", "theta_drv"),
    WORKING_SET: ("omega0", "omega1", "omega2", "omega3"),
    VOLUME: ("a_in", "b_in", "phi_in", "sat_in", "a_sh", "b_sh", "phi_sh", "sat_sh",
             "a_out", "b_out", "phi_out", "sat_out"),
    GC: ("gamma0", "gamma1", "gamma2", "g_max", "c_gc", "form_gc", "sigma_g"),
    SPILL: ("lam", "tau", "c_spill", "form_spill", "sigma_S"),
}
STAGE_SCOPED = frozenset({STAGE_RUNTIME, WORKING_SET, VOLUME})
