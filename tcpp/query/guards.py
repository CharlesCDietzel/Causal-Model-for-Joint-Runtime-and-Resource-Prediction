"""Extrapolation guards: flags attached to every prediction."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tcpp.mechanisms.gpu import GpuConfig
from tcpp.model import Config

SIZE_LIMIT = 10.0


@dataclass(frozen=True)
class Support:
    """What the training runs covered."""

    max_s: float
    machine_types: frozenset[str]
    param_values: dict[str, frozenset[float]]
    stages_seen_over_pressure: frozenset[str] = frozenset()
    residual_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class Flag:
    code: str
    message: str


def check(
    cfg: Config,
    support: Support,
    rho: dict[str, float] | None = None,
    residual_applied: bool | None = None,
) -> list[Flag]:
    """Flags for one configuration. ``rho`` maps stage signature to its predicted pressure."""
    flags: list[Flag] = []
    if cfg.s > SIZE_LIMIT * support.max_s:
        ratio = cfg.s / support.max_s
        flags.append(Flag("size_extrapolation",
                          f"input is {ratio:.1f}x the largest profiled input; low confidence"))

    unseen = sorted(
        signature for signature, value in (rho or {}).items()
        if value > 1.0 and signature not in support.stages_seen_over_pressure
    )
    if unseen:
        flags.append(Flag("unseen_regime",
                          f"rho > 1 predicted for {unseen} but never profiled there; "
                          "add one Phase A step 2 run"))

    if cfg.machine.name not in support.machine_types:
        flags.append(Flag("unseen_configuration",
                          f"machine type {cfg.machine.name} is not in the training data"))
    for name, seen in support.param_values.items():
        value = cfg.p.get(name)
        if value is not None and float(value) not in seen and not _inside(value, seen):
            flags.append(Flag("unseen_configuration",
                              f"parameter {name}={value} is outside the training values"))

    if residual_applied is False:
        flags.append(Flag("residual_off",
                          "query is outside the residual learner's range; parametric form only"))
    return flags


def check_forms(post, cfg: Config, n_samples: int = 200, seed: int = 0) -> list[Flag]:
    """Form flags for one configuration.

    ``form_disagreement``: the P50s of a unit's retained forms differ by more than the 90%
    interval of its top form, so the answer depends on which scaling law holds.
    ``reference_form``: a unit this job uses kept its reference form, for lack of data.
    """
    from tcpp.forms import stacking

    flags = []
    for item in stacking.form_disagreement(post, cfg, n_samples, seed):
        node, op_type = item["unit"]
        p50 = ", ".join(f"{v:.0f}" for v in item["p50"])
        flags.append(Flag("form_disagreement",
                          f"forms of {node} ({op_type}) disagree: P50 {p50} s; "
                          "suggest a Phase C run at this configuration"))
    job = post.job
    used = {post.forms.unit_type(s.stage_type, job.family) for s in job.stages}
    fallbacks = sorted(f"{u.node} ({u.op_type})" for u in post.forms.units
                       if u.fallback and (u.op_type in used or u.op_type == "*"))
    if fallbacks:
        flags.append(Flag("reference_form",
                          f"reference forms used for lack of data: {', '.join(fallbacks)}"))
    return flags


@dataclass(frozen=True)
class GpuSupport:
    """The (GPUs per machine, machines) layouts the GPU training runs covered."""

    layouts: frozenset[tuple[int, int]]


def gpu_support_from_runs(cfgs) -> GpuSupport:
    return GpuSupport(frozenset((c.n_g, c.m) for c in cfgs))


def check_gpu(cfg: GpuConfig, support: GpuSupport | None = None) -> list[Flag]:
    """Flags for one GPU training configuration.

    ``interconnect_extrapolation``: the all-reduce bandwidth for this GPU count was not
    measured, so the step time uses the nearest measured count's bandwidth.
    ``gpu_count_extrapolation``: more GPUs or machines than any profiled run, so the fitted
    communication terms (θ_a, θ_l, ω) are carried past their data.
    """
    flags: list[Flag] = []
    reason = cfg.interconnect.out_of_range(cfg.n_g, cfg.m)
    if reason is not None:
        flags.append(Flag("interconnect_extrapolation",
                          f"{reason}; calibrate this GPU count on the node type"))
    if support is not None and support.layouts:
        most_gpus = max(n_g * m for n_g, m in support.layouts)
        most_machines = max(m for _, m in support.layouts)
        if cfg.N > most_gpus:
            flags.append(Flag("gpu_count_extrapolation",
                              f"{cfg.N} GPUs is more than the {most_gpus} profiled; "
                              "low confidence in the communication terms"))
        elif cfg.m > most_machines:
            flags.append(Flag("gpu_count_extrapolation",
                              f"{cfg.m} machines is more than the {most_machines} profiled; "
                              "low confidence in the communication terms"))
    return flags


def _inside(value: float, seen: frozenset[float]) -> bool:
    return bool(seen) and min(seen) <= value <= max(seen)


def support_from_runs(runs, rho_by_stage: dict[str, np.ndarray] | None = None) -> Support:
    params = {
        column[2:]: frozenset(float(v) for v in runs[column].dropna().unique())
        for column in runs.columns if column.startswith("p_")
    }
    over = frozenset(k for k, v in (rho_by_stage or {}).items() if np.any(np.asarray(v) > 1.0))
    return Support(
        max_s=float(runs["s"].max()),
        machine_types=frozenset(runs["machine_type"].unique()),
        param_values=params,
        stages_seen_over_pressure=over,
    )
