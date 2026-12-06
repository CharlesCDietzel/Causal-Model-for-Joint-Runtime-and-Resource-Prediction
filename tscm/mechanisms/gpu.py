"""GPU jobs: working set, out-of-memory risk, step time, and the RAPIDS extension terms."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from tscm.model import GiB, array_namespace, sigmoid

CHECKPOINT_RECOMPUTE = 0.33
MEMORY_MARGIN = 1.10  # G_req keeps rho_gpu <= 1 with a 10% margin


# Bytes per parameter for weights, gradients and optimizer state (Adam keeps two moments).
BYTES_PER_PARAMETER = {
    "mixed": (2.0, 2.0, 12.0),
    "fp32": (4.0, 4.0, 8.0),
    "fp64": (8.0, 8.0, 16.0),
}


@dataclass(frozen=True)
class Interconnect:
    """All-reduce bus bandwidth B_ic(n_g, m), bytes/s, for one node type, from calibration.

    Bus bandwidth is NCCL's: 2(N - 1)/N x gradient bytes / all-reduce time. NCCL spreads an
    all-reduce over every link it can use, so the bandwidth depends on how many GPUs take part
    and is measured at each count, not derived from one link (on 4x V100 with NVLink it was
    40 GB/s for 2 GPUs and 121 GB/s for 4).

    Lookup for n_g GPUs per machine on m machines:
    - a measured (n_g, m) returns its measurement;
    - between measured GPU counts at the same m, interpolate linearly in log n_g;
    - outside the measured range, use the nearest measured GPU count;
    - an unmeasured m uses the nearest measured m, the largest below it if there is one.
      Across machines the network sets the bandwidth, so it changes little with m.
    One GPU in total communicates nothing and returns infinity.

    ``uniform`` marks a table that holds at every GPU count by construction (`two_level`),
    so `out_of_range` never reports it.
    """

    bus: tuple[tuple[tuple[int, int], float], ...]
    uniform: bool = False

    def __post_init__(self) -> None:
        if not self.bus:
            raise ValueError("an interconnect needs at least one measured bandwidth")
        for (n_g, m), value in self.bus:
            if n_g < 1 or m < 1 or not value > 0:
                raise ValueError(f"bad measurement {value!r} for n_g={n_g}, m={m}")

    @classmethod
    def from_measurements(cls, measured: Mapping[tuple[int, int], float]) -> Interconnect:
        return cls(tuple(sorted((tuple(key), float(value)) for key, value in measured.items())))

    @classmethod
    def two_level(cls, within: float, across: float) -> Interconnect:
        """One bandwidth inside a machine and one across machines, at every GPU count."""
        table = cls.from_measurements({(2, 1): within, (1, 2): across})
        return replace(table, uniform=True)

    def _row(self, m: int) -> tuple[int, list[tuple[int, float]]]:
        """The machine count used for ``m`` and its (n_g, bandwidth) pairs, sorted by n_g."""
        by_m: dict[int, list[tuple[int, float]]] = {}
        for (g, machines), value in self.bus:
            by_m.setdefault(machines, []).append((g, value))
        below = [machines for machines in by_m if machines <= m]
        used = max(below) if below else min(by_m)
        return used, by_m[used]

    def out_of_range(self, n_g: int, m: int) -> str | None:
        """Why the bandwidth for (n_g, m) is not backed by a measurement, or None if it is.

        Interpolating between two measured GPU counts counts as backed; using the nearest
        count or machine count does not.
        """
        if self.uniform or n_g * m == 1:
            return None
        used, row = self._row(m)
        counts = [g for g, _ in row]
        if not counts[0] <= n_g <= counts[-1]:
            nearest = counts[0] if n_g < counts[0] else counts[-1]
            return (f"all-reduce bandwidth was measured for {counts[0]}-{counts[-1]} GPUs per "
                    f"machine on {used} machine(s), not {n_g}; using the value for {nearest}")
        if used != m:
            return (f"all-reduce bandwidth was never measured on {m} machine(s); "
                    f"using the value for {used}")
        return None

    def bandwidth(self, n_g: int, m: int) -> float:
        if n_g * m == 1:
            return math.inf
        _, row = self._row(m)
        counts = [g for g, _ in row]
        if n_g <= counts[0]:
            return row[0][1]
        if n_g >= counts[-1]:
            return row[-1][1]
        upper = next(i for i, g in enumerate(counts) if g >= n_g)
        (g0, b0), (g1, b1) = row[upper - 1], row[upper]
        share = (math.log(n_g) - math.log(g0)) / (math.log(g1) - math.log(g0))
        return b0 + share * (b1 - b0)


@dataclass(frozen=True)
class GpuConfig:
    """Tier 0 for a training job. Dataset size sets steps; per-step inputs set time and memory."""

    dataset_size: float
    epochs: float
    b: int
    P: float
    phi: float  # FLOPs per sample
    n_g: int
    m: int
    R_gpu: float
    F_gpu: float
    interconnect: Interconnect
    precision: str = "mixed"
    shard: str = "ddp"
    ckpt: bool = False
    n_load: int = 4
    seq_len: int | None = None  # sequence length L, for the L and L^2 activation candidates
    B_mem: float | None = None  # GPU memory bandwidth, for the optimizer-step candidate

    @property
    def N(self) -> int:
        return self.m * self.n_g

    @property
    def B_ic(self) -> float:
        """All-reduce bus bandwidth for this GPU count, looked up in the node type's table."""
        return self.interconnect.bandwidth(self.n_g, self.m)

    @property
    def steps(self) -> float:
        return self.epochs * self.dataset_size / (self.b * self.N)

    def with_(self, **changes) -> GpuConfig:
        return replace(self, **changes)


def sharding_divisor(shard: str, N: int, betas: tuple[float, float, float]) -> float:
    """Effective z so that P (beta_w + beta_g + beta_o) / z is the per-GPU state.

    ZeRO stage 1 shards optimizer state, stage 2 also gradients, stage 3 and FSDP everything.
    """
    beta_w, beta_g, beta_o = betas
    total = sum(betas)
    held = {
        "ddp": total,
        "zero1": beta_w + beta_g + beta_o / N,
        "zero2": beta_w + (beta_g + beta_o) / N,
        "zero3": total / N,
        "fsdp": total / N,
    }
    if shard not in held:
        raise ValueError(f"unknown sharding mode {shard!r}")
    return total / held[shard]


def activation_per_sample(cfg: GpuConfig, A, a1=0.0, a2=0.0):
    """A + a1 L + a2 L^2: the reference A plus the sequence-length library candidates."""
    L = float(cfg.seq_len or 0)
    return A + a1 * L + a2 * L * L


def working_set(cfg: GpuConfig, A, G0, alpha_ckpt=0.5, a1=0.0, a2=0.0):
    """G_k = P (beta_w + beta_g + beta_o) / z + b A_k + G_0, per phase if A is an array."""
    betas = BYTES_PER_PARAMETER[cfg.precision]
    z = sharding_divisor(cfg.shard, cfg.N, betas)
    activation = activation_per_sample(cfg, A, a1, a2) * (alpha_ckpt if cfg.ckpt else 1.0)
    return cfg.P * sum(betas) / z + cfg.b * activation + G0


def oom_probability(G, R_gpu, tau_g):
    return sigmoid((G / R_gpu - 1.0) / tau_g)


MAX_OVERLAP = 0.95


def overlap(cfg: GpuConfig, th: dict):
    """omega, or omega + omega_slope log2 N when the overlap-by-N candidate is selected."""
    xp = array_namespace(*th.values())
    value = th["omega"] + th.get("omega_slope", 0.0) * np.log2(float(cfg.N))
    return xp.clip(value, 0.0, MAX_OVERLAP)


def step_time_terms(cfg: GpuConfig, th: dict) -> dict:
    """The compute/load bottleneck and the communication bracket of T_step, in seconds.

    Library candidates outside the reference form (ring latency, optimizer step, additive
    loading, overlap by N) read zero-default parameters, so a reference table still works.
    """
    xp = array_namespace(*th.values())
    betas = BYTES_PER_PARAMETER[cfg.precision]
    beta_g = betas[1]
    N = float(cfg.N)
    compute = th["theta_c"] * cfg.b * cfg.phi / cfg.F_gpu * (
        1.0 + th["kappa_ckpt"] * float(cfg.ckpt))
    load = th["theta_d"] * cfg.b / cfg.n_load
    allreduce = th["theta_a"] * 2.0 * (N - 1.0) / N * cfg.P * beta_g / cfg.B_ic
    latency = th["theta_l"] * np.log(N) + th.get("theta_n", 0.0) * 2.0 * (N - 1.0)
    optimizer = 0.0
    if cfg.B_mem:
        z = sharding_divisor(cfg.shard, cfg.N, betas)
        optimizer = th.get("theta_o", 0.0) * cfg.P / z * betas[2] / cfg.B_mem
    additive = th.get("busy_sum", 0.0) > 0.5
    return {
        "setup": th["theta_0"],
        "compute": compute,
        "load": load,
        "optimizer": optimizer,
        "busy": (compute + load) if additive else xp.maximum(compute, load),
        "communication": (1.0 - overlap(cfg, th)) * (allreduce + latency),
    }


def step_time(cfg: GpuConfig, th: dict):
    terms = step_time_terms(cfg, th)
    return terms["setup"] + terms["busy"] + terms["optimizer"] + terms["communication"]


def job_runtime(cfg: GpuConfig, th: dict):
    return th["theta_s"] + cfg.steps * step_time(cfg, th)


def utilization(cfg: GpuConfig, th: dict):
    return step_time_terms(cfg, th)["compute"] / step_time(cfg, th)


def required_memory(G_peak: float) -> float:
    return MEMORY_MARGIN * G_peak


def largest_batch(cfg: GpuConfig, A: float, G0: float, alpha_ckpt: float = 0.5,
                  a1: float = 0.0, a2: float = 0.0) -> int:
    """The largest batch fitting a fixed GPU: G_k <= R_gpu with the same 10% margin."""
    betas = BYTES_PER_PARAMETER[cfg.precision]
    z = sharding_divisor(cfg.shard, cfg.N, betas)
    state = cfg.P * sum(betas) / z
    activation = activation_per_sample(cfg, A, a1, a2) * (alpha_ckpt if cfg.ckpt else 1.0)
    return max(int((cfg.R_gpu / MEMORY_MARGIN - state - G0) // activation), 0)


def rapids_transfer_term(theta6, V, n, B_pcie):
    """Host-to-device transfer added inside the waves bracket (extension after v1)."""
    return theta6 * V / (n * B_pcie)


DEFAULT_GPU_PARAMS = {
    "theta_0": 0.01,
    "theta_c": 1.0,
    "theta_d": 1e-3,
    "theta_a": 1.0,
    "theta_l": 1e-3,
    "theta_s": 30.0,
    "omega": 0.2,
    # Library candidates, zero (absent) unless form discovery selects them.
    "theta_n": 0.0,
    "theta_o": 0.0,
    "omega_slope": 0.0,
    "busy_sum": 0.0,
    "a1": 0.0,
    "a2": 0.0,
    "kappa_ckpt": CHECKPOINT_RECOMPUTE,
    "A": 16e6,
    "G0": 1 * GiB,
    "alpha_ckpt": 0.5,
    "tau_g": 0.03,
    "sigma_step": 0.05,
    "sigma_G": 0.03,
}
