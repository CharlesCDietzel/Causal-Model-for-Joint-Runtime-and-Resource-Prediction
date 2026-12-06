"""Tier 3: stage runtime, its decomposition, and the memory outcomes."""

from __future__ import annotations

import numpy as np

from tscm.model import SPARK_RESERVED, MiB, array_namespace

# Terms of the stage runtime equation, in the order "why is it slow?" reports them. The
# reference form uses compute, recompute, spill, shuffle, fixed and coordination; the rest
# are library candidates that stay zero unless form discovery selects them.
TERMS = ("compute", "recompute", "sort", "spill", "shuffle", "shuffle_local", "straggler",
         "fixed", "coordination")

# Per-task features and the parameter multiplying each. Compute-like ones also take the
# machine-type speed factor.
TASK_PARAMS = {
    "compute": "theta1",
    "recompute": "theta_r",
    "sort": "theta_sort",
    "spill": "theta4",
    "shuffle": "theta5",
    "shuffle_local": "theta_shl",
}
SPEED_SCALED = frozenset({"compute", "recompute", "sort"})

# Job-level coordination terms in m, and their parameters.
COORDINATION_PARAMS = {"log_m": "theta2", "m": "theta3", "m_log_m": "theta_mlogm",
                       "m2": "theta_m2"}


def waves(n, N):
    xp = array_namespace(n, N)
    return xp.ceil(n / N)


MIN_SHARE = 0.05  # queueing form: a link never keeps less than 5% of its bandwidth


def slowdown(beta, L, queueing=0.0):
    """Interference slowdown factor: 1 + beta L, or 1 / (1 - beta L) for the queueing form.

    L is normalized by the bandwidth it shares, so beta L acts as a utilization; the M/M/1
    delay grows without bound as it nears 1, which MIN_SHARE caps.
    """
    xp = array_namespace(beta, L, queueing)
    queue = 1.0 / xp.maximum(1.0 - beta * L, MIN_SHARE)
    return xp.where(queueing > 0, queue, 1.0 + beta * L)


def effective_bandwidths(B_disk, B_net, beta_d, beta_n, L_disk, L_net, queueing=0.0):
    return (B_disk / slowdown(beta_d, L_disk, queueing),
            B_net / slowdown(beta_n, L_net, queueing))


def compute_speed(kappa, beta_c, L_node, queueing=0.0):
    """Multiplier on theta_1: machine-type speed factor times co-location slowdown."""
    return kappa * slowdown(beta_c, L_node, queueing)


def task_features(v_in, v_sh, spill, g, r, m, B_disk, B_net):
    """Per-task cost features, each multiplying the parameter named in TASK_PARAMS."""
    xp = array_namespace(v_in, g)
    return {
        "compute": v_in / (1.0 - g),
        "recompute": r * v_in / (1.0 - g),
        # In-task sort or tree aggregation: n log n comparisons, with n in MiB of input.
        "sort": v_in * xp.log1p(v_in / MiB) / (1.0 - g),
        "spill": spill / B_disk,
        "shuffle": v_sh / B_net * (m - 1.0) / m,
        "shuffle_local": v_sh / B_disk,
    }


def task_cost(features, th, speed=1.0):
    """Predicted task duration: the sum of features times their parameters.

    Parameters missing from ``th`` count as zero, so a reference-form table still works.
    """
    total = 0.0
    for name, param in TASK_PARAMS.items():
        if param not in th:
            continue
        scale = speed if name in SPEED_SCALED else 1.0
        total = total + th[param] * scale * features[name]
    return total


def coordination(m, th):
    """Job-level coordination time: the selected terms among log m, m, m log m and m^2."""
    xp = array_namespace(m, th.get("theta2", 0.0))
    features = {"log_m": xp.log(m), "m": m, "m_log_m": m * xp.log(m), "m2": m * m}
    return sum(th.get(param, 0.0) * features[name] for name, param in COORDINATION_PARAMS.items())


def runtime_terms(V_in, V_sh, S, g, r, n, N, m, B_disk, B_net, th, speed=1.0, skew=0.0):
    """Each term of the stage runtime equation, in seconds."""
    xp = array_namespace(V_in, g, th["theta1"])
    w = waves(n, N)
    per_task = task_features(V_in / n, V_sh / n, S / n, g, r, m, B_disk, B_net)
    terms = {}
    for name, param in TASK_PARAMS.items():
        scale = speed if name in SPEED_SCALED else 1.0
        terms[name] = w * th.get(param, 0.0) * scale * per_task[name]
    # The last task holds the hot key, so it runs once more after the waves finish.
    straggler = th.get("theta_skew", 0.0) * speed * skew * per_task["compute"]
    terms["straggler"] = straggler * xp.ones_like(w)
    terms["fixed"] = th["theta0"] * xp.ones_like(w)
    terms["coordination"] = coordination(m, th) * xp.ones_like(w)
    return {name: terms[name] for name in TERMS}


def cpu_utilization(terms, T, n, N):
    """Compute time over stage time, scaled by the share of slots a wave actually fills."""
    xp = array_namespace(T)
    occupancy = xp.minimum(n / (waves(n, N) * N), 1.0)
    busy = terms["compute"] + terms["recompute"] + terms.get("sort", 0.0)
    return xp.clip(occupancy * busy / T, 0.0, 1.0)


def peak_memory(M_base, U_e, c_e, W, C):
    """M_peak = M_base + min(U_e, max_k c_e W_k + C)."""
    xp = array_namespace(M_base, W)
    return M_base + xp.minimum(U_e, xp.max(c_e * W, axis=-1) + C)


def zero_spill_memory(c_e, W, C, f_spark):
    """The closed-form M_req, needing only Tiers 1 and 2."""
    xp = array_namespace(W)
    return SPARK_RESERVED + (xp.max(c_e * W, axis=-1) + C) / f_spark


def nnls_features(V_in, V_sh, S, g, n, N, m, B_disk, B_net) -> np.ndarray:
    """The six-column Ernest-style design for one stage, ordered theta_0..theta_5.

    Kept as the initialization and the baseline; see Fitting procedure, step 3.
    """
    w = np.ceil(n / N)
    per_task = task_features(V_in / n, V_sh / n, S / n, g, 0.0, m, B_disk, B_net)
    return np.column_stack(
        [
            np.ones_like(w),
            w * per_task["compute"],
            np.log(m),
            m,
            w * per_task["spill"],
            w * per_task["shuffle"],
        ]
    )
