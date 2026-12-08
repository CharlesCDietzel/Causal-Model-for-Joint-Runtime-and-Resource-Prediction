"""Tier 3: stage runtime, its decomposition, and the memory outcomes."""

from __future__ import annotations

import numpy as np

from tcpp.model import SPARK_RESERVED, GiB, MiB, array_namespace

# Terms of the stage runtime equation, in the order "why is it slow?" reports them. The
# reference form uses compute, recompute, spill, shuffle, fixed and coordination; the rest
# are library candidates that stay zero unless form discovery selects them.
TERMS = ("compute", "task", "warm", "recompute", "sort", "spill", "shuffle",
         "shuffle_local", "straggler", "fixed", "coordination")

# Per-task features and the parameter multiplying each. Compute-like ones also take the
# machine-type speed factor.
TASK_PARAMS = {
    "compute": "theta1",
    "task": "theta_task",
    "warm": "theta_warm",
    "recompute": "theta_r",
    "sort": "theta_sort",
    "spill": "theta4",
    "shuffle": "theta5",
    "shuffle_local": "theta_shl",
}
SPEED_SCALED = frozenset({"compute", "task", "warm", "recompute", "sort"})

# Job-level coordination terms in m, and their parameters.
COORDINATION_PARAMS = {"log_m": "theta2", "m": "theta3", "m_log_m": "theta_mlogm",
                       "m2": "theta_m2"}


def waves(n, N):
    """Task waves: n / N, and at least one.

    Spark hands a freed slot the next task at once, so waves do not run in lockstep: 48
    tasks on 32 slots take about 1.5 task times when the tasks differ in size, as the split
    rule makes them (32 full splits and 16 remainders). Sort's 48-task input stage took
    13.2 s with 11.6 s of busy slot time; whole waves, ceil(n / N), would give 15.5 s.
    """
    xp = array_namespace(n, N)
    return xp.maximum(n / N, 1.0)


def slot_time(terms, n, N):
    """A stage's busy slot-seconds over N: its task time if it had the slots to itself.

    The per-task terms of ``runtime_terms`` are per wave; n / (waves N) of the slots are
    busy in a wave. Stage overheads (theta_0, coordination) hold no slot.
    """
    busy = sum(terms[name] for name in TASK_PARAMS)
    return n / (waves(n, N) * N) * busy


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


def task_features(v_in, v_sh, spill, g, r, m, B_disk, B_net, first=0.0):
    """Per-task cost features, each multiplying the parameter named in TASK_PARAMS.

    ``first`` is 1 for a task in its stage's first wave and 0 after; averaged over a
    stage's waves it is 1 / waves.
    """
    xp = array_namespace(v_in, g)
    return {
        "compute": v_in / (1.0 - g),
        # A fixed cost per task, mostly executor CPU: deserializing the task, opening the
        # split. Task durations show it as an intercept (2.3 s in Sort's sampling stage).
        "task": xp.ones_like(v_in),
        # Warm-up, paid by the first task on each slot: JIT compilation of the stage's
        # generated code, class loading, first reads. A join's scan running first had
        # tasks 2-4 s slower than its twin running second.
        "warm": first * xp.ones_like(v_in),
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


def recompute_tail(r, n, N):
    """Expected extra length, in full recomputes, of a stage's last task over its mean task.

    With a share r of cached partitions evicted, tasks mix hits and misses. The mean task
    recomputes r of a partition, but the stage ends with its last task, a miss with
    probability 1 - (1 - r)^min(n, N) in the final wave, which then runs (1 - r) of a
    recompute longer. K-Means at 80% of its cache resident: median task 0.48 s, slowest
    1.49 s, stage 1.53 s. Paid once per stage, so it fades as waves multiply.
    """
    xp = array_namespace(r, n, N)
    miss = 1.0 - xp.power(1.0 - xp.clip(r, 0.0, 1.0), xp.minimum(n, N))
    return (1.0 - r) * miss


def runtime_terms(V_in, V_sh, S, g, r, n, N, m, B_disk, B_net, th, speed=1.0, skew=0.0):
    """Each term of the stage runtime equation, in seconds."""
    xp = array_namespace(V_in, g, th["theta1"])
    w = waves(n, N)
    per_task = task_features(V_in / n, V_sh / n, S / n, g, r, m, B_disk, B_net, first=1.0 / w)
    terms = {}
    for name, param in TASK_PARAMS.items():
        scale = speed if name in SPEED_SCALED else 1.0
        terms[name] = w * th.get(param, 0.0) * scale * per_task[name]
    # The last task holds the hot key, or (recompute_tail) misses the cache, so it runs
    # on after the waves finish. It holds one slot, so it is not busy time.
    straggler = (th.get("theta_skew", 0.0) * skew
                 + th.get("theta_r", 0.0) * recompute_tail(r, n, N)) * speed * per_task["compute"]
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


# Within-run spread of executors' peaks, as a log standard deviation: the median over the
# 16 smoke-lease runs with memory samples (0.15 on 8 machines, 0.18 on one); the GC logs
# of leases de0a4ca6 and fa881f35 gave 0.146.
EXECUTOR_PEAK_SPREAD = 0.15


def largest_executor_factor(executors, spread=EXECUTOR_PEAK_SPREAD):
    """Expected largest of ``executors`` peaks over their median: exp(spread z(n)).

    A run's M_peak is its largest executor's, so it grows with the executor count while
    the model's terms describe a typical executor. z(n) is the expected largest of n
    standard normals, by Blom's approximation; z(1) = 0. Measured largest-over-median on
    the smoke lease: 1.21 at 4 executors, 1.34 at 32 (this gives 1.17 and 1.36).
    """
    from scipy.special import ndtri

    n = np.asarray(executors, dtype=float)
    return np.exp(spread * ndtri((n - 0.375) / (n + 0.25)))


def garbage_memory(M_garbage, beta_garbage, s_exec, gamma_garbage=0.0, evicted=0.0,
                   largest=1.0):
    """M_garbage (s_exec / 1 GiB)^beta_garbage (1 + gamma_garbage evicted): what the JVM has
    not yet collected at the peak, at the run's largest executor (``largest``, from
    `largest_executor_factor`).

    s_exec = s / (m e) is the input per executor. With heaps of 16 GiB and more, the observed
    peak's excess over the live heap grew as a power of it in every job of leases 1-3 and
    the smoke lease, with exponents 0.28-0.56: more data allocates more before G1 needs a
    collection. Input, total stage volume and the largest stage's volume per executor
    fitted equally well; they move together.

    ``evicted`` is the share of the cache that does not fit, max(0, 1 - 1/rho_c) with
    rho_c = C / U_e, zero for a job that caches nothing. A job that recomputes evicted
    partitions every iteration allocates far more: K-Means at rho = 2-5 peaked at
    18.5-19.7 GiB against 13.9 for the same input at generous memory, and G1 grew its
    committed heap toward M_e. K-Means on disk, which rereads evicted blocks, fitted
    gamma_garbage = 0.
    """
    xp = array_namespace(M_garbage, s_exec)
    return (M_garbage * xp.power(xp.maximum(s_exec, 1.0) / GiB, beta_garbage)
            * (1.0 + gamma_garbage * evicted) * largest)


def live_bound(M_e):
    """The most live data Spark's tasks and cache can hold, whatever spark.memory.fraction.

    Shrinking f_spark shrinks Spark's pool, U_e, so the tasks spill sooner, but not the
    heap: the heap metric counts what the tasks want to hold, and the freed heap fills
    with garbage. Bounding the live term by U_e made every pressure run's predicted peak
    fall with f_spark (to 0.78-0.98 of the generous run's), where the observed peaks of
    training runs at 2% held level (aggregation 1.0-1.4 GB against 1.05-1.12). Bounded by
    the heap, training pressure runs' peak error fell from 8.8% to 8.1% and their bias
    from +2.0% to +0.4%. The default pool, 0.6 (M_e - 300 MiB), fitted the same: neither
    bound binds on any stored run.
    """
    return M_e


def peak_memory(M_base, bound, concurrent, W, C, garbage=0.0, cap=np.inf):
    """M_peak = min(cap, M_base + garbage + min(bound, max_k concurrent_k W_k + C)).

    ``bound`` is `live_bound` (the heap), not Spark's pool U_e.

    ``concurrent`` is each stage's tasks at once per executor (`tier2.concurrent_tasks`).

    M_base is the live memory outside Spark's pools and ``garbage`` what the JVM has not
    yet collected (``garbage_memory``), which heap and RSS metrics count too. ``cap`` is
    M_e + M_cap_offset: the heap bounds the heap metric, and the process's memory outside
    it lifts RSS above (K-Means at 2 GiB executors peaked at M_e + 0.7 GiB), while a small
    heap's collections can hold the peak below it (the join's and Sort's fitted caps sit
    0.25 and 0.17 GiB under their 2 GiB heaps).
    """
    xp = array_namespace(M_base, W)
    live = xp.max(concurrent * W, axis=-1) + C
    return xp.minimum(cap, M_base + garbage + xp.minimum(bound, live))


def zero_spill_memory(concurrent, W, C, f_spark):
    """The closed-form M_req, needing only Tiers 1 and 2 (``concurrent`` as in peak_memory)."""
    xp = array_namespace(W)
    return SPARK_RESERVED + (xp.max(concurrent * W, axis=-1) + C) / f_spark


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
