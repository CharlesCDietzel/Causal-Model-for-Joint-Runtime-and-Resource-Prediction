"""Tier 2: working set, memory pressure, spill, recomputation and GC."""

from __future__ import annotations

from tcpp.model import GiB, array_namespace, sigmoid

MIN_PRESSURE = 1e-9
# The largest GC share of task time the model allows: compute scales by 1 / (1 - g).
MAX_GC_FRACTION = 0.95


def working_set(V, n, skew, omega0, omega1, omega2, omega3=0.0, dr=0.0):
    """W_k = omega0 + omega1 (V / n) (1 + omega2 skew) + omega3 D r / n.

    The last term is a library candidate: a hash table holding the task's share of the D
    distinct keys, r bytes each. It is zero unless form discovery selects it.
    """
    return omega0 + omega1 * (V / n) * (1.0 + omega2 * skew) + omega3 * dr / n


def cache_per_executor(C_total, m, e):
    return C_total / (m * e)


def concurrent_tasks(n, c_e, m, e):
    """Tasks of one stage running at once on an executor: min(c_e, ceil(n / (m e))).

    A stage with fewer tasks than slots leaves slots idle: Sort's 64 reduce tasks on 8
    machines of 4 executors ran 2 per executor, not c_e = 8, and Spark's execution pool
    gives each active task up to 1/N of the pool, N the tasks active. Counting c_e there
    overpredicted Sort's peak at 100% on 8 machines by 84% and its rho fourfold. Tasks
    are taken as spread evenly over executors, as the listener saw (8 per host).
    """
    xp = array_namespace(n, c_e)
    return xp.minimum(c_e, xp.ceil(n / (m * e)))


def memory_pressure(concurrent, W, C, U_e):
    """rho = (concurrent W + C) / U_e, ``concurrent`` from `concurrent_tasks`."""
    return (concurrent * W + C) / U_e


def excess(rho):
    """1 - 1/rho clamped at zero, the share of demand that does not fit.

    The design's h(rho) leaves this unclamped, which makes spill negative for rho < 1.
    """
    xp = array_namespace(rho)
    return xp.maximum(1.0 - 1.0 / xp.maximum(rho, MIN_PRESSURE), 0.0)


def spill_probability(rho, tau):
    return sigmoid((rho - 1.0) / tau)


def h(rho, tau):
    return excess(rho) * spill_probability(rho, tau)


def spill_amount(rho, lam, base):
    """Bytes spilled given that the stage spills; h(rho) is this times P(S > 0)."""
    return lam * base * excess(rho)


def spill_base(V_in, V_sh, writes_shuffle):
    """V_sh, or V_in for a stage writing no shuffle (a final sort still spills)."""
    xp = array_namespace(V_in, V_sh, writes_shuffle)
    return xp.where(writes_shuffle > 0, V_sh, V_in)


def gc_fraction(rho, M_e, gamma0, gamma1, gamma2, g_max):
    xp = array_namespace(rho, gamma0, gamma1)
    log_rho = xp.log(xp.maximum(rho, MIN_PRESSURE))
    return g_max * sigmoid(gamma0 + gamma1 * log_rho + gamma2 * xp.log(M_e / GiB))
