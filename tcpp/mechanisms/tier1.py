"""Tier 1: data volumes and task counts. Nothing here depends on machines or memory."""

from __future__ import annotations

from tcpp.model import MiB, array_namespace


def log_volume(a, b, phi, log_s, z, sat=None, log_dr=0.0):
    """log V_k = a_k + b_k log s + phi_k' z(d, p), capped at sat_k + log(D r) when given.

    The cap is the saturating library candidate: an aggregation emits at most one record per
    distinct key. With sat at SAT_OFF it never binds and the reference power law remains.
    """
    xp = array_namespace(a, b, phi, log_s, z, sat)
    linear = a + b * log_s + xp.sum(phi * z, axis=-1)
    if sat is None:
        return linear
    return xp.minimum(linear, sat + log_dr)


OPEN_COST = 4 * MiB  # spark.sql.files.openCostInBytes, Spark's default


def input_tasks(s, file_bytes, N, partition_bytes, open_cost=OPEN_COST):
    """Tasks of a stage reading the job's input files: Spark 3.5's file-source split rule.

    FilePartition.getFilePartitions, for ceil(s / file_bytes) files of equal size: splits
    are min(maxPartitionBytes, max(openCost, (s + files openCost) / N)) bytes, so a small
    input still gets about one task per core; each file is cut into whole splits plus a
    remainder, and remainders are packed together while a partition stays under one split
    (each counted with the open cost). It depends on bytes on disk, not on the bytes a
    stage reads: a scan reading 2 of 34 columns gets as many tasks as one reading all.
    """
    xp = array_namespace(s, file_bytes, N, partition_bytes)
    # The tolerance keeps s / (s / F) from rounding up to F + 1.
    files = xp.maximum(xp.ceil(s / file_bytes * (1.0 - 1e-9)), 1.0)
    size = s / files
    split = xp.minimum(partition_bytes, xp.maximum(open_cost, (s + files * open_cost) / N))
    full = xp.floor(size / split * (1.0 + 1e-9))
    rest = xp.maximum(size - full * split, 0.0)
    has_rest = rest > 1e-6 * split
    per_partition = 1.0 + xp.floor(xp.maximum(split - rest, 0.0) / (rest + open_cost))
    packed = xp.where(has_rest, xp.ceil(files / per_partition), 0.0)
    return xp.maximum(files * full + packed, 1.0)


def tasks(s, file_bytes, N, partition_bytes, shuffle_partitions, is_input, is_shuffle,
          fixed_tasks):
    """n_k: Spark's split rule for input stages, the configured partitions for shuffle stages."""
    xp = array_namespace(s, file_bytes, N, partition_bytes, shuffle_partitions)
    by_files = input_tasks(s, file_bytes, N, partition_bytes)
    return xp.where(is_input, by_files, xp.where(is_shuffle, shuffle_partitions, fixed_tasks))
