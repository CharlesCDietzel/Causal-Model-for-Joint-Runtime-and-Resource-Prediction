"""Synthetic points as Parquet part files, the input of the kmeans and sort jobs.

    python jobs/points.py OUT --files 64 [--rows 1048576] [--features 32]
                          [--row-group-rows 32768] [--seed 0]

Each part holds ``rows`` uniform random points in [0, 1)^features, uncompressed, so a part
is about rows x features x 8 bytes (256 MiB by default). Spark's Parquet reader holds a
whole row group of each task's split in heap outside the unified memory pool, so the row
group size sets how much user memory each task needs: 8 MiB by default, 256 MiB with one
row group per part. Part i depends only on the seed and
i, so every node can write identical copies locally (decision 5: input on local disk), and
a run at input fraction f reads the first f x TOTAL_FILES parts. Uniform points keep K-Means
from converging early, so every run does the same number of iterations.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def part_path(out: str | Path, index: int) -> Path:
    return Path(out) / f"part-{index:05d}.parquet"


def write_part(out: str, index: int, rows: int, features: int, seed: int,
               row_group_rows: int) -> None:
    path = part_path(out, index)
    if path.exists():
        return
    values = np.random.default_rng([seed, index]).random((features, rows))  # column-major
    table = pa.table({f"f{j}": values[j] for j in range(features)})
    partial = path.with_suffix(".tmp")
    pq.write_table(table, partial, compression="none", row_group_size=row_group_rows)
    partial.rename(path)  # a part that exists is complete


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out")
    parser.add_argument("--files", type=int, required=True)
    parser.add_argument("--rows", type=int, default=2**20)
    parser.add_argument("--features", type=int, default=32)
    parser.add_argument("--row-group-rows", type=int, default=2**15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) // 2, 1))
    args = parser.parse_args(argv)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(write_part, args.out, i, args.rows, args.features, args.seed,
                               args.row_group_rows) for i in range(args.files)]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
