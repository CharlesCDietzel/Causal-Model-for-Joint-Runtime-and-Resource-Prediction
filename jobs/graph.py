"""Synthetic R-MAT edges as Parquet part files, the input of jobs/pagerank.py.

    python jobs/graph.py OUT --files 64 [--edges 16777216] [--scale 26]
                         [--row-group-rows 524288] [--seed 0]

Each part holds ``edges`` directed edges (int64 columns src and dst) over 2^scale vertices,
drawn by the R-MAT recursion with Graph500's quadrant probabilities (0.57, 0.19, 0.19,
0.05), so in- and out-degrees are heavy-tailed, as in web and social graphs. Vertex ids
then go through a fixed odd-multiplier bijection, so the hottest vertices do not share a
hash partition. A part is uncompressed, 16 bytes per edge: 256 MiB by default.

Part i depends only on the seed and i, so every node writes identical copies (decision 5)
and a run at input fraction f reads the first f x TOTAL_FILES parts. Edges are drawn
independently, so those parts are an edge sample of the full graph: the number of
distinct vertices, and with it the rank vector and the shuffle of contributions, grows
more slowly than the edge count. That is the "unique pages" effect that makes PageRank's
shuffle volume non-linear in input size (ARCHITECTURE.md, Workload priorities).
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

QUADRANTS = (0.57, 0.19, 0.19)  # a, b, c; d = 0.05 (Graph500)
MULTIPLIER = 0x9E3779B97F4A7C15  # odd, so v -> v * MULTIPLIER mod 2^scale is a bijection


def part_path(out: str | Path, index: int) -> Path:
    return Path(out) / f"part-{index:05d}.parquet"


def rmat(rng: np.random.Generator, edges: int, scale: int) -> tuple[np.ndarray, np.ndarray]:
    a, b, c = QUADRANTS
    src = np.zeros(edges, dtype=np.uint64)
    dst = np.zeros(edges, dtype=np.uint64)
    for level in range(scale):
        u = rng.random(edges)
        bit = np.uint64(1) << np.uint64(level)
        src |= np.where(u >= a + b, bit, np.uint64(0))  # quadrants c and d: lower half
        dst |= np.where(((u >= a) & (u < a + b)) | (u >= a + b + c), bit, np.uint64(0))
    mask = np.uint64((1 << scale) - 1)
    multiplier = np.uint64(MULTIPLIER)
    with np.errstate(over="ignore"):  # wrapping multiplication is the point
        return ((src * multiplier) & mask).astype(np.int64), \
               ((dst * multiplier) & mask).astype(np.int64)


def write_part(out: str, index: int, edges: int, scale: int, seed: int,
               row_group_rows: int) -> None:
    path = part_path(out, index)
    if path.exists():
        return
    src, dst = rmat(np.random.default_rng([seed, index]), edges, scale)
    partial = path.with_suffix(".tmp")
    pq.write_table(pa.table({"src": src, "dst": dst}), partial, compression="none",
                   row_group_size=row_group_rows)
    partial.rename(path)  # a part that exists is complete


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out")
    parser.add_argument("--files", type=int, required=True)
    parser.add_argument("--edges", type=int, default=2**24)
    parser.add_argument("--scale", type=int, default=26)
    parser.add_argument("--row-group-rows", type=int, default=2**19)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) // 2, 1))
    args = parser.parse_args(argv)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(write_part, args.out, i, args.edges, args.scale, args.seed,
                               args.row_group_rows) for i in range(args.files)]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
