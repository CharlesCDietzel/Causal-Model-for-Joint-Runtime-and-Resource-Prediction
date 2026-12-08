"""PageRank on an edge list (workload family 2: graph, shuffle-heavy and iterative).

    spark-submit jobs/pagerank.py --input DIR --files N [--iterations 10]
                                  [--storage MEMORY_AND_DISK|MEMORY_ONLY]

The input is jobs/graph.py's R-MAT edges. The algorithm is Spark's own example
(examples/src/main/python/pagerank.py) written with DataFrames, so execution memory is
Spark's unified pool and not Python workers' heaps, which rho does not measure:

1. Each edge gets the weight 1/outdegree(src), and the weighted links are cached,
   hash-partitioned by src (the join that attaches the out-degree leaves them so).
2. Every vertex with an out-edge starts at rank 1.
3. Each iteration joins the links with the ranks on src, sends rank x weight to dst and
   sums by dst: rank = 0.15 + 0.85 x sum. Vertices with no in-edge drop out, as in the
   example. The new ranks are cached and counted, which truncates the plan, and the old
   ones released, so every iteration runs the same stages (one iteration index each).

Ranks are grouped by dst into as many partitions as the links, so the join reads both
co-partitioned and shuffles only the contributions. Broadcast joins are disabled, so
the plan is the same at every input size. ``--storage`` sets the links' storage level;
the default is what DataFrame.cache() uses.
"""

from __future__ import annotations

import argparse
import time

from pyspark import StorageLevel
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

DAMPING = 0.85


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--files", type=int, required=True)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--storage", default="MEMORY_AND_DISK",
                        choices=["MEMORY_AND_DISK", "MEMORY_ONLY"])
    args = parser.parse_args()

    spark = (SparkSession.builder.appName(f"pagerank-{args.files}")
             .config("spark.sql.autoBroadcastJoinThreshold", "-1")
             # Off for the same reason: it filters a scan over 10 GB, so it changes the
             # plan between sizes (query 25 at 100% on the December 2026 smoke lease).
             .config("spark.sql.optimizer.runtime.bloomFilter.enabled", "false")
             .getOrCreate())
    paths = [f"{args.input}/part-{i:05d}.parquet" for i in range(args.files)]
    edges = spark.read.parquet(*paths)
    started = time.time()
    degree = edges.groupBy("src").agg(F.count("*").alias("degree"))
    links = (edges.join(degree, "src")
             .select("src", "dst", (1.0 / F.col("degree")).alias("weight"))
             .persist(getattr(StorageLevel, args.storage)))
    ranks = (links.select(F.col("src").alias("id")).distinct()
             .withColumn("rank", F.lit(1.0)).persist(StorageLevel.MEMORY_AND_DISK))
    vertices = ranks.count()
    for _ in range(args.iterations):
        updated = (links.join(ranks, links["src"] == ranks["id"])
                   .groupBy("dst").agg(F.sum(F.col("rank") * F.col("weight")).alias("total"))
                   .select(F.col("dst").alias("id"),
                           (1.0 - DAMPING + DAMPING * F.col("total")).alias("rank"))
                   .persist(StorageLevel.MEMORY_AND_DISK))
        updated.count()
        ranks.unpersist()
        ranks = updated
    # One aggregation, not ranks.count(): a second count of the last cached ranks has the
    # plan of the iteration that built them, so it would share their stages' signatures.
    ranked, total = ranks.agg(F.count("*"), F.sum("rank")).first()
    print(f"pagerank: vertices={vertices} ranked={ranked} rank_sum={total:.6g} "
          f"seconds={time.time() - started:.1f}", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
