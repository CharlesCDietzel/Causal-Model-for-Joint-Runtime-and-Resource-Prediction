"""Self-join points on a uniform key (workload family 2: shuffle-heavy SQL).

    spark-submit jobs/join.py --input DIR --files N

A sort-merge join: both sides are shuffled by key and sorted, and the sorts spill once
they outgrow execution memory. Broadcast joins are disabled, so the plan is the same at
every input size. With R rows and keys uniform over D values, about R^2 / D rows match
(points.KEY_DOMAIN). The result goes to Spark's no-op sink.
"""

from __future__ import annotations

import argparse
import time

from pyspark.sql import SparkSession


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--files", type=int, required=True)
    args = parser.parse_args()

    spark = (SparkSession.builder.appName(f"join-{args.files}")
             .config("spark.sql.autoBroadcastJoinThreshold", "-1")
             # Off for the same reason: it filters a scan over 10 GB, so it changes the
             # plan between sizes (query 25 at 100% on the December 2026 smoke lease).
             .config("spark.sql.optimizer.runtime.bloomFilter.enabled", "false")
             .getOrCreate())
    paths = [f"{args.input}/part-{i:05d}.parquet" for i in range(args.files)]
    points = spark.read.parquet(*paths)
    # Each side carries half the features, so reduce tasks hold enough data to spill
    # rather than fail when execution memory is shrunk (a sorter needs a whole page).
    features = [c for c in points.columns if c.startswith("f")]
    half = len(features) // 2
    left = points.select("key", *features[:half])
    right = points.select("key", *features[half:])
    started = time.time()
    left.join(right, "key").write.format("noop").mode("overwrite").save()
    print(f"join: seconds={time.time() - started:.1f}", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
