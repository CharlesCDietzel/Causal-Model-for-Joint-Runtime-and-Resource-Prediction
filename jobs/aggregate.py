"""Group points by key and aggregate (workload family 2: shuffle-heavy SQL).

    spark-submit jobs/aggregate.py --input DIR --files N [--key key|zkey]

A hash aggregation with a partial aggregation before the shuffle and a final one after.
Nearly every key is distinct at these sizes, so the hash maps grow with each task's input
and fall back to sorting and spilling once they outgrow execution memory. ``zkey`` is
Zipf-distributed: the task holding the hottest keys gets far more rows than the rest.
The result goes to Spark's no-op sink.
"""

from __future__ import annotations

import argparse
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--files", type=int, required=True)
    parser.add_argument("--key", default="key", choices=["key", "zkey"])
    args = parser.parse_args()

    spark = SparkSession.builder.appName(f"aggregate-{args.key}-{args.files}").getOrCreate()
    paths = [f"{args.input}/part-{i:05d}.parquet" for i in range(args.files)]
    started = time.time()
    (spark.read.parquet(*paths)
     .groupBy(args.key)
     .agg(F.count("*").alias("n"), F.sum("f0"), F.avg("f1"), F.max("f2"), F.min("f3"))
     .write.format("noop").mode("overwrite").save())
    print(f"aggregate: seconds={time.time() - started:.1f}", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
