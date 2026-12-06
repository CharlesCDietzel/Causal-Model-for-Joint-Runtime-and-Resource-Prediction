"""Sort points by one column (workload family 4, the control; here, the shuffle-spill case).

    spark-submit jobs/sort.py --input DIR --files N

A global sort shuffles every byte, and its tasks spill once their sort buffers outgrow
execution memory. The result goes to Spark's no-op sink, so output I/O does not mask it.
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

    spark = SparkSession.builder.appName(f"sort-{args.files}").getOrCreate()
    paths = [f"{args.input}/part-{i:05d}.parquet" for i in range(args.files)]
    started = time.time()
    spark.read.parquet(*paths).orderBy("f0").write.format("noop").mode("overwrite").save()
    print(f"sort: seconds={time.time() - started:.1f}", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
