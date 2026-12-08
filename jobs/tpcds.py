"""A TPC-DS query (workload family 2: join-heavy SQL).

    spark-submit jobs/tpcds.py --input ROOT --scale SF [--query q25]

ROOT holds jobs/tpcds_data.py's datasets; the run reads the one at scale factor SF, every
part of every table the query reads. The query text is jobs/tpcds/<query>.sql. Broadcast
joins are disabled, so every join is a sort-merge join and the plan is the same at every
scale factor: with them on, Spark would broadcast a table at a small scale factor and
shuffle it at a large one. Runtime bloom filters are disabled too: Spark adds them only
when the filtered scan exceeds 10 GB, which query 25's store_sales did at 100% and not at
25%, adding a stage per filter. The result goes to Spark's no-op sink.
"""

from __future__ import annotations

import argparse
import time

import tpcds_data  # jobs/, the script's own directory
from pyspark.sql import SparkSession


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--scale", type=int, required=True)
    parser.add_argument("--query", default="q25")
    args = parser.parse_args()

    spark = (SparkSession.builder.appName(f"tpcds-{args.query}-sf{args.scale}")
             .config("spark.sql.autoBroadcastJoinThreshold", "-1")
             # Off for the same reason: it filters a scan over 10 GB, so it changes the
             # plan between sizes (query 25 at 100% on the December 2026 smoke lease).
             .config("spark.sql.optimizer.runtime.bloomFilter.enabled", "false")
             .getOrCreate())
    data = tpcds_data.dataset(args.input, args.scale)
    for table in tpcds_data.query_tables(args.query):
        paths = [str(p) for p in tpcds_data.parts(data, table)]
        if not paths:
            raise SystemExit(f"{data} has no {table}: run jobs/tpcds_data.py generate")
        spark.read.parquet(*paths).createOrReplaceTempView(table)
    started = time.time()
    spark.sql(tpcds_data.query_text(args.query)).write.format("noop").mode("overwrite").save()
    print(f"tpcds: query={args.query} seconds={time.time() - started:.1f}", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
