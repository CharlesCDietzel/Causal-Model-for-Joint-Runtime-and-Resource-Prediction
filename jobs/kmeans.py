"""K-Means on cached points (workload family 1: iterative ML with in-memory caching).

    spark-submit jobs/kmeans.py --input DIR --files N [--k 8] [--max-iter 10]
                                [--storage MEMORY_ONLY|MEMORY_AND_DISK]

The assembled feature vectors (columns f0, f1, ...) are cached. With MEMORY_ONLY,
partitions that do not fit are recomputed from Parquet on every iteration: the memory
cliff the model's h(rho) and recompute term describe. With MEMORY_AND_DISK they are
written to local disk once and reread instead. tol = 0 and uniform input keep the
iteration count at max_iter.
"""

from __future__ import annotations

import argparse
import time

from pyspark import StorageLevel
from pyspark.ml.clustering import KMeans
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import SparkSession


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--files", type=int, required=True)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--max-iter", type=int, default=10)
    parser.add_argument("--storage", default="MEMORY_ONLY",
                        choices=["MEMORY_ONLY", "MEMORY_AND_DISK"])
    args = parser.parse_args()

    spark = SparkSession.builder.appName(f"kmeans-{args.files}").getOrCreate()
    paths = [f"{args.input}/part-{i:05d}.parquet" for i in range(args.files)]
    points = spark.read.parquet(*paths)
    columns = [c for c in points.columns if c.startswith("f")]
    features = (VectorAssembler(inputCols=columns, outputCol="features")
                .transform(points).select("features"))
    features.persist(getattr(StorageLevel, args.storage))
    started = time.time()
    model = KMeans(k=args.k, maxIter=args.max_iter, tol=0.0, seed=1,
                   initMode="random").fit(features)
    print(f"kmeans: iterations={model.summary.numIter} cost={model.summary.trainingCost:.6g} "
          f"seconds={time.time() - started:.1f}", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
