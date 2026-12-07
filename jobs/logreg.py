"""Multinomial logistic regression by L-BFGS (workload family 1: iterative ML with caching).

    spark-submit jobs/logreg.py --input DIR --files N [--classes 10] [--max-iter 10]
                                [--reg 0.01]

The label is one of ``classes`` bands of the mean of f0..f7, moved up one band wherever
f2 < 0.1, so about 10% of points contradict the bands. Spark's L-BFGS stops early once the
gradient is below 1e-8 even with tol = 0, and a binary label over these features
converged in 9-10 iterations, a count that moved with the input size. With 10 classes
(330 coefficients) it had not converged after 100 iterations on 0.13-0.5 million points, so
every run does max_iter iterations, as the model's iteration count assumes.

Spark's LogisticRegression standardizes the features in one pass, then packs them into
blocks it caches itself at MEMORY_AND_DISK, whatever the input's storage level. Each
iteration is one pass over those blocks (a treeAggregate of the loss and gradient), so
once the blocks outgrow the storage pool, iterations reread evicted blocks from local
disk instead of recomputing them: the reread side of the memory cliff, where K-Means with
MEMORY_ONLY shows the recompute side. L-BFGS's line search evaluates the loss once or more
per iteration, so 10 iterations made 12-14 passes on the local cluster, and the count is
the passes, not max_iter (experiments/fit_store.py, ITERATION_PARAM).

Spark's ML uid is in the cached blocks' RDD name; signatures strip it
(tscm.collect.signatures).
"""

from __future__ import annotations

import argparse
import time

from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--files", type=int, required=True)
    parser.add_argument("--classes", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=10)
    parser.add_argument("--reg", type=float, default=0.01)
    args = parser.parse_args()

    spark = SparkSession.builder.appName(f"logreg-{args.files}").getOrCreate()
    paths = [f"{args.input}/part-{i:05d}.parquet" for i in range(args.files)]
    points = spark.read.parquet(*paths)
    columns = [c for c in points.columns if c.startswith("f")]
    mean = sum(F.col(f"f{j}") for j in range(8)) / 8.0
    shifted = F.floor(mean * args.classes) + F.when(F.col("f2") < 0.1, 1).otherwise(0)
    label = (shifted % args.classes).cast("double")
    data = (VectorAssembler(inputCols=columns, outputCol="features")
            .transform(points.withColumn("label", label)).select("features", "label"))
    started = time.time()
    model = LogisticRegression(maxIter=args.max_iter, regParam=args.reg, tol=0.0,
                               family="multinomial").fit(data)
    print(f"logreg: iterations={model.summary.totalIterations} "
          f"loss={model.summary.objectiveHistory[-1]:.6g} "
          f"seconds={time.time() - started:.1f}", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
