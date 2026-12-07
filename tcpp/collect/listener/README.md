# TCPP Spark listener

A `SparkListener` that writes stage, task, SQL plan and memory events as JSON lines. Jobs need
no code changes.

Build for Scala 2.12 and Spark 3.5:

```bash
sbt package
# or, without sbt, with the Scala compiler Spark ships for spark-shell:
SPARK_HOME=/path/to/spark-3.5.1 ./build.sh
# pyspark's package is a Spark distribution too. Build against the cluster's version (3.5.1;
# the plugin uses Spark internals), with JDK 17, which Spark 3.5 runs on:
uv venv /tmp/spark351 --python 3.11 && uv pip install --python /tmp/spark351/bin/python pyspark==3.5.1
SPARK_HOME=/tmp/spark351/lib/python3.11/site-packages/pyspark \
  JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 tcpp/collect/listener/build.sh
```

Besides stages, tasks, jobs and SQL plans, it writes `executor_memory` (each executor's
memory metrics at every heartbeat: set `spark.executor.heartbeatInterval` for the sample
rate) and, at the end, `executor_peak` per executor. Stage peaks count executors only; the
driver's memory is in its own samples and peak.

The jar also holds an executor plugin, `TcppPlugin`, for M_base: each executor reports its
garbage collections, which the listener writes as `gc` lines (heap before and after, the
old generation after, Spark's on-heap pools). Since the JVM rarely collects the whole heap
at generous memory, the plugin also forces full collections, set by `spark.tcpp.gcProbe`:
`start` (default) once as each executor starts, before it gets tasks; `idle` also after an
executor has run no task for `spark.tcpp.gcProbeIdle` (1 s); `off` never.

Attach it to a job:

```bash
spark-submit \
  --jars target/scala-2.12/tcpp-listener_2.12-0.1.0.jar \
  --conf spark.extraListeners=org.apache.spark.tcpp.TcppListener \
  --conf spark.plugins=org.apache.spark.tcpp.TcppPlugin \
  --conf spark.tcpp.output=/path/to/events \
  --conf spark.executor.processTreeMetrics.enabled=true \
  --conf spark.executor.metrics.pollingInterval=1s \
  --conf spark.executor.heartbeatInterval=2s \
  --conf spark.sql.adaptive.enabled=false \
  job.py
```

Each application writes `<application id>.jsonl`. Load it with
`tcpp.collect.store.read_events` and `ingest_listener`.
