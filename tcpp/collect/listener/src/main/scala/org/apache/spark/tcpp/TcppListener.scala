package org.apache.spark.tcpp

import java.io.{BufferedWriter, File, FileWriter}

import scala.collection.mutable

import org.apache.spark.SparkConf
import org.apache.spark.executor.{ExecutorMetrics, TaskMetrics}
import org.apache.spark.scheduler._
import org.apache.spark.sql.execution.ui.SparkListenerSQLExecutionStart
import org.apache.spark.storage.{BlockUpdatedInfo, RDDBlockId}

/**
 * Writes one JSON line per event to ${spark.tcpp.output}/<application id>.jsonl, including
 * the garbage collections `TcppPlugin` reports from executors, when it is enabled.
 *
 * It lives under org.apache.spark because RDDInfo.scope, which holds the operator names that
 * stage signatures hash, is private[spark]. Nothing here changes the job.
 */
class TcppListener(conf: SparkConf) extends SparkListener {

  private val outputDir = conf.get("spark.tcpp.output", "tcpp-events")
  private val pending = mutable.ArrayBuffer.empty[String]
  private var writer: Option[BufferedWriter] = None

  // Per-stage state, keyed by (stage id, attempt).
  private val peakMemory = mutable.Map.empty[(Int, Int), Long].withDefaultValue(0L)
  // Each executor's peak over the application, the driver's included.
  private val executorPeak = mutable.Map.empty[String, Long].withDefaultValue(0L)
  // Bytes of cached RDD blocks in memory, per executor and per block.
  private val cached = mutable.Map.empty[String, mutable.Map[String, Long]]
  private var maxExecutorCache = 0L

  private def emit(line: String): Unit = synchronized {
    writer match {
      case Some(out) =>
        out.write(line)
        out.newLine()
      case None => pending += line
    }
  }

  override def onApplicationStart(event: SparkListenerApplicationStart): Unit = synchronized {
    val appId = event.appId.getOrElse(s"app-${event.time}")
    new File(outputDir).mkdirs()
    val out = new BufferedWriter(new FileWriter(new File(outputDir, s"$appId.jsonl")))
    writer = Some(out)
    pending.foreach { line =>
      out.write(line)
      out.newLine()
    }
    pending.clear()
    emit(Json.obj("event" -> "app_start", "time" -> event.time, "app_id" -> appId))
  }

  override def onApplicationEnd(event: SparkListenerApplicationEnd): Unit = synchronized {
    executorPeak.toSeq.sortBy(_._1).foreach { case (executor, peak) =>
      emit(Json.obj("event" -> "executor_peak", "executor_id" -> executor, "memory" -> peak))
    }
    emit(Json.obj("event" -> "app_end", "time" -> event.time))
    writer.foreach(_.close())
    writer = None
  }

  override def onExecutorAdded(event: SparkListenerExecutorAdded): Unit = {
    emit(Json.obj(
      "event" -> "executor_added",
      "time" -> event.time,
      "executor_id" -> event.executorId,
      "host" -> event.executorInfo.executorHost,
      "cores" -> event.executorInfo.totalCores))
  }

  override def onExecutorRemoved(event: SparkListenerExecutorRemoved): Unit = {
    emit(Json.obj(
      "event" -> "executor_removed",
      "time" -> event.time,
      "executor_id" -> event.executorId,
      "reason" -> event.reason))
  }

  override def onJobStart(event: SparkListenerJobStart): Unit = {
    val sqlId = Option(event.properties)
      .flatMap(p => Option(p.getProperty("spark.sql.execution.id")))
      .map(_.toLong)
    emit(Json.obj(
      "event" -> "job",
      "job_id" -> event.jobId,
      "stage_ids" -> event.stageIds,
      "sql_execution_id" -> sqlId))
  }

  override def onOtherEvent(event: SparkListenerEvent): Unit = event match {
    case start: SparkListenerSQLExecutionStart =>
      emit(Json.obj(
        "event" -> "sql",
        "execution_id" -> start.executionId,
        "physical_plan" -> start.physicalPlanDescription))
    case gc: TcppCollection =>
      emit(Json.obj(
        "event" -> "gc",
        "time" -> gc.time,
        "executor_id" -> gc.executorId,
        "host" -> gc.host,
        "collector" -> gc.collector,
        "action" -> gc.action,
        "cause" -> gc.cause,
        "probe" -> gc.probe,
        "duration_ms" -> gc.durationMs,
        "heap_before" -> gc.heapBefore,
        "heap_after" -> gc.heapAfter,
        "heap_committed" -> gc.heapCommitted,
        "old_after" -> gc.oldAfter,
        "execution" -> gc.execution,
        "storage" -> gc.storage,
        "non_heap" -> gc.nonHeap))
    case _ =>
  }

  /** Memory in use: the larger of the JVM's heap and the process's RSS, or Spark's pools. */
  private def used(metrics: ExecutorMetrics): Long = {
    val process = Seq("JVMHeapMemory", "ProcessTreeJVMRSSMemory").map(metrics.getMetricValue).max
    val onHeap = metrics.getMetricValue("OnHeapExecutionMemory") +
      metrics.getMetricValue("OnHeapStorageMemory")
    math.max(process, onHeap)
  }

  /**
   * Stage peaks count executors only. The driver's heartbeats carry stage keys too, and
   * before December 2026 they entered the stage peak, so a run's M_peak could be the
   * driver's memory (8 GiB on the leases) rather than an executor's.
   */
  private def recordPeak(key: (Int, Int), executor: String,
                         metrics: ExecutorMetrics): Unit = synchronized {
    if (metrics != null) {
      val value = used(metrics)
      if (executor != "driver") peakMemory(key) = math.max(peakMemory(key), value)
      executorPeak(executor) = math.max(executorPeak(executor), value)
    }
  }

  private val sampled = Seq("JVMHeapMemory", "ProcessTreeJVMRSSMemory", "OnHeapExecutionMemory",
    "OnHeapStorageMemory", "OffHeapExecutionMemory", "OffHeapStorageMemory")

  /**
   * One memory sample per executor heartbeat (spark.executor.heartbeatInterval): each
   * metric's peak since the last heartbeat, over the stages the executor ran. Executors
   * poll every spark.executor.metrics.pollingInterval, so a peak between polls is missed.
   * Heartbeats with no running stage carry no metrics and give no sample.
   */
  override def onExecutorMetricsUpdate(event: SparkListenerExecutorMetricsUpdate): Unit = {
    event.executorUpdates.foreach { case (key, metrics) => recordPeak(key, event.execId, metrics) }
    val updates = event.executorUpdates.values.filter(_ != null).toSeq
    if (updates.nonEmpty) {
      val peaks = sampled.map(name => name -> updates.map(_.getMetricValue(name)).max)
      emit(Json.obj(Seq(
        "event" -> "executor_memory",
        "time" -> System.currentTimeMillis(),
        "executor_id" -> event.execId,
        "used" -> updates.map(used).max) ++ peaks: _*))
    }
  }

  override def onBlockUpdated(event: SparkListenerBlockUpdated): Unit = {
    val info: BlockUpdatedInfo = event.blockUpdatedInfo
    info.blockId match {
      case block: RDDBlockId => synchronized {
        val blocks = cached.getOrElseUpdate(info.blockManagerId.executorId, mutable.Map.empty)
        if (info.memSize > 0) blocks(block.name) = info.memSize else blocks.remove(block.name)
        maxExecutorCache = math.max(maxExecutorCache, blocks.values.sum)
      }
      case _ =>
    }
  }

  override def onTaskEnd(event: SparkListenerTaskEnd): Unit = {
    recordPeak((event.stageId, event.stageAttemptId), event.taskInfo.executorId,
      event.taskExecutorMetrics)
    val metrics: TaskMetrics = event.taskMetrics
    if (metrics != null) {
      emit(Json.obj(
        "event" -> "task",
        "stage_id" -> event.stageId,
        "stage_attempt" -> event.stageAttemptId,
        "task_id" -> event.taskInfo.taskId,
        "executor_id" -> event.taskInfo.executorId,
        "host" -> event.taskInfo.host,
        "locality" -> event.taskInfo.taskLocality.toString,
        "successful" -> event.taskInfo.successful,
        // Wall-clock launch and finish: a stage's wait for another's slots is measured
        // from these rather than inferred from run times.
        "launch_time" -> event.taskInfo.launchTime,
        "finish_time" -> event.taskInfo.finishTime,
        "duration_ms" -> event.taskInfo.duration,
        "executor_run_time_ms" -> metrics.executorRunTime,
        "executor_cpu_time_ns" -> metrics.executorCpuTime,
        "jvm_gc_time_ms" -> metrics.jvmGCTime,
        "peak_execution_memory" -> metrics.peakExecutionMemory,
        "memory_bytes_spilled" -> metrics.memoryBytesSpilled,
        "disk_bytes_spilled" -> metrics.diskBytesSpilled,
        "input_bytes" -> metrics.inputMetrics.bytesRead,
        "output_bytes" -> metrics.outputMetrics.bytesWritten,
        "shuffle_write_bytes" -> metrics.shuffleWriteMetrics.bytesWritten,
        "shuffle_local_bytes" -> metrics.shuffleReadMetrics.localBytesRead,
        "shuffle_remote_bytes" -> metrics.shuffleReadMetrics.remoteBytesRead))
    }
  }

  override def onStageCompleted(event: SparkListenerStageCompleted): Unit = synchronized {
    val info = event.stageInfo
    val key = (info.stageId, info.attemptNumber())
    val scopes = info.rddInfos.flatMap(_.scope.map(_.name)).distinct
    emit(Json.obj(
      "event" -> "stage",
      "stage_id" -> info.stageId,
      "attempt" -> info.attemptNumber(),
      "name" -> info.name,
      "num_tasks" -> info.numTasks,
      "parent_ids" -> info.parentIds,
      "rdd_scopes" -> scopes,
      "rdd_types" -> info.rddInfos.map(_.name).distinct,
      "call_site" -> info.rddInfos.lastOption.map(_.callSite).getOrElse(info.name),
      "reads_cache" -> info.rddInfos.exists(_.storageLevel.useMemory),
      "submission_time" -> info.submissionTime.getOrElse(0L),
      "completion_time" -> info.completionTime.getOrElse(0L),
      "failed" -> info.failureReason.isDefined,
      "storage_memory_max" -> maxExecutorCache,
      "executor_peak_memory" -> peakMemory(key)))
    peakMemory.remove(key)
  }
}

/** Minimal JSON writer; a listener must not bring dependencies onto the Spark classpath. */
private object Json {

  def obj(fields: (String, Any)*): String =
    fields.map { case (key, value) => s"${quote(key)}:${render(value)}" }.mkString("{", ",", "}")

  private def render(value: Any): String = value match {
    case null | None => "null"
    case Some(inner) => render(inner)
    case text: String => quote(text)
    case number: Long => number.toString
    case number: Int => number.toString
    case flag: Boolean => flag.toString
    case items: Iterable[_] => items.map(render).mkString("[", ",", "]")
    case other => quote(other.toString)
  }

  private def quote(text: String): String = {
    val out = new StringBuilder("\"")
    text.foreach {
      case '"' => out.append("\\\"")
      case '\\' => out.append("\\\\")
      case '\n' => out.append("\\n")
      case '\r' => out.append("\\r")
      case '\t' => out.append("\\t")
      case c if c < 0x20 => out.append(f"\\u${c.toInt}%04x")
      case c => out.append(c)
    }
    out.append('"').toString
  }
}
