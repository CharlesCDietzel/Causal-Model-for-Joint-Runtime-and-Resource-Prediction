package org.apache.spark.tcpp

import java.lang.management.{ManagementFactory, MemoryType, MemoryUsage}
import java.util.{Collections, Map => JMap}
import java.util.concurrent.{Executors, ScheduledExecutorService, ThreadFactory, TimeUnit}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger, AtomicLong}
import javax.management.{Notification, NotificationEmitter, NotificationListener}
import javax.management.openmbean.CompositeData

import scala.collection.JavaConverters._
import scala.util.control.NonFatal

import com.sun.management.GarbageCollectionNotificationInfo

import org.apache.spark.{SparkContext, SparkEnv, TaskFailedReason}
import org.apache.spark.api.plugin.{DriverPlugin, ExecutorPlugin, PluginContext, SparkPlugin}
import org.apache.spark.internal.Logging
import org.apache.spark.scheduler.SparkListenerEvent
import org.apache.spark.util.Utils

/**
 * One garbage collection on an executor. The executor side of `TcppPlugin` sends it to the
 * driver side, which posts it to the listener bus, where `TcppListener` writes it as a `gc`
 * line. Sizes are bytes; heap sizes sum the JVM's heap pools; execution and storage are
 * Spark's on-heap pools in use when the collection was reported, just after it ended.
 */
case class TcppCollection(
    executorId: String,
    host: String,
    time: Long,
    collector: String,
    action: String,
    cause: String,
    probe: Option[String],
    durationMs: Long,
    heapBefore: Long,
    heapAfter: Long,
    heapCommitted: Long,
    oldAfter: Option[Long],
    execution: Long,
    storage: Long,
    nonHeap: Long) extends SparkListenerEvent {
  // The listener records it; Spark's own event log need not.
  override protected[spark] def logEvent: Boolean = false
}

/**
 * Measures M_base, the executor memory outside Spark's pools: the heap still in use after a
 * full collection, less the execution and storage memory Spark holds at that moment.
 *
 * Heap metrics cannot give it at generous memory, where the JVM leaves garbage until the
 * heap fills, and neither can young collections, which leave the old generation's garbage.
 * So the plugin reports every collection, and the ingest uses full ones. With
 * spark.tcpp.gcProbe it also forces some (System.gc(), a full collection under G1):
 *
 *  - start (the default): once as each executor starts, before it is offered tasks. The
 *    heap is nearly empty, so the pause is short, and the result is the JVM's and Spark's
 *    own floor, with no user data.
 *  - idle: also whenever the executor has run no task for spark.tcpp.gcProbeIdle (1 s), at
 *    most once per idle spell. This measures what tasks leave behind (broadcasts, user
 *    objects) at generous memory, at the cost of a pause the next stage can run into.
 *  - off: collections the JVM makes on its own only.
 *
 * Enable with spark.plugins=org.apache.spark.tcpp.TcppPlugin, alongside the listener.
 */
class TcppPlugin extends SparkPlugin {
  override def driverPlugin(): DriverPlugin = new TcppDriverPlugin
  override def executorPlugin(): ExecutorPlugin = new TcppExecutorPlugin
}

private class TcppDriverPlugin extends DriverPlugin with Logging {

  @volatile private var context: SparkContext = _
  private val first = new AtomicBoolean(true)

  override def init(sc: SparkContext, ctx: PluginContext): JMap[String, String] = {
    context = sc
    Collections.emptyMap[String, String]()
  }

  override def receive(message: AnyRef): AnyRef = {
    message match {
      case collection: TcppCollection if context != null =>
        if (first.getAndSet(false)) logInfo(s"First collection report, from executor ${collection.executorId}")
        context.listenerBus.post(collection)
      case other => logWarning(s"Unexpected message ${other.getClass.getName}")
    }
    null
  }
}

private class TcppExecutorPlugin extends ExecutorPlugin with NotificationListener with Logging {

  private var ctx: PluginContext = _
  private var heapPools: Set[String] = Set.empty
  private var oldPool: Option[String] = None
  private var emitters: Seq[NotificationEmitter] = Nil
  private val jvmStart = ManagementFactory.getRuntimeMXBean.getStartTime
  // Not PluginContext.hostname: on an executor it throws, as the executor's RPC environment
  // has no address of its own.
  private lazy val host = Utils.localHostName()
  private val warned = new AtomicBoolean(false)

  // The probe a System.gc() was made for, read by the collection's notification.
  @volatile private var pendingProbe: Option[String] = None

  private val running = new AtomicInteger(0)
  private val idleSpell = new AtomicLong(0)
  private var idleMs = 1000L
  private var scheduler: Option[ScheduledExecutorService] = None

  override def init(context: PluginContext, extraConf: JMap[String, String]): Unit = {
    ctx = context
    heapPools = ManagementFactory.getMemoryPoolMXBeans.asScala
      .filter(_.getType == MemoryType.HEAP).map(_.getName).toSet
    // G1 Old Gen, PS Old Gen or Tenured Gen, by collector.
    oldPool = heapPools.find(name => name.contains("Old Gen") || name.contains("Tenured"))
    emitters = ManagementFactory.getGarbageCollectorMXBeans.asScala.toSeq.collect {
      case emitter: NotificationEmitter => emitter
    }
    emitters.foreach(_.addNotificationListener(this, null, null))

    val mode = ctx.conf.get("spark.tcpp.gcProbe", "start")
    require(Set("off", "start", "idle")(mode), s"spark.tcpp.gcProbe must be off, start or idle, got $mode")
    idleMs = ctx.conf.getTimeAsMs("spark.tcpp.gcProbeIdle", "1s")
    if (mode != "off") probe("start")
    if (mode == "idle") {
      scheduler = Some(Executors.newSingleThreadScheduledExecutor(new ThreadFactory {
        override def newThread(task: Runnable): Thread = {
          val thread = new Thread(task, "tcpp-gc-probe")
          thread.setDaemon(true)
          thread
        }
      }))
    }
  }

  override def shutdown(): Unit = {
    scheduler.foreach(_.shutdownNow())
    emitters.foreach { emitter =>
      try emitter.removeNotificationListener(this) catch { case NonFatal(_) => }
    }
  }

  private def probe(label: String): Unit = {
    pendingProbe = Some(label)
    System.gc()
  }

  override def onTaskStart(): Unit = running.incrementAndGet()

  override def onTaskSucceeded(): Unit = taskEnded()

  override def onTaskFailed(failureReason: TaskFailedReason): Unit = taskEnded()

  /** When the last running task ends, probe once if no task starts within idleMs. */
  private def taskEnded(): Unit = {
    if (running.decrementAndGet() == 0) {
      scheduler.foreach { s =>
        val spell = idleSpell.incrementAndGet()
        s.schedule(new Runnable {
          override def run(): Unit =
            if (running.get == 0 && idleSpell.get == spell) probe("idle")
        }, idleMs, TimeUnit.MILLISECONDS)
      }
    }
  }

  override def handleNotification(notification: Notification, handback: AnyRef): Unit = {
    if (notification.getType == GarbageCollectionNotificationInfo.GARBAGE_COLLECTION_NOTIFICATION) {
      try {
        report(GarbageCollectionNotificationInfo.from(
          notification.getUserData.asInstanceOf[CompositeData]))
      } catch {
        // A lost sample must never disturb the executor; say so once.
        case NonFatal(error) =>
          if (!warned.getAndSet(true)) logWarning("Could not report a garbage collection", error)
      }
    }
  }

  private def heap(usage: JMap[String, MemoryUsage], value: MemoryUsage => Long): Long =
    usage.asScala.collect { case (pool, used) if heapPools(pool) => value(used) }.sum

  private def report(info: GarbageCollectionNotificationInfo): Unit = {
    val gc = info.getGcInfo
    val after = gc.getMemoryUsageAfterGc
    val label = if (info.getGcCause == "System.gc()") {
      val requested = pendingProbe
      pendingProbe = None
      requested
    } else None
    val memory = Option(SparkEnv.get).map(_.memoryManager)
    ctx.send(TcppCollection(
      executorId = ctx.executorID,
      host = host,
      time = jvmStart + gc.getEndTime,
      collector = info.getGcName,
      action = info.getGcAction,
      cause = info.getGcCause,
      probe = label,
      durationMs = gc.getDuration,
      heapBefore = heap(gc.getMemoryUsageBeforeGc, _.getUsed),
      heapAfter = heap(after, _.getUsed),
      heapCommitted = heap(after, _.getCommitted),
      oldAfter = oldPool.flatMap(pool => Option(after.get(pool))).map(_.getUsed),
      execution = memory.map(_.onHeapExecutionMemoryUsed).getOrElse(0L),
      storage = memory.map(_.onHeapStorageMemoryUsed).getOrElse(0L),
      nonHeap = ManagementFactory.getMemoryMXBean.getNonHeapMemoryUsage.getUsed))
  }
}
