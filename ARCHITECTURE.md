# Tiered Causal Performance Prediction (TCPP) — Architecture Draft

Oct 31, 2026 · Charles Dietzel

## Overview

TCPP is a tiered structural causal model that predicts a job's runtime and resource use, per stage, for any input size, machine count, machine type and memory allocation. It is fitted from about 20 cheap profiling runs, most of them under a minute on one machine, or from historical runs when they exist.

Four design choices address the weaknesses of a plain causal-discovery approach:

- **Most of the graph is fixed by domain knowledge.** Configuration variables are root nodes; data-volume mediators, resource-state mediators and outcomes sit in fixed tiers. Discovery runs only among resource-state mediators, which keeps it feasible with few runs.
- **Structural functions are selected from mechanisms, not written by hand.** Each node's form is chosen from a library of candidate terms, and every term has a published or derivable mechanism (Ernest's terms, ring all-reduce, ZeRO memory accounting). Selection follows Extra-P's Performance Model Normal Form. Only the memory-regime functions, for which no published form exists, are found by dimension-constrained symbolic regression. When the data cannot choose between forms, several are kept and their predictions are averaged. A residual learner is allowed only inside the observed support.
- **Memory regimes are modeled explicitly.** A memory-pressure ratio drives spill, GC and runtime through threshold functions, so the model can predict behavior in regimes that small-input runs would never reach.
- **Stages, not whole jobs, are the unit.** Spark's stage DAG gives the structural skeleton; job runtime is the critical-path sum of stage runtimes.

**Outputs:** per-stage and job runtime; peak executor memory; minimum memory requirement (a counterfactual query); CPU utilization; shuffle, spill and I/O bytes; GC fraction; prediction intervals for each. For GPU jobs, outputs also include peak and required GPU memory, GPU utilization and out-of-memory risk.

**Scope of v1:** batch Spark jobs on CPU and distributed GPU training jobs (PyTorch DDP or FSDP) on homogeneous clusters, one job at a time. Spark with the RAPIDS plugin follows as an extension after v1. Heterogeneous clusters and streaming are out of scope. Profiling and evaluation runs may share a cluster to save budget; the shared-cluster section below models the resulting interference.

## Problem formulation and notation

A job j runs as a DAG of stages k = 1…K_j under a configuration x. The goal is to learn P(Y | do(x)) for every outcome Y, per stage and for the whole job.

**Configuration (Tier 0, set by us or recorded):**

| Symbol | Meaning | Unit |
| --- | --- | --- |
| s | Input size on disk | bytes |
| s_file | Size of each input file on disk (default 128 MiB) | bytes |
| m | Number of worker machines | count |
| h | Machine type, expanded to cores c_h, memory R_h, disk and network bandwidth B_disk, B_net | categorical + numeric |
| e, c_e, M_e | Executors per machine, cores per executor, memory per executor | count, count, bytes |
| p | Job parameters (iterations, k, convergence threshold, partitions) | mixed |
| d | Data characteristics from a sample: record count, mean record size, distinct-key estimate, key skew (top-1% key share), sparsity | mixed |

Derived quantities used throughout: total task slots N = m · e · c_e, and usable execution memory per executor U_e = f_spark · (M_e − 300 MB), where f_spark is spark.memory.fraction (default 0.6).

**Mediators and outcomes (per stage k):**

| Symbol | Meaning | Unit |
| --- | --- | --- |
| V_k^in, V_k^sh, V_k^out | Stage input, shuffle-write and output volume | bytes |
| n_k | Number of tasks | count |
| W_k | Working set per task | bytes |
| ρ_k | Memory pressure ratio | unitless |
| S_k | Bytes spilled to disk | bytes |
| g_k | Fraction of task time in garbage collection | 0–1 |
| u_k | Mean CPU utilization of allocated cores | 0–1 |
| T_k | Stage wall-clock runtime | seconds |

**Job-level outcomes:** runtime T (critical path over T_k), peak executor memory M_peak, memory requirement M_req, total spill, mean CPU utilization, and, for GPU jobs, peak GPU memory G_peak, GPU memory requirement G_req and GPU utilization u_gpu.

**Additional variables for GPU jobs:**

| Symbol | Meaning | Tier |
| --- | --- | --- |
| n_g | GPUs per machine (N = m · n_g in total) | 0 |
| R_gpu, F_gpu | GPU memory, peak throughput | 0 |
| B_ic(n_g, m) | All-reduce bus bandwidth for n_g GPUs per machine on m machines, measured per node type (see Tier 3) | 0 |
| b, P, precision | Per-GPU batch size, model parameter count, numeric precision | 0 |
| shard, ckpt | Sharding mode (DDP, FSDP or ZeRO stage) and activation-checkpointing flag | 0 |
| G_k | GPU working set per GPU in phase k | 2 |
| ρ_gpu | GPU memory pressure G_k / R_gpu | 2 |
| T_step | Time per training step | 3 |

For training jobs, a "stage" is a phase of the training step (data loading, forward and backward, gradient communication); job runtime is steps × step time plus setup. Input size for training splits in two: dataset size sets steps per epoch and total runtime, while per-step inputs (batch size, sequence length or image size) set step time and memory.

All volumes and times are modeled in log space unless stated otherwise, so errors are relative.

## Causal skeleton

The graph has four tiers, and edges only point from lower to higher tiers. Configuration is set by us (or recorded), so it has no parents; discovery is confined to resource-state mediators.

*Diagram (see the online doc for the rendered version):*

```
Tier 0 · Config        Tier 1 · Volumes     Tier 2 · State (learned)   Tier 3 · Outcomes
- Input size s         - Stage volumes V    - Working set W            - Stage runtime
- Machines m           - Task count n         -> Memory pressure ρ     - Job runtime T
- Machine type h       - Cached data C           -> Spill S           - CPU utilization
- Executor memory                                -> GC fraction g     - Peak memory
- Job params p                              - GPU working set          - Min. memory
- Data traits d                               -> GPU pressure          - GPU step time
- GPUs and batch                                                       - OOM risk
- Co-location L                                                        - Peak GPU memory

Edges run left to right only. Configuration also enters Tiers 2 and 3 directly.
No edge points back into Tier 0, so a query do(x) is a plain forward pass.
```

Arrows between tiers stand for the fixed edges listed below; arrows inside a tier are within-tier edges.

**Required edges (fixed, from domain knowledge):**

- s, d, p → V_k (data volumes depend on input and parameters, not on machines)
- V_k, partition settings → n_k
- V_k, n_k, skew → W_k; W_k, C, c_e, M_e → ρ_k
- ρ_k → S_k, g_k; V_k^sh → S_k
- V_k, S_k, g_k, n_k, m, c_e, h → T_k; T_k → T along the stage DAG
- T_k components → u_k; W_k, C, M_e → M_peak and M_req

**Forbidden edges:**

- Anything into Tier 0 (outcomes never change the configuration).
- Any edge from a higher tier to a lower tier.
- m, M_e, h → V_k (machines and memory do not change data volumes; this is the test that catches plan changes such as adaptive query execution).

**Open for discovery:** edges among Tier 2 nodes beyond those above (e.g., GC → CPU contention, spill → GC), and Tier 2 → Tier 3 edges not in the required list.

**GPU jobs use the same tiers.** GPU count and type, batch size, model size and sharding mode join Tier 0; GPU working set and GPU memory pressure join Tier 2; step time, peak GPU memory, out-of-memory risk and GPU utilization join Tier 3 (equations under GPU jobs in Structural functions).

## Graph learning

Discovery is restricted to edges among Tier 2 mediators and from Tier 2 into Tier 3; everything else is fixed by the skeleton. It runs on data pooled across many jobs, not per job, because a single job's profiling runs cannot support it.

**Procedure:**

1. **Remove deterministic nodes before testing.** For each candidate node, regress it on its fixed parents. If R² > 0.99 (in log space), mark it deterministic, keep it as a function node and exclude it from conditional-independence tests. This avoids faithfulness violations from near-exact relationships such as V^sh = f(s).
2. **Residualize.** Replace each remaining Tier 2 and Tier 3 variable by its residual after regressing on Tier 0 and Tier 1 parents. Discovery then looks only for structure the skeleton does not already explain.
3. **Run constrained discovery** on the residuals with the tier constraints as background knowledge. Default: PC with a kernel CI test (KCI) or Fisher-z on log residuals; alternative: score-based GES or NOTEARS with an edge mask. causal-learn's PC accepts tiered background knowledge.
4. **Stability selection.** Repeat on 200 bootstrap resamples (resampling whole jobs, not runs). Keep an edge if it appears in at least 70% of resamples; orient it by the majority direction.
5. **Domain check.** Show edges that contradict the default skeleton (e.g., CPU → memory pressure) to a human before accepting them. Log the decision.

**Granularity.** One global graph is shared by all jobs in a workload family (e.g., iterative ML, SQL, graph). Per-job graphs are not learned; per-job differences live in the structural-function parameters.

**When data is too small** (fewer than about 30 distinct jobs), skip steps 3–5 and use the default skeleton as is. This is the expected v1 setting.

Graph learning decides which edges exist. Which function sits on each node is a separate question, answered by Functional-form discovery below. Form discovery runs in v1 because it pools stage instances across jobs and needs fewer jobs than edge discovery.

## Structural functions

Every node has a parametric form with non-negative, interpretable parameters, so the model extrapolates along scaling laws with a stated mechanism rather than along whatever a flexible regressor learned. Parameters are per job and per stage unless noted; the Cross-job transfer section shares them across jobs through priors.

The equations in this section are the **reference forms**. Each is one candidate in its node's library (see Functional-form discovery). It is used directly when too little data exists to select among candidates, and it serves as the baseline the selected forms must beat. The reference forms have three kinds of provenance:

| Provenance | Terms | Source |
| --- | --- | --- |
| Definition or accounting identity (never replaced) | U_e; n_k; ρ_k as demand over capacity; waves max(n_k/N, 1); stage makespan (critical path with shared slots); u_k as compute share; GPU state bytes P(β_w+β_g+β_o)/z | Spark's unified memory manager; BSP task scheduling; ZeRO (Rajbhandari et al., SC 2020) |
| Published scaling law | θ_0 + θ_1·s/m + θ_2·log m + θ_3·m; 2(N−1)/N · bytes / B_ic; b·Φ/F_gpu; (m−1)/m remote shuffle share; (1 − 1/ρ) share of demand above capacity | Ernest (Venkataraman et al., NSDI 2016); ring all-reduce (Patarasuk & Yuan, 2009) and NCCL's bus bandwidth; roofline; combinatorics under uniform partitioning |
| Heuristic (a candidate only, replaced if discovery finds better) | Logistic smoothing in h(ρ); GC equation; skew multiplier in W_k; max(compute, load) in T_step; interference slowdown 1 + βL; volume power law | Chosen for shape (monotone, bounded, threshold at ρ = 1) |

### Tier 1: data volumes and task counts

Volumes depend on input size, data characteristics and job parameters, but not on machines or memory:

```latex
\log V_k = a_k + b_k \log s + \boldsymbol{\phi}_k^{\top} \mathbf{z}(d, p), \qquad b_k \ge 0
```

Here z(d, p) holds log-transformed data characteristics and parameters (e.g., log distinct keys, log k). Most stages have b_k ≈ 1; joins and aggregations often do not. For iterative jobs, a stage repeated per iteration shares one set of parameters.

Task counts are deterministic. Shuffle stages run the configured shuffle partitions. Stages reading the job's input files follow Spark 3.5's file-source split rule (FilePartition.getFilePartitions), which depends on bytes on disk, not on the bytes a stage reads. With F = ⌈s / s_file⌉ files of equal size, splits are

```latex
b_{\text{split}} = \min\!\left(B_{\text{part}},\ \max\!\left(o,\ \frac{s + F o}{N}\right)\right)
```

where B_part is spark.sql.files.maxPartitionBytes (128 MiB) and o the open cost per file (4 MiB). Each file is cut into whole splits plus a remainder r. Remainders are packed together, each counted with o, while a partition stays under one split. So n_k = F ⌊s_file / b_split⌋ + ⌈F / q⌉ with q = 1 + ⌊(b_split − r)/(r + o)⌋ (the second term only when r > 0). Small inputs therefore get about one task per core. The first design used n_k = ⌈V_k^in / partition size⌉, which Chameleon refuted: Spark ran 32 scan tasks at 2% of s_target on 32 cores, where that rule gave 5, and only 1 or 2 for an aggregation reading 2 of 34 columns. The split rule reproduces every scan task count measured there (32 tasks up to 8 files of 332 MiB, then 3 per file).

Spark applies the rule to each scan separately, over that scan's files. A job reading several tables (TPC-DS) therefore records each table's bytes on disk and file count in its configuration, and each input stage is matched to the table it scans: the directory of the files in its scan's Location, found through the codegen region the scan feeds. A stage that scans no table, or several, and every scan of a job that records no tables, splits the whole input (s in files of s_file). With one s for all of query 25's tables, the scans of its dimension tables looked like fixed task counts, and 5 of 66 stage executions at SF 1–4 were mispredicted; per table, all 88 at SF 1–5 match, including store_sales and store_returns in 20 pieces at SF 5.

### Tier 2: memory and resource state

Working set per task grows with partition size, inflated by deserialization and skew:

```latex
W_k = \omega_{0,k} + \omega_{1,k} \, \frac{V_k}{n_k} \left(1 + \omega_{2,k} \, \mathrm{skew}\right), \qquad \omega \ge 0
```

ω_1 is the in-memory expansion factor; it can be measured directly in single-machine profiling. Cached data per executor is C = (sum of cached dataset sizes in memory) / (m · e).

Memory pressure is the ratio of demand to usable execution memory:

```latex
\rho_k = \frac{a_k \, W_k + C}{U_e}, \qquad a_k = \min\!\left(c_e, \left\lceil \frac{n_k}{m \, e} \right\rceil\right)
```

a_k is the number of stage k's tasks running at once on one executor: c_e, unless the stage has fewer tasks than slots. Spark's execution pool gives each active task up to 1/N of the pool, N the tasks active. Until December 2026 the model used c_e. Sort's 64 reduce tasks on 8 machines of 4 executors ran 2 per executor, not 8, so its ρ was overstated fourfold and its peak memory at 100% by 84%.

Spill and recomputation switch on smoothly once pressure exceeds 1. With σ the logistic function and τ a learned smoothness:

```latex
h(\rho) = \left(1 - \frac{1}{\rho}\right) \sigma\!\left(\frac{\rho - 1}{\tau}\right), \qquad S_k = \lambda_k \, V_k^{sh} \, h(\rho_k)
```

The same h, applied to cache pressure C / U_storage, gives the fraction of cached partitions recomputed per iteration.

Because S_k = 0 whenever a stage fits in memory, spill is modeled as zero-inflated: P(S_k > 0) = σ((ρ_k − 1) / τ) and, when positive, log S_k follows the equation above with log-normal noise.

GC time is bounded and increases with pressure:

```latex
g_k = g_{\max} \, \sigma\!\left(\gamma_{0,k} + \gamma_{1} \log \rho_k + \gamma_{2} \log M_e\right), \qquad \gamma_1 \ge 0
```

If discovery (see Graph learning) finds extra Tier 2 edges, each gets an additive term in log space on the child, with a sign constraint set by the domain check.

The spill function h and the GC equation above are heuristic reference forms, and symbolic regression searches for replacements (see Functional-form discovery). The recompute fraction is heuristic too, but no metric observes it, so it keeps its reference form.

The first measurements show where the reference forms miss (Chameleon, `compute_cascadelake_r`, December 2026):

- **Spill is close to a step at ρ = 1.** Spark spills whole sort buffers, so once a stage spills at all, most of its data goes to disk. At ρ = 1.25, Sort spilled 69–82% of its input and a sort-merge join about 49%, where h(ρ) = 1 − 1/ρ predicts 20%. At ρ = 5 both spilled about 91%. No run at ρ = 0.8 spilled.
- **Spill follows each stage's own pressure.** A hash aggregation spilled 16% of its input while only its partial-aggregation stage was above 1, and 33% once its final stage was too. A single job-level ρ would hide that step.
- **Spill cost little time.** Sort and join ran at most 5% slower when spilling, because spill files landed in the page cache on 378 MB/s disks. θ_4 is small on this hardware; cached-data recompute (K-Means: 1.5–2.0× slower) is the costly regime.
- **GC barely rose with ρ** when step 2 shrank f_spark, because most of the heap stayed empty: GC share stayed at 2–5% of task time from ρ = 0.8 to 5. It rose with a smaller heap (K-Means: 8–10% at M_e = 2 GiB against 4% at 32 GiB). So the heap term of the GC equation is identifiable from step 2's two executor memories, while its ρ term γ_1 is weakly identified. Form discovery on these runs selected GC forms in the heap ratio alone (see Chameleon environment).

### Tier 3: stage runtime

Stage runtime extends Ernest from "input size over machines" to the stage's own volumes, waves and memory regime. With waves w_k = max(n_k / N, 1) and r_k the recomputed share of cached partitions (Tier 2):

```latex
T_k = \theta_{0,k} + \theta_{w,k} + w_k \left[ \theta_{t,k} + (\theta_{1,k} + \theta_{r,k} r_k) \frac{V_k^{in}}{n_k (1 - g_k)} + \theta_{4,k} \frac{S_k}{n_k B_{disk}} + \theta_{5,k} \frac{V_k^{sh}}{n_k B_{net}} \cdot \frac{m-1}{m} \right] + \theta_{r,k} \, q(r_k) \frac{V_k^{in}}{n_k (1 - g_k)} + \theta_{2} \log m + \theta_{3} \, m
```

- θ_1: compute cost per byte, inflated by GC. θ_r: the same for a recomputed cached partition.
- θ_t: fixed cost per task (launch, deserialization, opening the split), paid every wave.
- θ_w: first-wave warm-up (JIT compilation of the stage's generated code, class loading, first reads), paid once per slot and so once per stage.
- θ_4: spill cost; zero in the in-memory regime because S_k = 0.
- θ_5: shuffle cost; (m − 1)/m is the share of shuffle data read remotely.
- q(r) = (1 − r)(1 − (1 − r)^min(n,N)): the recompute tail. With a share r of the cache evicted, the mean task recomputes r of a partition, but the stage ends with its last task, which is a miss with probability 1 − (1 − r)^min(n,N) and then runs (1 − r) of a recompute longer. It fades as waves multiply.
- θ_2, θ_3: Ernest's aggregation and per-machine coordination terms, shared by the job's stages.

Given observed V, S, g and n, T_k is linear in θ, so it is fitted with non-negative least squares exactly as Ernest is.

Each of these corrects a miss on Chameleon (see Chameleon environment, first fit). Waves are fluid because Spark hands a freed slot the next task at once: 48 unequal tasks (32 full splits and 16 remainders) on 32 slots took 1.5 task times, not 2. Task durations have an intercept: 2.3 s in Sort's sampling stage, against 0.048 s/MiB. Without θ_t that cost folds into θ_0 and θ_1 at one wave and goes missing at many. The first wave of tasks is slower than later ones, and a join's scan that ran first had tasks 2–4 s slower than its twin that ran second. One-wave stages reading a partly evicted cache end with their slowest task: K-Means at 80% of its cache resident had a median task of 0.48 s, a slowest of 1.49 s and a stage of 1.53 s.

Job runtime is the makespan of the stage DAG plus driver overhead, T = θ_drv + makespan. A stage starts when its predecessors finish: its Spark parents, and the stages the driver ran before submitting it. Spark records parents only within one Spark job, but drivers run jobs one after another (a listing job, a sort's sampling job, each K-Means iteration), so the stage DAG also gets an edge from A to B when B was submitted after A completed in most runs. Stages with the same predecessors (a join's scans) are submitted together and share the N slots: under FIFO the later one waits out the earlier one's busy slot-time b_k = (n_k / (w_k N)) × (the per-task terms of T_k). So stage k finishes at its start plus the busy time of its earlier siblings plus T_k. Without siblings this is the longest path, and for iterative jobs, iterations × per-iteration path.

### Tier 3: resource outcomes

- **CPU utilization** follows from the runtime decomposition: u_k = compute time / T_k, using the compute term above. It is derived, not separately fitted.
- **Peak executor memory:** M_peak = min(M_e + M_cap_offset, M_base + garbage + min(M_e, max over k of a_k · W_k + C)), with garbage = M_garbage · (s_exec / 1 GiB)^β_garbage · (1 + γ_garbage · evicted) · L(m·e). Here s_exec = s / (m · e) is the input per executor, evicted = max(0, 1 − 1/ρ_c) is the share of the cache that does not fit (zero for a job that caches nothing), and L(n) = exp(0.15 · z(n)) is the expected largest of n executors' peaks over their median, z(n) being the expected largest of n standard normals (Blom's approximation).
  - **M_base** is the live memory outside Spark's pools (JVM and user memory), measured per run by the listener's plugin (see Instrumentation). It cannot be read from peak heap metrics at generous memory, because the JVM leaves garbage uncollected until the heap fills: at 32 GiB executors, even the heap in use after G1's young collections ranged from 3.6 to 26 GiB for one K-Means job.
  - **The garbage** is what the JVM has not yet collected at the peak, which the observed M_peak (heap and RSS metrics) counts too. It grows as a power of the input per executor (exponents 0.28–0.56 across jobs). A job that recomputes evicted cache partitions every iteration allocates far more, and G1 grows its committed heap toward M_e: K-Means at ρ = 2–5 peaked at 18.5–19.7 GiB against 13.9 for the same input at generous memory. K-Means on disk, which rereads evicted blocks, fits γ_garbage = 0.
  - **The live term is bounded by the heap, not by Spark's pool U_e.** Shrinking f_spark shrinks the pool, so tasks spill sooner, but the freed heap fills with garbage: training runs under pressure at 2% peaked level with generous ones (aggregation 1.0–1.4 GB against 1.05–1.12). Bounded by U_e, the model predicted their peaks falling with f_spark.
  - **The largest executor sets the peak.** A run's M_peak is its largest executor's. Within a run, executors' peaks have a log standard deviation of 0.15 (the 16 smoke-lease runs with memory samples; the GC logs of leases de0a4ca6 and fa881f35 gave 0.146). The largest over the median was 1.21 at 4 executors and 1.34 at 32; L gives 1.17 and 1.36.
  - **The cap** is the heap, shifted by M_cap_offset. RSS counts the process's memory outside the heap, so K-Means at 2 GiB executors peaked at M_e + 0.7 GiB. A small heap's collections can also hold the peak below the heap: the fitted caps of the join and Sort sit 0.25 and 0.17 GiB under it.
  - **Fit.** The parameters are per job. The modular fit takes M_base as the median of the job's measurements, or 48.9 MiB without any (the median of the 16 stored smoke-lease runs, 43–63 MiB over five jobs; leases 1–3 had no plugin), and pins it. It fits M_garbage, β_garbage, γ_garbage and M_cap_offset by least squares on the log peaks, with weak priors: β_garbage ~ 0.5 ± 0.25, γ_garbage ~ 0 ± 1 and M_cap_offset ~ 0 ± 2 GiB. So the cap stays at the heap until some run is held below the garbage's growth, and γ_garbage stays at zero without evicting runs.
  - **Interval.** σ_M, the log spread, gives the predicted peak its interval. It is the largest of the in-sample spread, the spread leaving each configuration out (replicates left out together), and a floor of 0.15: the leave-one-configuration-out spread pooled over the 136 training runs of 8 jobs, which jobs with 2–4 configurations cannot estimate for themselves.
  - **History.** Until December 2026 the garbage was a constant per job and an unmeasured M_base absorbed it: peak-memory MAPE was 21–137% on training runs and 46–56% on development held-out runs. With a power law in input alone, 8–16% and 15–22%, with 90% intervals covering 44–70%. With the concurrency a_k, the heap bound, eviction, the largest executor and the interval floor: 9% on training runs and 14.1% on the 37 development held-out runs (aggregation 18.5%, join 14.2%, K-Means 5.4%, Sort 17.7%), with 84% of them inside their 90% intervals at a median width of 50% of the prediction. Each change was justified on training runs; the held-out runs only scored them.
- **Memory requirement** is a counterfactual query on the fitted model: the smallest M_e whose predicted runtime is within a tolerance ε (default 5%) of the runtime with unlimited memory. This tolerance version is the primary answer once Phase A step 2 has fitted the spill and GC terms. The zero-spill version (the closed form below) needs only Tiers 1–2 and is reported alongside it, as an early estimate available after Phase A step 1. Zero spill can err both ways: too high when cheap spills are avoided at a large memory cost, too low when GC overhead rises with ρ just under 1.

```latex
M_{req} = 300\,\mathrm{MB} + \frac{\max_k (a_k W_k) + C}{f_{spark}}
```

### GPU jobs

GPU jobs reuse the four tiers, with GPU memory as the scarce resource. The key difference is that exceeding GPU memory usually fails a training job rather than spilling, so the model predicts out-of-memory risk instead of spill.

**Tier 2: GPU working set.** Per GPU, in phase k:

```latex
G_k = \frac{P \, (\beta_w + \beta_g + \beta_o)}{z} + b \, A_k + G_0
```

- β_w, β_g, β_o: bytes per parameter for weights, gradients and optimizer state (2, 2 and 12 for mixed-precision Adam), fixed from the configuration rather than fitted.
- z: 1 for DDP; the number of GPUs when that state is fully sharded (FSDP or ZeRO stage 3); intermediate for ZeRO stages 1–2.
- A_k: activation bytes per sample, fitted from 2–3 batch sizes; smaller when activation checkpointing is on.
- G_0: CUDA context, allocator fragmentation and workspace, fitted per job and GPU type.

GPU memory pressure is ρ_gpu = G_k / R_gpu. For training, the out-of-memory probability is P(OOM) = σ((ρ_gpu − 1) / τ_g). Where exceeding memory spills instead (CPU offload, Spark RAPIDS), the spill function h(ρ) above is reused with host-transfer bandwidth.

**Tier 3: step time** for data-parallel training on N GPUs, with Φ the FLOPs per sample:

```latex
T_{step} = \theta_0 + \max\!\left(\theta_c \frac{b \, \Phi}{F_{gpu}} (1 + \kappa \, \mathrm{ckpt}),\; \theta_d \frac{b}{N_{load}}\right) + (1 - \omega) \left[ \theta_a \frac{2(N-1)}{N} \frac{P \beta_g}{B_{ic}(n_g, m)} + \theta_l \log N \right]
```

- The max term: GPU compute versus input loading (N_load loader workers); checkpointing adds recomputation κ (about 0.33 for full checkpointing).
- The bracket: all-reduce of gradients plus a latency term that mirrors Ernest's log m; ω is the fitted share of communication overlapped with compute.
- B_ic is a bus bandwidth in NCCL's sense: bus bandwidth = 2(N−1)/N × gradient bytes / all-reduce time, so the bracket's 2(N−1)/N factor cancels it exactly. It is measured per node type at each GPU count, not derived from one link's bandwidth. NCCL runs several rings or trees at once over every link it can use, so the bandwidth grows with the number of links the GPUs share. One pairwise number gets the scaling wrong: on 4× V100 with NVLink, it predicts 4 GPUs reduce 2.5× slower than they do (see Chameleon environment).
- Within a machine, B_ic(n_g, 1) depends on the node type's topology: NVLink, PCIe, or a mix. Across machines, B_ic(n_g, m > 1) is limited by the network, which creates the scaling break seen when training leaves a single node. Calibration measures both (see Chameleon environment); between measured GPU counts, interpolate in log n_g.
- Job runtime = setup θ_s + steps × T_step, with steps = epochs × dataset size / (b × N).

**Spark with RAPIDS (extension after v1).** The Spark stage equations apply unchanged, with three edits: θ_1 is fitted separately for operators that run on the GPU; the GPU memory pool replaces U_e in ρ_k; and a host-to-device transfer term θ_6 · V_k / (n_k · B_pcie) is added inside the waves bracket.

**GPU outcomes.**

- G_peak = max over phases of G_k.
- G_req: the smallest GPU memory with ρ_gpu ≤ 1 at a 10% margin. For a fixed GPU type, the more useful form of this query is the largest batch size that fits.
- u_gpu = compute time / T_step, derived from the step-time decomposition.

### Residual learner

For each Tier 3 node, fit a monotone gradient-boosted model (e.g., LightGBM with monotone constraints) to the log residual of the parametric form, using Tier 0 features. It is applied only when the query lies inside the training range on every feature; outside that range the residual is set to zero, so extrapolation uses the parametric form alone.

## Functional-form discovery

The skeleton fixes which variables enter each node; this step chooses the function that combines them. The goal is that no form in the model rests on a guess. Each form is either an identity, a combination of terms with stated mechanisms chosen by the data, or an equation found by a constrained search. Nodes fall into three classes:

| Class | Nodes | How the form is set |
| --- | --- | --- |
| Fixed | The identities in the provenance table above | Never searched |
| Library-selected | V_k, W_k, T_k, T_step, A_k, interference slowdown | Sparse selection over a library of mechanism terms |
| Symbolic regression | Spill amount h, GC fraction g | Dimension-constrained parametric symbolic regression |

Hardware never enters a search as a free variable. With only a few machine types available, no method can identify a functional form in B_net or c_h. Hardware enters only through the physical normalizations already in the terms, such as V/B_net, which has units of time, and through κ_h (see Cross-job transfer).

### Unit of discovery: operator types

A form is shared by every stage of one operator type, across all jobs and families. Constants stay per job and stage, under the hierarchical priors of the Cross-job transfer section.

- **Spark stage types** are assigned by rule from the stage signature, taking the first match in this order: join, aggregation, sort, iteration body (a signature repeated in every run), shuffle-map, input scan, output write. The rule reads the operators a stage ran. For RDD stages these are the RDD scopes. A SQL stage's scopes name whole-stage-codegen regions (`WholeStageCodegen (5)`), exchanges and scans, so each region is replaced by the operators the formatted plan places in it (`(11) SortMergeJoin [codegen id : 5]`). Region ids restart in every cached relation's plan, so one id can name several regions. A candidate region counts only if the stage also read its inputs: the scans, cache reads and exchanges among its scopes, or the regions they name. Until December 2026 the rule read the scopes alone and typed every SQL stage a shuffle-map stage. Form discovery pooled Sort's, the aggregations' and the join's stages into one unit, and the join, aggregation and sort units were empty.
- **GPU phase types:** data loading, forward and backward, gradient communication, optimizer step.
- **Job-level terms** (driver overhead θ_drv and the coordination terms in m) describe the cluster manager, not an operator. They are selected once, across all jobs.

Operator types are used instead of workload types for three reasons. They recur across jobs (each TPC-DS query contributes several stages), so each type has many instances. A new job is a new composition of known operator types, so forms transfer to it without anyone labeling the job. And no hand-made taxonomy has to be defended. Workload families still group the priors on constants.

### Term libraries

A library lists candidate terms, each with a mechanism. A candidate model is a non-negative combination of a subset that contains the anchor terms, and the reference form is one such subset. Terms enter linearly, so the NNLS initialization and the NumPyro fit work unchanged for every candidate. This is the Performance Model Normal Form of Extra-P (Calotoiu et al., SC 2013; multi-parameter version, CLUSTER 2016), restricted to terms with a mechanism.

**Spark stage runtime T_k.** Per-task terms are multiplied by the waves w_k, as in the reference form. Terms marked "in m" are judged only once at least 3 jobs have runs on at least 3 machine counts. Until then every candidate keeps the reference form's choice of them, rather than dropping a cost the data cannot show. Selection holds out the largest machine count, and fitting a term in m needs two counts left. With m ∈ {1, 2}, the training fold has one-machine runs only, where remote shuffle is zero and coordination is constant, so forward chaining always prefers dropping the terms. A discovery run on the two-machine lease's data, under a two-count rule, did exactly that, and its forms underpredicted Sort's held-out two-machine runs by 19–22% against 11–15% for the reference. The warm-up term always keeps its reference status in selection: its stage-level column, w · (1/w), equals θ_0's, so only the first-wave flag on task durations separates them, and the stage-time scorer would drop it as redundant. The first discovery run did drop it from shuffle-map stages, and those forms then overpredicted every multi-wave held-out run by 10–15%.

| Term | Mechanism | Anchor | Reference |
| --- | --- | --- | --- |
| θ_0 | Stage scheduling overhead | Yes | Yes |
| V^in / (n(1 − g)) | Per-byte compute, inflated by GC | Yes | Yes |
| r V^in / (n(1 − g)), plus the recompute tail outside the waves | Recomputing evicted cached partitions | Yes (zero without cache) | Yes |
| S / (n B_disk) | Spill write and reread | Yes (zero without spill) | Yes |
| 1 | Per-task overhead | | Yes |
| 1 / w, so once per stage | First-wave warm-up | | Yes |
| V^sh / (n B_net) · (m − 1)/m | Remote shuffle read (in m) | | Yes |
| (V^in/n) · log(V^in/n) / (1 − g) | In-task sort or tree aggregation | | |
| V^sh / (n B_disk) | Local shuffle write | | |
| skew · V^in / n, outside the waves | Straggler: the last task holds the hot key | | |

**Job-level coordination terms in m:** log m (tree aggregation and broadcast), m (serial per-machine driver work), m log m (driver-side merge of per-machine results) and m² (all-to-all shuffle connection setup). A subset holds at most two of them, because Phase B has only three values of m. All are in m, so until 3 jobs have runs on at least 3 machine counts the unit falls back to its reference form, log m and m.

**Tier 1 volumes V_k:** the reference power law with the entries of z(d, p) chosen by sparse selection, plus a saturating candidate log V = log min(a·s^b, c·D·r) for aggregation outputs. The saturating candidate reflects that an aggregation emits at most one record per distinct key (D distinct keys, r bytes per record).

**Working set W_k:** ω_0, ω_1·V/n and ω_2·(V/n)·skew from the reference form, plus ω_3·D_k·r_k/n_k (a hash table holding each task's distinct keys).

**GPU step time T_step:**

- Terms:
  - compute b·Φ/F_gpu (the anchor)
  - input loading b/N_load
  - gradient all-reduce 2(N−1)/N · Pβ_g / B_ic
  - all-reduce latency log N (tree) and N (ring, 2(N − 1) steps)
  - optimizer step (P/z)·β_o / B_mem, a memory-bound update with B_mem the GPU memory bandwidth
- Combinators: max(compute, load) against compute + load (no prefetch overlap).
- Overlap: one ω per job against ω varying with N. This choice settles the open question about ω (see Deferred to implementation).

**GPU activations A_k:** b·A_k from the reference form, plus b·L·a_1 + b·L²·a_2 for sequence models with sequence length L, since attention scores grow with L² unless attention is fused.

**Interference slowdown:** 1 + βL from the reference form, against 1/(1 − βL), the M/M/1 queueing delay on a shared link. L is normalized by the bandwidth it shares, so it acts as a utilization.

### Selection procedure

For each library-selected node and operator type:

1. **Data.** Use stage- and task-level records from profiling runs only (Phases A–C), never runs from any test split. For the cold-start and machine-type transfer splits, rerun discovery with the test job left out.
2. **Enumerate.** List every subset that contains the anchors. No library has more than about 8 optional terms, so enumerating them all is cheap. Fit each subset per job and stage by NNLS.
3. **Score by forward-chaining validation.** For each job, fit on all runs except those at the largest profiled input fraction and machine count, then predict those runs. This rewards forms that extrapolate, which leave-one-out does not. When scores are within one standard error, prefer fewer terms; BIC breaks any remaining tie.
4. **Stability.** Repeat steps 2–3 on 200 bootstrap resamples of whole jobs. Retain every subset that wins in at least 10% of resamples, up to K = 5.
5. **Fallback.** An operator type with fewer than 3 distinct jobs or fewer than 20 stage instances keeps its reference form. Some types will fall back in v1, which has 5 Spark jobs; milestone 6's 25 TPC-DS queries are what fill them.
6. **Review.** Record each retained form with its score and selection frequency. Show a human any retained form that drops a term of the reference form, as with discovered edges, and log the decision.

### Symbolic regression for the regime functions

The spill amount and GC fraction have no published functional form, so they are searched rather than selected. The cache recompute fraction has none either, but no metric observes it: it shows only inside task durations, multiplied by θ_r. It keeps its reference form until instrumentation can report recomputed partitions.

- **Tool.** PySR 2 with a template expression spec, `f(ρ, ρ_C, skew, heap, c0[category], c1[category], c2[category])`: one expression shared by all jobs, with at most 3 constants per job and stage (the category). PySR 2 removed the parametric expression spec that version 1 used for this. Φ-SO's class symbolic regression (Tenachi et al.) is the alternative.
- **Inputs** are dimensionless groups only: ρ_k, cache pressure C/U_storage, skew and heap ratio M_e/M_base. Every candidate expression is then unit-consistent. If dimensional inputs are added later, enable PySR's dimensional constraints.
- **Targets.**
  - logit g_k
  - log(S_k/V_k^sh) on stages that spilled at ρ > 1. P(S_k > 0) stays logistic in ρ, as in the zero-inflated spill model, and spill at ρ ≤ 1 (a hot partition, or W underestimated) is left to it. An amount fitted there would read log 0 for forms that vanish at ρ = 1, which on Chameleon dragged the constants and inflated σ_S from 0.4 to 254.
- **Operators:** +, −, ×, ÷, log, exp and max(·, 0), with complexity capped at 15. The reference forms, rewritten for these targets, are always added to the candidate list, so a search can replace them only by beating them.
- **Fixed candidates** are offered beside the seeds and the search's (`expression.FIXED_CANDIDATES`): the GC seed's term subsets, c0, c0 + c1 log ρ and c0 + c2 log heap, and for spill a flat amount, c0, and one saturating above ρ = 1, c0 − c1/ρ. Until December 2026 only the seeds were fixed. The GC seed's constants are fitted per stage without sign limits, and one stage with a falling ρ slope (21 of 56 had one) makes it inadmissible for every job, so selection picked among whatever PySR offered. That pool changed with every change to the store: GC's top form changed between all three fits of 2026-12-06 and 12-07, at top-form frequencies of 0.46–0.94.
- **Duplicates.** Candidates whose fitted values agree on every row within a relative 10⁻⁴ (`symbolic.EQUIVALENCE_TOLERANCE`) are one function written two ways, such as c0 and c0 − 3.569; the simplest is kept. Duplicates split bootstrap wins.
- **Admissibility.** Fit each candidate's constants per job and stage, then reject it if, for any of them, over ρ ∈ (0, 10 × the largest observed ρ], it:
  - is not monotone non-decreasing in ρ
  - is not finite

  A spill amount need not fall to zero as ρ → 1⁺: a step at ρ = 1 is admissible, because Spark's spill is close to one (see Tier 2). The threshold model P(S_k > 0), logistic in (ρ − 1)/τ, already keeps predicted spill near zero at ρ ≤ 1, so the amount is checked over ρ > 1 only. The first design required the amount to vanish at 1⁺, which rejected the step that PySR found on Chameleon data.
- **Data.** Pool stage executions with GC time, and those that spilled, from all jobs' runs. The Phase A step 2 runs are the only training runs with ρ > 1, so they remain required. Their grid spans both sides of ρ = 1 and several executor memories, so the threshold and the heap ratio are identifiable (see Profiling and experiment design). Spill in Spark 3.5 is close to a step at ρ = 1 (see Tier 2), a shape the reference form cannot take, so this search is where the reference spill form is most likely to be replaced.
- **Selection.** Choose among admissible candidates by forward-chaining validation that holds out each job's highest-ρ run, then apply the same stability rule as for libraries. A job is scored in the GC unit only if its GC rows span at least 2 executor memories (`symbolic.MIN_HEAP_LEVELS`). The heap term is identified only between heaps, and a job with one heap tests input size, not the regime: logistic regression, PageRank and query 25 had held-out logit errors of 1.4–3.5 from their tiny GC shares, which let the one-standard-error rule admit a constant in half the resamples. ρ is floored at 10⁻⁹ in the expressions' inputs, as the mechanisms floor it; 216 of 1,088 GC rows had ρ = 0 and read log ρ as log 10⁻³⁰⁰.
- **Result on 2026-12-07** (the store with the smoke lease, all fixes): GC c0 + c2 log(heap) at frequency 0.93, spill c0 − c1/ρ at 1.0. Before the concurrency change to ρ, the same fixes gave the same top forms with each of the three PySR candidate pools of 2026-12-06 and 12-07. Both drop a term of their reference form (GC its ρ term; spill its vanishing at ρ → 1⁺), so selection step 6 called for a human review: both were approved on 2026-12-07. Without a ρ term, the GC fraction rises only with a smaller heap, not with pressure on Spark's pool; whether it should rise with ρ waits for runs that shrink the heap itself at more executor memories (4 and 8 GiB besides 2 and 32).
- **Result on 2026-12-08** (164 runs on `compute_zen5_grado`, the new target): GC selects the constant c0 at frequency 1.0, and spill its reference form c0 + log(relu(1 − 1/ρ)) at 0.77. GC took 1–10% of task time at every heap and ρ; K-Means still spent 9–10% at 2 GiB executors against 5–8% at larger ones. On review (2026-12-08), the spill form was approved and GC keeps c0 + c2 log(heap) instead of the constant. Reviews are recorded in `forms.reviewed.REVIEWED`, which selection honors: a reviewed form that is still admissible goes on top of its unit, with the bootstrap frequency it won (0 for GC here) and selection's own top form named in the unit's reason; one that is no longer admissible leaves selection's result in place and asks for a new review.
- **With the PySR search** (the same 164 runs, `results/fit/20261208-022903`, 3.5 minutes): both reviewed forms stay admissible and on top, but neither wins a bootstrap resample once PySR's candidates compete (frequency 0, against 0.77 for spill without the search). Selection's own top forms are c0 + c1 ρ − 2.99 ρ_c for spill, linear in ρ with no threshold, and a constant shifted by skew for GC. Runtime and peak-memory accuracy match the fit without the search (in-sample MAPE 2.7–5.3%).

### Form uncertainty

Every retained form of a node is fitted in NumPyro: one fit with every unit at its top form, then one per alternative form of each unit, with the other units at their top forms. That is 1 + Σ(forms − 1) fits, not one per combination. Their predictions are combined by Bayesian stacking (Yao et al., 2018), with weights fitted to the forward-chaining held-out log predictive density. Each Monte Carlo draw of the forward pass picks one form per unit with the stacking weights, and takes that unit's parameters from the fit that used its form. This is sound because the likelihood factorizes along the graph on observed parents. A unit's top form is the one with the highest stacking weight. Intervals therefore widen where plausible forms disagree, typically at machine counts far beyond the profiling grid, where log m and m log m can fit equally well yet diverge.

### Rediscovery check

This check tests the method itself and is not a fitting step. Run it at the end of milestones 2, 3 and 6:

- **Library selection.** Report, per node, how often the reference form is retained.
- **Blind symbolic regression on Tier 3.** Run free symbolic regression on T_k and T_step with normalized inputs (V/(n·B), m, N) and no reference terms seeded. Report whether it recovers Ernest's terms and the 2(N−1)/N all-reduce term.

Either outcome is a result for the paper. Rediscovery supports the procedure. A form that differs from the published one and extrapolates better is a finding.

## Noise model and uncertainty

Each stochastic node gets multiplicative log-normal noise, and uncertainty is propagated through the graph by Monte Carlo so that every prediction comes with an interval.

```latex
\log Y_i = \log f_i(\mathrm{pa}(Y_i); \boldsymbol{\theta}_i) + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma_i^2)
```

- **Node noise σ_i** is estimated from repeated runs at the same configuration (run each profiling configuration twice where budget allows) and from fit residuals.
- **Stage times keep their mean.** Stage and task times are fitted so that the mean is right (the NNLS is weighted for E[y]; stage time and busy slot-time sum task durations), so their noise is ε_k − σ_k²/2, whose exponential has mean 1, and the likelihoods center log T_k and log task time at log f − σ²/2. Noise centered on the median, as for the other nodes, put a stage's fitted mean e^(σ²/2) above its median; a sum of many stages concentrates near the sum of means, so with σ_T = 0.69 query 25's predicted median ran 22% above every run on the target, though its mean path was unbiased (1.006 of the runs).
- **Stage noise is per stage and per execution.** σ_T,k is each stage's own spread of log residuals within a run, shrunk toward the job's pooled value with the weight of 5 rows (`modular.STAGE_SIGMA_PRIOR_ROWS`); one shared σ_T let a job's noisiest small stages set it for its large ones. A stage repeated n times sums n executions, so its total's noise is ε_k/√n − σ_k²/(2n) (`forward.stage_noise`); a single draw scaled by n had kept logistic regression's 12–14 repeated stages as noisy as one execution.
- **Effect on the target's 164 profiling runs** (in-sample, 2026-12-08): median-prediction MAPE 5.1% (K-Means), 5.3% (logistic regression), 4.9% (PageRank), 2.7% (Sort) and 5.3% (query 25, from 22%); bias −5.3% to +1.6%; median 90%-interval width 19–92%, from 31–157%; coverage 84% (PageRank) to 100%.
- **Parameter uncertainty** comes from the NumPyro posterior (see Fitting procedure); bootstrap refits of the NNLS initialization serve only as a quick check.
- **Form uncertainty** comes from stacking the retained forms of each node (see Functional-form discovery).
- **Independence assumption:** noise terms are independent across nodes given parents. Correlated noise between stages of the same run (e.g., a slow node affects every stage) is captured by a shared per-run random effect η_run added to every log T_k.
- **Deterministic nodes** (task counts, derived CPU utilization, M_req closed form) carry no noise of their own; uncertainty reaches them only through parents.

Reported quantities: P50, P95 and a 90% interval for each outcome, plus an out-of-support flag (see Prediction, counterfactual queries and guards). Calibration target: 90% intervals should contain 88–92% of held-out observations.

## Profiling and experiment design

A new job with no history gets three profiling phases, about 20 runs in total, most of them single-machine runs of under a minute. The key idea is that memory pressure is a ratio, so shrinking memory at small input size reaches the spill and recompute regimes that a full-size run would hit, without paying for full-size runs. Chameleon runs confirmed this for spill and, more loosely, for recompute (see Chameleon environment).

**Phase A: single-machine profile (about 11 runs).**

1. Run on one machine at 3 input fractions (default 0.5%, 1%, 2% of s_target) with generous executor memory. This fits Tier 1 (a_k, b_k), the expansion factor ω_1 and the working set W_k.
2. Repeat the largest fraction at predicted ρ of about 0.8, 1.25, 2 and 4, at several executor memories: the generous one, 8, 4 and 2 GiB, less those below the job's user-memory floor. This fits the spill threshold and amount and the GC parameters, so the threshold behavior is observed rather than assumed. The point below 1 pins the threshold from the no-spill side. The executor memories let ρ and the heap ratio M_e/M_base vary independently, since the GC form depends on both. The first design used two (the generous one and 2 GiB): GC then rose with the smaller heap but barely with ρ, and the selected GC form kept the heap term alone, so four levels are used to tell whether GC rises with ρ at all.

**How step 2 reaches ρ.** Shrink spark.memory.fraction f_spark at fixed M_e, so that U_e = f_spark (M_e − 300 MB) = (a W + C)/ρ, with a = c_e on one machine. Do not shrink M_e. Shrinking M_e also shrinks user memory, (1 − f_spark)(M_e − 300 MB), which ρ does not count. User memory holds what the unified pool does not, such as the Parquet row group each task is reading. On Chameleon, 12 of 13 runs that shrank M_e died of OutOfMemoryError in Spark's Parquet reader (256 MiB row groups) before the pool could spill. With 8 MiB row groups, 3 of 4 still failed. f_spark is a Tier 0 variable, so these runs need no new model terms. Two floors bound how far ρ can be pushed:

- **Page floor.** A sorter cannot run without one memory page and its pointer array. When a task's share of the pool, U_e / c_e, falls below about 4 pages, Spark fails the task ("Unable to acquire memory") instead of spilling. Keep per-task data well above a page: fix spark.buffer.pageSize (1 MiB) and choose shuffle partitions so that reduce tasks hold tens of MiB at the step 2 fraction. A run below the floor is skipped, not run.
- **User-memory floor.** User memory must hold every concurrent task's objects outside the pool. K-Means at c_e = 8 needed more than about 1 GiB of it: 3 of 12 runs at M_e = 2 GiB died of heap exhaustion, even at ρ = 0.8. The floor is per job (`profiling.USER_MEMORY_FLOORS`): 1.3 times the largest user memory per task a job failed at (K-Means: 196 MiB, so 256), or, with no failures, the smallest it ran with, rounded down (Sort 159, the aggregation 182, the join 150 MiB, all at 2 GiB in lease 2). A job with no runs yet gets K-Means' 256 MiB, which rules out 2 GiB executors at c_e = 8 for any f_spark. This floor sets the smallest executor memory.

The cost is small: step 2's 8 runs at 2% on one machine take about a minute each including Spark start-up.

**Phase B: multi-machine design (4–6 runs).**

- Candidates: input fractions {1%, 2%, 4%, 8%} × machines {2, 4, 8}, on the target machine type (machine counts stop at 8 to fit the budget; see Budget plan).
- Choose runs by D-optimal design on the Tier 3 NNLS features (as Ernest does), weighting each candidate by its estimated cost (predicted runtime × m × hourly price, or SU rate on Chameleon). The features are scaled by their largest value over the candidate grid, and the design starts from the configurations the job already has. Until 2026-12-07 each candidate was scaled by itself, which made every row equal, so the design chose by cost alone.
- Constraint: at least two distinct m values per input fraction, so θ_2 and θ_3 are identifiable.

**Phase C: active refinement (0–4 runs, optional).**

- Given the user's target region (e.g., s_target, m in 8–64), compute the posterior predictive variance of log T and M_req across that region.
- Pick the candidate run with the largest expected variance reduction per dollar; refit; repeat.
- Stop when the 90% interval for T at the target is narrower than ±20%, or the budget is spent.

**Other machine types.** Profiling runs must use the target machine type in v1. Supporting other types needs either a short calibration benchmark per type (as PerfOrator does with calibration queries) or cross-job transfer (see Cross-job transfer and historical data).

**GPU jobs.** Training runs execute a fixed number of steps (default 10 warmup plus 50 measured) instead of full training; per-step metrics stabilize quickly, so this cuts profiling cost sharply.

- Phase A: one GPU at 3 batch sizes to fit A_k, G_0 and θ_c. One more run with GPU memory capped (torch.cuda.set_per_process_memory_fraction) locates the out-of-memory boundary without needing a smaller GPU, the GPU counterpart of the memory-shrink trick.
- Phase B: GPU counts in powers of two up to the GPUs per machine, then 2 and 4 machines, to separate all-reduce costs within a machine (NVLink or PCIe, by node type) from those across the network.
- In the RAPIDS extension, Spark jobs follow the Spark phases, with the GPU memory pool shrunk in Phase A step 2 instead of executor memory.

## Shared-cluster profiling under a fixed budget

Profiling and evaluation runs are packed onto shared leases to cut service-unit (SU) use. Co-location is a controlled, recorded variable, so its effect is measured and removed rather than left as noise.

**How SUs are spent.** Assuming SUs accrue per reserved node for the whole lease (check each node type's rate in the allocation):

```latex
\mathrm{SU} = \sum_{\text{leases}} n_{\text{nodes}} \times \text{lease hours} \times \text{rate}_h
```

Idle reserved nodes and provisioning time cost as much as running jobs. The goal is to keep every reserved node busy and end each lease as soon as its batch finishes.

**Three sharing modes, in order of preference:**

| Mode | How | Interference | Use for |
| --- | --- | --- | --- |
| Partitioned | Split one lease's nodes into disjoint groups, each running its own Spark cluster at the same time (e.g., 16 nodes as 1×8 + 2×4) | Shared switch and uplink only | Default for Phase B, Phase C and evaluation runs |
| Back-to-back | Reuse the same cluster for consecutive runs without releasing the lease | None between runs, once caches are cleared | Runs that need the whole lease; replicates |
| Node-shared | Several small runs on the same nodes with cgroup-pinned cores and memory | Memory bandwidth, CPU cache, disk and network | Phase A single-machine profiles only |

Isolation rules: give each partition its own HDFS (or a local copy of the input) so storage traffic stays inside the partition. Between back-to-back runs, drop the OS page cache and restart Spark executors to clear JVM state.

GPU nodes are shared by whole GPUs (CUDA_VISIBLE_DEVICES), not within a GPU, unless the GPU supports MIG partitions. Runs on different GPUs of the same machine count as node-shared, since they share PCIe, CPU cores and host memory; GPU evaluation runs get whole machines.

**Model changes.** Add three interference variables to Tier 0 for every run:

- L_node: number of co-runners on the same nodes (0 in partitioned and back-to-back modes).
- L_net: aggregate shuffle rate of co-runners on the same switch, from their measured shuffle bytes over time.
- L_disk: aggregate disk rate of co-runners on the same nodes.

They enter the stage runtime equation through effective bandwidths and a compute slowdown:

```latex
B_{disk}^{eff} = \frac{B_{disk}}{1 + \beta_d L_{disk}}, \qquad B_{net}^{eff} = \frac{B_{net}}{1 + \beta_n L_{net}}, \qquad \theta_{1,k}^{eff} = \theta_{1,k} (1 + \beta_c L_{node})
```

The β values are non-negative and shared across jobs, because they describe the hardware. Since we choose which runs share a lease, co-location is an intervention: assign co-runner pairings at random within a batch so that L is not correlated with job configuration. Deployment predictions use do(L = 0), or the expected load where the target cluster is shared.

**Calibration runs.** Per hardware type, run 2–3 pairs of one configuration solo and co-located (in each sharing mode used) to anchor the β values. Keep at least one solo run per job as an anchor; if its residual differs from that job's co-located runs by more than the model predicts, flag the job's interference terms for review.

**Budget-aware scheduler.** Inputs: candidate runs from experiment design, each with a node count and a predicted P75 duration (from the current posterior, or the family prior for a new job); available node types; SU rate per type; remaining budget.

1. Group runs by hardware type, one lease per type per batch.
2. Choose the lease size: the smallest node count that fits the largest run, rounded so partitions pack evenly (powers of two match the {2, 4, 8, 16} design grid).
3. Pack runs into partition × time slots with longest-first greedy strip packing; fill idle node gaps with Phase A single-machine runs.
4. Estimate SU = lease nodes × makespan × rate. If it exceeds the per-batch cap, drop the candidate with the lowest expected information gain per SU and repack.
5. Run the batch, refit the model and re-predict durations before scheduling the next batch.

Experiment design (Phases B and C) now ranks candidates by expected information gain per SU instead of per dollar. Lease creation and release can be scripted with Chameleon's python-chi library.

**Budget tracking.** Each run records its lease, partition and attributed node-seconds. The scheduler keeps a running SU total and stops issuing batches when the remainder falls below a reserve (default 10%) kept for re-runs and evaluation.

**Chameleon rates and leases.** SU estimates use 1 SU per node-hour for CPU nodes and 2 for GPU nodes unless a lease reports otherwise. Development batches use short leases of a few hours to a day; the scheduler caps any lease at the 7-day maximum and splits longer plans into consecutive leases (see Pre-implementation decisions).

**Evaluation runs.** Ground-truth runs (full-size test runs and memory sweeps for M_req) use partitioned or back-to-back mode only, never node-shared, so interference does not contaminate test labels. Pack the full-size test runs of different jobs into the same lease to share its cost.

## Instrumentation and data schema

All model variables come from a Spark listener plus node-level monitoring; nothing requires changing the job's code.

| Variable | Source | Aggregation per stage |
| --- | --- | --- |
| V^in, V^out | Task metrics inputMetrics.bytesRead, outputMetrics.bytesWritten | Sum |
| V^sh | shuffleWriteMetrics.bytesWritten | Sum |
| Remote shuffle bytes | shuffleReadMetrics.remoteBytesRead | Sum (checks the (m−1)/m term) |
| n_k | Stage info numTasks | As is |
| S_k | memoryBytesSpilled, diskBytesSpilled | Sum |
| g_k | jvmGCTime / executorRunTime | Ratio of sums |
| Compute time | executorCpuTime | Sum |
| W_k (observed proxy) | peakExecutionMemory per task, with spark.buffer.pageSize fixed | P95 over tasks |
| T_k | Stage submission to completion time | Wall clock |
| Slot wait of T_k | Task launchTime and finishTime of earlier-submitted stages overlapping the stage | Busy slot-seconds inside the window, over N |
| Hosts, lost executors | Task host; executor added and removed events | Distinct hosts per run; executors removed before the application ends |
| M_peak | Executor metrics JVMHeapMemory, OnHeapExecutionMemory, OnHeapStorageMemory, ProcessTreeJVMRSSMemory | Max per executor, then max; the driver excluded |
| Memory over time | The same metrics, each one's peak since the executor's last heartbeat | One sample per executor and heartbeat (memory table) |
| M_total, M_driver | The same metrics | Sum of the executors' peaks; the driver's peak |
| C | Storage memory used by cached RDDs | Max per executor |
| M_base | Heap in use after a full collection, less Spark's on-heap execution and storage memory at that moment (executor plugin, GC notifications) | Max per executor, then max; the driver excluded |
| M_jvm (check) | The same, at the full collection the plugin forces as each executor starts | Max over executors |
| CPU utilization (check) | Node exporter or cgroup CPU counters | Mean over stage window |
| G_peak (GPU jobs) | DCGM or nvidia-smi memory.used | Max |

ProcessTreeJVMRSSMemory needs spark.executor.processTreeMetrics.enabled=true; executor metric polling should be set to about 1 second (spark.executor.metrics.pollingInterval).

Memory samples arrive with executor heartbeats, so leases set spark.executor.heartbeatInterval to 2 s (the default, 10 s, gives a one-minute run 6 samples per executor). KS+ cuts each executor's series into segments, and Ruya models the total across executors, M_total. The driver's heartbeats carry stage keys too. Until December 2026 the listener let them into the stage peaks, so a run's M_peak could be the driver's memory, not an executor's. On the local cluster the driver's peak was 2.3–2.5 times the largest executor's. Leases 1–3 cannot be corrected: their M_peak above 8 GiB (the driver's memory) is an executor's, and below it, it may be either.

peakExecutionMemory counts whole memory pages, and Spark sizes pages from the pool unless spark.buffer.pageSize is set. With 32 GiB executors a page was 64 MiB, so a sort task holding 10 MiB reported 66 MiB, and the W fitted from it would track M_e and f_spark rather than the data. Every run therefore fixes the page size (1 MiB). The one page each sorter holds is then a real minimum of W, not an artifact.

M_base comes from an executor plugin in the listener's jar (`TcppPlugin`, enabled with spark.plugins). Heap metrics at generous memory mostly count uncollected garbage (see Tier 3: resource outcomes), and so does the heap after G1's young and mixed collections, which leave old-generation garbage. Only a full collection leaves the live heap alone. The plugin listens for the JVM's garbage-collection notifications and sends each collection to the driver, which writes it into the listener's output: the heap before and after, the old generation after, and Spark's on-heap execution and storage memory just after. The ingest uses full collections only. Subtracting Spark's pools from the heap after one leaves M_base: the JVM's, Spark's and the tasks' own objects.

At generous memory the JVM rarely collects the whole heap, so the plugin forces full collections (System.gc(), a full collection under G1), set by spark.tcpp.gcProbe:

- start (the default): once as each executor starts, before it is offered tasks. The heap is nearly empty, so the pause is short. The result, M_jvm, is the floor without any task's objects.
- idle: also whenever an executor has run no task for 1 s (spark.tcpp.gcProbeIdle), once per idle spell. This measures what tasks leave behind at generous memory. A probe is a pause, and a stage that starts during it waits for it. Phase A runs and the smoke batch use it (`memory_regime.GC_PROBE`), with -XX:MaxHeapFreeRatio=100: after a full collection G1 otherwise returns free heap to the OS, which the next stage pays to take back, and RSS (part of M_peak) drops with it. On a local cluster an idle probe cut an executor's committed heap from 1,406 to 508 MiB, regrown to 1,262 MiB within 2 s; with the flag it stayed. The run summary reports each run's idle probes, longest probe pause and largest share of T one executor spent in probes.
- off: the JVM's own collections only.

M_base still misses objects that live only while a task runs (a Parquet reader's row group) unless the JVM collects fully during the task, which it does under memory pressure. Spark's storage memory is an estimate of cached blocks' size, so the difference is clamped at zero. On a local cluster (JDK 17, two 4 GiB executors, K-Means with its points cached), start probes paused 28–29 ms and left 30 MiB; idle probes paused up to 68 ms; M_base was 91 MiB, while the executors' heap and RSS peaked at 1.7–2.0 GiB (tests/fixtures/gc_local_cluster.jsonl). The pause at 32 GiB is not yet measured.

**GPU jobs add:** torch.cuda.max_memory_allocated and max_memory_reserved per step window; memory used and GPU utilization from nvidia-smi, sampled each second (DCGM adds SM activity and PCIe and NVLink bytes, but no model term reads them, so it is installed only for diagnostic runs); per-step time split into data loading, forward and backward, and optimizer (step hooks); NCCL all-reduce time. DDP and FSDP reduce gradients during backward, so no phase of the step isolates communication. It is separated by recording a second set of steps under `no_sync()`, which skips the all-reduce, and timing one all-reduce of the gradient size on its own. The difference between the two backward times is the exposed communication, once DDP's own per-step work is removed. That work is the same difference measured on one GPU, where nothing is communicated (2.8 ms of a 17 ms backward on V100). Exposed and full communication then give ω for the run. Spark RAPIDS jobs add the plugin's per-stage GPU metrics, such as GPU semaphore wait time and spill to host memory.

**Data characteristics d** are computed once per input from a 0.1% sample: record count, mean record size, HyperLogLog distinct count of the main key, share of records held by the top 1% of keys, and fraction of zero values for numeric data.

**Matching stages across runs.** Spark stage ids differ between runs. Each stage gets a signature. SQL jobs hash the physical-plan operator chain (operator names and key expressions, not literal values); RDD jobs hash their operator scopes plus the names and types of their RDDs, normalized like plans. Both hash whether the stage is its Spark job's result stage (the job's largest stage id) or a shuffle-map stage. A global sort's range-partitioner sample is a result stage that reads the whole input and writes nothing; the sort's map stage has the same plan and scopes but writes the shuffle, and took a quarter of the time. K-Means' caching pass and its iterations differ the same way. Not the call site: Spark takes it from the first frame outside Spark core, and inside MLlib which frame that is changed between runs of one K-Means program, splitting its stages. Normalization also has to handle two things. A cached relation read inside another cached relation loses its lineage: PageRank caches each iteration's ranks from the last one's, so its plan otherwise prints every earlier iteration and its signature never repeats. Spark ML uids (`LogisticRegression_4bfde0df7e08`) are stripped: MLlib puts them in the names of the RDDs it caches, and they are new on every run. A signature that repeats within a job gets iteration indices 0, 1, 2 and so on. Models are keyed by job id and stage signature.

**Storage.** Two Parquet tables:

- runs: run_id, job_id, all Tier 0 fields, d features, start and end time, cluster load indicator, lease id, node partition, sharing mode, co-runner run ids and their measured shuffle and disk rates, attributed node-seconds, source (profiling, historical, or evaluation: a held-out run, stored for scoring but never used for fitting or form selection). Tier 0 includes the input file size s_file, which the task-count rule needs, and for jobs reading several tables each table's bytes and file count; experiments read them from the files with stat.
- stages: run_id, stage_signature, iteration, parent signatures, the table a scan stage reads, and every per-stage metric above.
- memory: run_id, executor id and host, time, and the memory metrics above per heartbeat; the runs table adds M_total and M_driver.
- gc: run_id, executor id and host, time, collector, action, cause, the plugin's probe (start, idle or none), pause, whether it was full, heap before, after and committed, old generation after, Spark's on-heap execution and storage memory, and non-heap memory; one row per collection. The runs table adds M_base and M_jvm.
- gpu_runs (`tcpp/collect/gpu_runs.py`): one row per step-limited GPU training run. It holds the GpuConfig (the all-reduce bandwidth table included, so the configuration rebuilds exactly), the measured step time and its phases, per-GPU memory peaks (sampler, allocated, reserved), whether the run ran out of memory, and the communication terms. It also names the model exactly enough to rebuild its training graph offline at any batch size: source (torchvision, Hugging Face, MLperf), name, revision, configuration overrides, per-sample input shape and optimizer. The GPU (name, memory, SM count, compute capability) and the PyTorch and CUDA versions are recorded too, since DNNPerf and TraPPM read the computation graph and GPUMemNet the layers, and an exported graph depends on the PyTorch version. A training script saves one result file per run (`gpu_metrics.run_result`), and `gpu_runs.load_runs` gives the GPU fit a job's training runs.

## Fitting procedure

Fitting is modular first, then joint: each node is fitted on its observed parents in topological order, and an optional end-to-end pass corrects compounding error.

0. **Forms.** Run Functional-form discovery on the pooled profiling data. Steps 1–6 then fit each retained form of each node; the equations they name are the reference forms.
1. **Tier 1.** For each stage, robust linear regression (Huber loss) of log V_k on log s and z(d, p), with b_k ≥ 0.
2. **Tier 2.** Fit W_k from task-level peakExecutionMemory against V_k / n_k and skew. Tasks in stages without spill are exact observations; tasks in spilling stages are capped at usable memory and enter as lower bounds (censored likelihood). Then fit (τ, λ) and the GC parameters by bounded nonlinear least squares (scipy least_squares, method trf) using observed ρ, S and g. Runs from Phase A step 2 are what make τ identifiable.
3. **Tier 3.** Fit the per-task terms from task-level durations, then fit stage-level T_k with θ_2 and θ_3 shared across all stages of the job. A task is in its stage's first wave when its task id is among the stage's N lowest (Spark numbers tasks in launch order). Stage times are observed windows less the time a stage waited for an earlier sibling's slots, its busy slot-time over the overlap (summed task run time over N). Where the listener recorded task launch and finish times, the wait is measured: the earlier stages' busy slot-seconds inside the stage's window. Both fits weight errors by the fitted value rather than the observed one (a gamma-GLM working weight). Runtimes add up, so the mean is what matters, and error relative to each observation pulls the fit toward short values when the outcome is bimodal, as a join's scans are when either may run first and pay the warm-up. The six-column NNLS fit per stage is kept only as the initialization and the Ernest baseline. Fit θ_drv on job-level residuals.
4. **Noise.** Estimate σ_i from residuals and replicate runs; estimate the per-run random-effect variance from correlated stage residuals.
5. **Joint refinement (optional).** Implement the whole forward pass in JAX or PyTorch with softplus-parameterized non-negative parameters. Initialize from steps 1–4 and minimize the sum over nodes of squared log errors, feeding predicted (not observed) parents downstream. This reduces error compounding when predictions chain through Tier 1 → Tier 2 → Tier 3.
6. **Residual learners.** Fit last, on residuals of the refined model.

**Default fitting path for v1 (NumPyro); steps 1–5 above provide its initialization.** Write the same model in NumPyro: half-normal priors on non-negative parameters, hierarchical priors from the Cross-job transfer section, log-normal likelihoods per node. Use NUTS with 4 chains × 1,000 draws. A job with 10 runs and 6 stages has roughly 100 parameters, so sampling should take seconds to a minute on a CPU.

**Model checks after every fit:** posterior predictive check on held-out runs; flag any stage whose MAPE exceeds 25% for manual review; confirm θ values are physically plausible (e.g., θ_1 implies a per-core throughput between 1 MB/s and 2 GB/s).

## Prediction, counterfactual queries and guards

Every query is an intervention do(x) on Tier 0 followed by a forward pass through the graph, repeated over parameter and noise samples.

**Forward pass for one configuration x:**

1. Draw one retained form per node with the stacking weights, then that form's parameters (posterior sample or bootstrap refit) and a run effect η_run.
2. Compute Tier 1: V_k and n_k for every stage.
3. Compute Tier 2: W_k, C, ρ_k, S_k, g_k.
4. Compute Tier 3: T_k and busy slot-time b_k; T by makespan; u_k, M_peak.
5. Repeat 1,000 times; report P50, P95 and the 90% interval.

**Supported queries:**

| Query | How it is answered |
| --- | --- |
| Runtime and resources for x | Forward pass |
| Memory requirement for (s, m, h) | Bisection on M_e: smallest value with P50 runtime within 5% of the M_e → ∞ runtime, never below the zero-spill closed form (ρ = 1) or the user-memory floor (since 2026-12-08, see Budget plan); the bisection alone is reported alongside |
| Cheapest configuration meeting deadline D | Grid over machine type, m and M_e; keep configurations with P95 T ≤ D; minimize P50 cost = T × m × price |
| Effect of changing one knob | Difference of forward passes, do(x) vs do(x′), with shared samples |
| Why is it slow? | Decompose T_k into its four terms and report the dominant one per stage |

**Extrapolation guards.** Each prediction carries flags that the caller can act on:

- **Size extrapolation:** s more than 10× the largest profiled input. Intervals are still reported but marked low confidence.
- **Unseen regime:** any stage with predicted ρ > 1 when no profiling run had ρ > 1 for that stage. Suggest one Phase A step 2 run.
- **Unseen configuration:** machine type or job parameter values outside training data.
- **Residual off:** the residual learner was disabled because the query is outside its training range.
- **Form disagreement:** the P50s of a node's retained forms differ by more than the 90% interval of its highest-weighted form. The answer depends on which scaling law holds; suggest a Phase C run at the query point.
- **Reference form:** a node used its reference form because its operator type had too little data for selection.

## Cross-job transfer and historical data

Jobs share the graph and draw their parameters from family-level priors, so a new job starts from a good guess and needs fewer profiling runs. Historical runs are used too, but treated as observational data.

**Hierarchical parameters.** Group jobs into families (e.g., iterative ML, SQL aggregation, graph processing) and group stages by operator type (scan, shuffle-map, aggregation, join, iteration body). For any parameter θ of stage type t in family f:

```latex
\log \theta_{j,k} \sim \mathcal{N}(\mu_{f,t}, \, \Sigma_{f,t})
```

μ and Σ are learned from all past jobs. With no profiling runs, the model predicts from the prior; each run then narrows the posterior. Evaluate how many runs are needed to reach a target accuracy, versus no-transfer.

Transfer works at two levels. Forms are shared by operator type across all families (see Functional-form discovery), and constants are shared through these family-level priors. A new job therefore inherits both the shape of each law and a starting value for its constants.

**Machine-type transfer.** Make hardware enter only through physical quantities (c_h, R_h, B_disk, B_net) and a per-type compute speed factor κ_h on θ_1. κ_h is learned from all jobs run on that type, so a job profiled on one type can be predicted on another.

**Historical runs are observational.** Users chose those configurations, often scaling m with s, and often under different cluster load. Three steps make them usable:

1. **Record the confounders.** Store cluster load (concurrent jobs, node CPU at submission) and treat it as a Tier 0 variable. Unrecorded load is the main hidden confounder.
2. **Check overlap.** If historical (s, m) pairs lie on a narrow ridge (m almost proportional to s), flag θ_2 and θ_3 as weakly identified and add 1–2 profiling runs off the ridge.
3. **Down-weight by trust.** Give historical runs a likelihood weight below 1 (default 0.5) relative to controlled profiling runs; tune on held-out data.

Because all Tier 0 variables are observed and nothing downstream causes them, adjusting for them satisfies the backdoor criterion, provided cluster load is recorded. If it is not, report that historical-only predictions may be biased.

## Pre-implementation decisions

These decisions are fixed for v1, and the sections above already reflect them. Items under "Deferred to implementation" can be settled while coding.

| # | Topic | Decision |
| --- | --- | --- |
| 1 | Spill is often zero | Spill is zero-inflated: a logistic model for P(S_k > 0) given ρ, and a log-normal model for the amount when positive. The threshold is fitted from Phase A step 2 runs. Spill stays out of the log-space noise model. |
| 2 | Working set is capped when a stage spills | W_k is fitted on stage executions without spill; spilling ones enter as lower bounds in a censored likelihood. peakExecutionMemory excludes user objects, which fall into M_base. |
| 3 | Few observations per stage | Tier 2 terms and the per-task compute term are fitted from task-level metrics, so each task is an observation. θ_2 and θ_3 are shared across a job's stages. Hierarchical priors are used from the first fitting milestone. |
| 4 | One fitting path | NumPyro is the single fitting path. Modular NNLS fits serve only as initialization and as the Ernest baseline. |
| 5 | Spark environment | Spark 3.5 with the standalone cluster manager inside each lease; Adaptive Query Execution disabled; input copied to a per-partition HDFS or local disk, whichever sets up faster for that job. spark.buffer.pageSize is fixed at 1 MiB, so measured W does not depend on memory settings. Shuffle partitions are fixed per job (a Tier 0 setting), large enough per task to clear the page floor in Phase A step 2. Executors log GC. |
| 6 | Stage signatures | SQL jobs: hash of the physical-plan operator chain (operator names and key expressions, not literal values). RDD jobs: hash of operator scopes plus normalized RDD names and types (not the call site, which varies between runs inside MLlib). Both include result stage against shuffle-map stage. A signature that repeats within a job gets iteration indices 0, 1, 2 and so on. |
| 7 | Input size for GPU training | Split into dataset size, which sets steps per epoch and total runtime, and per-step inputs (batch size, sequence length or image size), which set step time and memory. |
| 8 | Job specification | One YAML file per job declares the entry point, job parameters p with types, data characteristics d to extract, profiling sweep values and the workload family. |
| 9 | Chameleon environment | See below. |
| 10 | Functional forms | Forms are shared per operator type, not per job or workload type. Library-selected nodes use sparse selection over terms with stated mechanisms, scored by forward-chaining validation. Only spill amount and GC fraction use symbolic regression (PySR, dimensionless inputs). Up to 5 forms per node are kept and stacked. Reference forms are the fallback and the baseline. Discovery never sees test-split runs. |

**Example job specification:**

```yaml
job: kmeans
family: iterative_ml
framework: spark
entry: jobs/kmeans.py
params:
  k: {type: int, profile: [4, 8]}
  max_iter: {type: int, profile: [10]}
data:
  path: data/points/
  features: [record_count, mean_record_size, sparsity]
profile:
  input_fractions: [0.005, 0.01, 0.02, 0.04, 0.08]
  machines: [2, 4, 8]
```

**Chameleon environment.**

- **Interconnect varies by node type.** Some Chameleon GPU nodes have NVLink and some use PCIe only, so B_ic is measured per node type, never assumed. At CHI@UC, `gpu_v100` (4× V100 SXM2 32 GB) connects every pair of GPUs by two bonded NVLink links (`nvidia-smi topo -m` shows NV2), and `gpu_a100_nvlink` also has NVLink. At CHI@TACC, `gpu_p100_nvlink` has NVLink, while `gpu_p100` has 2× P100 on PCIe. `gpu_rtx_6000` has one GPU, so it has no intra-machine communication. Only `gpu_v100` has been measured; the rest is read from Chameleon's hardware listing.
- **Measured on `gpu_v100` (CHI@UC, December 2026).** Gradients of 537 MB (134M fp32 parameters), DDP over NCCL:

  | GPUs | All-reduce alone | Bus bandwidth B_ic | Predicted from one pair (48.4 GB/s) | ω |
  | --- | --- | --- | --- | --- |
  | 2 | 13.3 ms | 40 GB/s | 11.1 ms | 0.39 |
  | 4 | 6.7 ms | 121 GB/s | 16.6 ms | 0.50 |

  A copy between any two GPUs runs at 48.4 GB/s each way, and host-to-GPU at 7.4 GB/s. With 2 GPUs, NCCL has one NVLink pair to work with. With 4, each GPU uses its links to all three others at once, so bus bandwidth triples and 4 GPUs reduce twice as fast as 2. Step time follows: 39.6 ms on 2 GPUs against 34.8 ms on 4, repeatable to 0.03 ms. ω also differed between the two GPU counts (see Deferred to implementation).
- **Calibration measures B_ic.** On first use of a GPU node type, time one all-reduce at each GPU count in Phase B's grid (1 to n_g within a machine, then across 2 machines), which costs seconds per count. The result fills B_ic(n_g, m) for that type.
- **Measured on `compute_cascadelake_r` (CHI@UC, December 2026).** 96 hardware threads, 187.5 GiB of memory, disk writes at 378 MB/s and 2.57 GB/s between nodes (25 GbE). Runs used 4 executors of 8 cores per node.
- **Memory pressure behaves as a ratio for spill, and approximately for recompute.** The test reached the same ρ at three scales by shrinking f_spark at 32 GiB executors: 2% of s_target (Phase A step 2), 8% (4 times the data per executor) and 16% (8 times), all on one machine. The 16% runs were planned on two machines to add the network, but no executor on the second machine started: the driver advertised its hostname, which the other node could not resolve. Every run planned on two machines, in both leases, ran on the driver's machine alone. Setting spark.driver.host to the driver's address fixes this: a third lease (fa881f35, 1.59 SU) ran 48 runs, 32 on two machines, all with executors on both hosts and shuffle read across the network (see Two machines, below). Results from two leases, about 3.3 SU:

  | Job | Measure | ρ | 2%, 1 machine | 8%, 1 machine | 16%, 1 machine |
  | --- | --- | --- | --- | --- | --- |
  | Sort | Spill per input byte | 1.5 | 0.79 | 0.79 | 0.78 |
  | Sort | Spill per input byte | 3 | 0.79 | 0.79 | 0.78 |
  | Sort-merge join | Spill per input byte | 1.5 | 0.49 | 0.51 | 0.51 |
  | Sort-merge join | Spill per input byte | 3 | 0.86 | 0.89 | 0.88 |
  | K-Means (cache recomputed) | Slowdown against generous memory | 1.5 | 1.46 | 1.52 | 1.66 |
  | K-Means (cache recomputed) | Slowdown against generous memory | 3 | 1.59 | 1.88 | 2.00 |

  Spill amounts agree within 5% across scales. The recompute slowdown agrees at ρ = 1.5 but grows with scale at ρ = 3, by 26% at 16%, so small-input profiling seemed to underpredict the cost of the recompute regime there. The fitted model accounts for it: refitted on 2% runs, it predicts the 8% and 16% recompute runs within 10% (see first fit below). Every run at f_spark succeeded except K-Means at 2 GiB executors (the user-memory floor) and one aggregation run skipped below the page floor.
- **First fit and form discovery (lease 2, December 2026).** The 111 successful runs were ingested (90 training, 21 held out) and fitted per job, with form discovery on the training runs only. That needed the Tier 1 split rule (Spark's task counts, matched for every stage execution) and separate jobs for the uniform- and Zipf-key aggregations, whose plans differ. Held-out runs are at 8% and 16% of s_target, so they test size and regime extrapolation at once. The first fit missed both:

  | Job | First fit: training MAPE | First fit: held-out MAPE | Held-out ratio, predicted/observed |
  | --- | --- | --- | --- |
  | Hash aggregation | 7% | 54% (40% with reference forms) | 1.05 at generous memory, 1.1–2.1 at ρ = 1.5 and 3 |
  | Hash aggregation, Zipf key | 7% | none held out | |
  | Sort-merge join | 7% | 26% | 0.68–0.79 |
  | K-Means, cache in memory | 21% | 37% | 0.84 at generous memory, 0.52–0.64 at ρ = 1.5 and 3 |
  | K-Means, cache on disk | 6% | none held out | |
  | Sort | 29% | 36% | 0.60–0.67 |

  The causes were structural, not in any one fitted constant. Sort's training runs were already 30% low, which pointed at how stage times add up to T rather than at extrapolation:
  - **Merged stages.** Sort's range-partitioner sample and its map stage shared a signature, as did K-Means' caching pass and its iterations. Fixed by hashing the stage kind (see Instrumentation).
  - **Missing driver order.** Spark's parents link stages within one Spark job only. Listing, sampling and iteration jobs looked parallel, so the longest path took the largest of them, and θ_drv absorbed the rest as a constant (23 s for K-Means). Fixed by the driver-order edges and the makespan (see Tier 3: stage runtime).
  - **Shared slots.** The join's scans run together. The longest path took the larger where FIFO gives about the sum of busy times, and the wait leaked into θ_0 (3.4–3.7 s against 0.5 s elsewhere).
  - **Whole waves, and per-task costs folded into θ_1.** 48 tasks on 32 slots took 1.5 task times. Task durations had intercepts and a slower first wave that one-wave runs could not separate from θ_0 and θ_1.
  - **The recompute tail.** One-wave stages over a partly evicted cache end with their slowest task, a miss.
  - **Fitting for the median.** Error relative to each observation pulled task and stage fits toward the short values.

  After these fixes, the store was rebuilt from the raw events and refitted (results/fit/20261206-034253):

  | Job | Training MAPE, reference / discovered | Held-out MAPE, reference / discovered | Held-out 90% coverage, reference |
  | --- | --- | --- | --- |
  | Hash aggregation | 3.5% / 1.7% | 17% / 23% | 40% |
  | Hash aggregation, Zipf key | 2.9% / 1.0% | none held out | |
  | Sort-merge join | 2.0% / 2.0% | 7.1% / 6.5% | 100% |
  | K-Means, cache in memory | 3.8% / 4.1% | 2.2% / 2.0% | 100% |
  | K-Means, cache on disk | 3.9% / 4.3% | none held out | |
  | Sort | 1.8% / 1.6% | 6.6% / 7.7% | 83% |

  Held-out ratios under the reference forms are now 0.87–0.98 for Sort, 1.06–1.09 for the join and 0.94–1.00 for K-Means, at generous memory and in both regimes. The aggregation's remaining error is its deepest-spill runs (ρ ≈ 3), overpredicted by 25–41% although predicted spill bytes are only 5–48% high. Its spill cost θ_4 is fitted from runs at 2.8 GB, where spill landed in the page cache. Discovery on the refitted store selected:
  - **Spill:** a step, S/V = c (a constant share of the shuffle volume once a stage spills), in every bootstrap resample. It was admissible only after the boundary requirement was dropped (see Symbolic regression for the regime functions).
  - **GC:** forms in the heap ratio alone, with no ρ term, retained as two forms with the top one winning 67% of resamples (16% in the first fit). The seed form was rejected because one aggregation stage's GC fell as ρ rose.
  - **Coordination and remote shuffle:** the reference forms, because no job had runs on more than one machine count (see the driver-host failure above). The first fit, before that rule, dropped both.
  - **Stage runtime:** the reference form with and without the per-task term for shuffle-map stages, which is unstable (the top form won 14% of resamples); the reference form by fallback for the other operator types. A first discovery run on the refitted store dropped the warm-up term from shuffle-map stages and overpredicted multi-wave held-out runs by 10–15%; warm-up is now kept out of stage-level selection (see Term libraries).
  - **W and V:** the reference forms, by fallback for most operator types (fewer than 3 jobs each).
- **Two machines (lease fa881f35, December 2026).** 48 runs of K-Means, Sort, the aggregation and the join, all successful, in 48 minutes for 1.59 SU:
  - training: generous runs at 2%, 4% and 8% on one and two machines, and runs at ρ = 1.5 and 3 (by f_spark) on two machines at 4%
  - held out: generous runs at 16% on each machine count, and the ρ = 1.5 and 3 runs at 16% on two machines

  A gate run went first: Sort at 4% on two machines, which had 4 executors on each host and read 2.1 GiB of shuffle data remotely. Every later two-machine run also used both hosts, and no executor was lost. The listener recorded task launch and finish times, so these runs' slot waits are measured. The 16% runs on two machines are the scale test of the memory-ratio idea that lease 2 could not run.

  Fitted with the two earlier leases' runs (159 runs, 122 for training; results/fit/20261206-194431), held-out MAPE under the reference forms is 2.5% for the join, 7.2% for K-Means, 8.8% for Sort and 12.7% for the aggregation; training MAPE is 2–5% for every job. The discovered forms are within 1.5 points, except the aggregation's held-out error (16%). On the new 16% held-out runs, predicted over observed is:

  | Job | One machine, generous | Two machines, generous and ρ = 1.5, 3 |
  | --- | --- | --- |
  | Sort-merge join | 0.98 | 1.00–1.04 |
  | Hash aggregation | 0.94 | 0.94–1.14 |
  | K-Means | 0.95 | 0.86–0.92 |
  | Sort | 0.91 | 0.85–0.91 |

  So the memory-ratio idea holds on two machines for spill: the join and the aggregation at ρ = 1.5 and 3 are predicted as well as at generous memory. Sort is 9% low at 16% even on one machine, a size trend left after the first-fit fixes, and two machines add a few points. K-Means is 8–14% low on two machines in both regimes, which points at a term in m (coordination or remote reads of cached data) rather than at the memory regime.
  - **Discovery** kept the reference coordination and remote-shuffle forms by the three-machine-count rule. A first run under a two-count rule dropped both, which took Sort's two-machine held-out runs to 0.78–0.81.
  - **Spill selection became unstable** with the two-machine runs: the top form, a decaying function of ρ, won 25% of resamples (the step won all of them before).
  - **GC:** heap-only forms, as before; the top one won 62% of resamples.
  - **Stage types (refit after the fix, results/fit/20261206-212931).** SQL stages had all been typed shuffle-map stages (see Unit of discovery). With them typed, the units change:
    - The aggregation unit (both aggregations and both K-Means jobs, 600 stage instances) is now selected. Its forms are the ones the pooled shuffle-map unit had: no per-task term in stage runtime, and no skew term in W.
    - Join, sort and shuffle-map fall back to the reference form, with fewer than 3 jobs each. TPC-DS query 25 and PageRank add join and aggregation stages.

    The reference fits are unchanged. Held-out MAPE under the discovered forms went from 5.0% to 2.2% for the join and from 8.3% to 9.7% for Sort; K-Means and the aggregation are unchanged.
- **SU rates.** Planning assumes 1 SU per node-hour for CPU nodes and 2 SU per node-hour for GPU nodes, confirmed per lease. Examples: 8 CPU nodes for 24 hours cost 192 SU; 4 GPU nodes for 24 hours cost 192 SU; 8 GPU nodes for a full 7-day lease cost 2,688 SU, more than twice this work's 1,250 SU share (see Budget plan).
- **Lease length.** Leases last a few hours to a day at most (see Budget plan); the 7-day maximum is out of reach of the budget. The scheduler caps a planned lease at 7 days and splits longer plans into consecutive leases.
- **Node types unknown in advance.** The scheduler reads available node types at lease time. On first use of a type, a short calibration run measures memory, disk and network bandwidth and fills that type's physical quantities (c_h, R_h, B_disk, B_net).

**Deferred to implementation:**

- Unified memory: Spark lets execution memory evict cached storage, so a_k · W_k + C overstates pressure. Start with the sum; refine if residuals show bias.
- Experiment design: linearize the model at the prior for D-optimal selection; estimate Phase C information gain from posterior samples.
- GPU details: FLOPs per sample from PyTorch's flop counter; z for ZeRO stages 1–2.
- Overlap ω: the reference form fits one ω per job, but on 4× V100 it was 0.39 at 2 GPUs and 0.50 at 4. Both versions are in the T_step library, so selection across the 4 GPU models decides between them.
- Term libraries: finalize the candidate lists above once the first profiling data shows which terms are identifiable at all. Adding a term needs a stated mechanism.
- Memory-sweep ground truth: one target configuration per job, about 5 runs bisecting toward the knee (see Budget plan). Sweep f_spark as well as M_e: the deployment question is still the smallest M_e, but the knee in M_e mixes the pool with user memory.
- Peak memory, after the December 2026 changes: identical configurations still differ by 25–38% in held-out peaks at 16% of s_target (11% log SD over 14 training pairs), about twice the training runs' spread, so the 15% target sits near the noise floor. Training runs do not show the spread growing with input, so σ_M does not grow with it; Phase B's larger runs and the evaluation replicates will show whether it should. The smoke runs on 8 machines mix the machine count with the idle full-GC probes (`MaxHeapFreeRatio=100`), so whether either lowers peaks is open until Phase B, which runs both on 2, 4 and 8 machines. The 0.5% K-Means run is 40% high; very short runs may not give G1 time to grow the heap. Concurrency a_k assumes tasks spread evenly over executors and counts stages one at a time, so stages running side by side are undercounted.
- Slot waits before December 2026: the listener now records task launch and finish times, and ingest measures each stage's wait for earlier stages' slots from them. Events from the first two leases have no launch times, so their waits are still inferred from busy slot-time spread evenly over the earlier stage's window. Compare the two on the next two-machine lease.
- Warm-up order: the first-wave warm-up belongs to whichever sibling runs first, which varies between runs of one join, so the per-stage θ_w averages it. A job-level warm-up paid by the first stage to run may fit better once more SQL jobs are profiled.
- Recompute at scale, beyond these jobs: the recompute tail and the mean-unbiased task fit took K-Means' held-out recompute runs (8–16% of s_target) from 0.52–0.64× to 0.94–1.00×. Logistic regression cannot check it: MLlib caches its blocks at MEMORY_AND_DISK whatever the job asks, so evicted blocks are reread from disk, not recomputed. PageRank with `--storage MEMORY_ONLY` recomputes its links; run a few such runs before milestone 3 evaluates regime extrapolation.

## Implementation plan

The system is a Python package with a Scala Spark listener; each module maps to one section above.

**Stack:** Python 3.11; Spark 3.5 (standalone cluster manager, AQE off); NumPy, SciPy (nnls, least_squares); JAX + NumPyro for joint and Bayesian fits; SymPy for regime expressions; PySR 2 for symbolic regression, as the optional `symbolic` extra (it downloads a Julia runtime on first import); LightGBM for residuals; causal-learn for constrained PC; pandas + PyArrow for storage. Listener in Scala, emitting JSON lines per stage.

```
tcpp/
  collect/
    listener/            # Scala SparkListener: stage + executor metrics -> JSONL
    signatures.py        # stage signature hashing, iteration index
    data_profile.py      # sample-based d features (HLL, skew)
    gpu_metrics.py       # DCGM sampling, PyTorch memory and step hooks
    store.py             # runs / stages Parquet tables
    spec.py              # job specification YAML schema and validation
  graph/
    skeleton.py          # tiers, required and forbidden edges
    discovery.py         # residualize, PC with background knowledge, stability selection
  forms/
    optypes.py           # operator-type rules from stage signatures and GPU phases
    library.py           # candidate terms per node, with mechanism and anchor flags
    catalog.py           # the selected forms per unit, shared by fitters and forward pass
    expression.py        # regime expressions: parsing, numpy/JAX evaluation, admissibility
    select.py            # subset enumeration, forward-chaining scores, stability, fallback
    symbolic.py          # PySR runs for regime functions, candidate checks and selection
    gpu.py               # step-time and activation selection, stacked GPU fits
    stacking.py          # stacking weights over retained forms, mixed draws
    rediscover.py        # rediscovery check
  mechanisms/
    tier1.py             # volume power laws, task counts
    tier2.py             # working set, pressure, spill, GC
    tier3.py             # stage runtime NNLS, critical path, memory outcomes
    gpu.py               # GPU working set, OOM risk, step time, RAPIDS terms
    residual.py          # monotone GBM with support check
  fit/
    modular.py           # topological per-node fitting
    joint.py             # JAX end-to-end refinement
    bayes.py             # NumPyro hierarchical model
  design/
    profiling.py         # phases A, B, C; D-optimal selection; cost weighting
    packing.py           # lease sizing, strip packing, SU budget tracking
    chameleon.py         # lease create/release, partition setup (python-chi)
  query/
    forward.py           # Monte Carlo forward pass
    queries.py           # M_req bisection, deadline search, effect, decomposition
    guards.py            # extrapolation flags
  eval/
    harness.py           # splits, baselines, metrics
    bellamy.py           # Bellamy, reimplemented in JAX
    dnnperf.py           # DNNPerf's graph network, reimplemented in JAX
    dnnperf_graph.py     # training-step operator graphs traced from PyTorch
    gpumemnet.py         # GPUMemNet's estimator, ported to JAX and retrained on its data
    trappm.py            # TraPPM: ONNX graphs, its autoencoder, its regressor retrained
```

**Core forward pass (pseudocode):**

```python
def forward(job, x, params, eta_run):
    # params[k] carries the form drawn for each node of stage k;
    # the mechanism functions dispatch on it.
    out = {}
    for k in job.stages_topological():
        V_in, V_sh = tier1.volumes(k, x.s, x.d, x.p, params[k])
        n = tier1.tasks(k, V_in, x)
        W = tier2.working_set(V_in, n, x.d.skew, params[k])
        C = tier2.cache_per_executor(job, x, params)
        a = min(x.c_e, ceil(n / (x.m * x.e)))  # tasks at once per executor
        rho = (a * W + C) / x.U_e
        S = params[k].lam * V_sh * tier2.h(rho, params.tau)
        g = tier2.gc_fraction(rho, x.M_e, params[k])
        T = tier3.stage_runtime(V_in, V_sh, S, g, n, x, params[k]) * exp(eta_run)
        out[k] = dict(V_in=V_in, V_sh=V_sh, n=n, a=a, W=W, rho=rho, S=S, g=g, T=T)
    T_job = params.theta_drv + job.makespan(lambda k: out[k]["T"], lambda k: out[k]["busy"])
    evicted = job.cached * max(0, 1 - x.U_e / C)
    garbage = (params.M_garbage * (x.s / (x.m * x.e) / GiB) ** params.beta_garbage
               * (1 + params.gamma_garbage * evicted) * largest_executor(x.m * x.e))
    live = min(x.M_e, max(o["a"] * o["W"] for o in out.values()) + C)
    M_peak = min(x.M_e + params.M_cap_offset, params.M_base + garbage + live)
    return T_job, M_peak, out
```

**Build order (suggested milestones):**

1. Listener, signatures and storage; collect profiling data for 5 benchmark jobs.
2. NumPyro fit of Tiers 1–3 with task-level likelihoods and hierarchical priors, first with reference forms, then with library selection for V_k, W_k and T_k; no graph discovery or residuals. Compare reference forms, selected forms and Ernest on runtime.
3. Memory regime: Phase A step 2 runs, symbolic regression for spill, GC and recompute, M_req query.
4. Uncertainty: stacking over retained forms; check interval calibration on held-out runs.
5. Machine-type factor and refinement of the cross-job priors.
6. Constrained graph discovery and residual learners, once 30+ jobs are collected; rerun form discovery on the larger pool.

GPU milestones follow: PyTorch DDP and FSDP training first (milestone 7), including library selection for T_step and A_k across the 4 models, then the Spark RAPIDS extension on NDS (milestone 8).

Form discovery runs on data that profiling already collects, so it adds compute time but no SU.

## Evaluation plan

The central claim to test is that TCPP extrapolates better than correlational models, to larger inputs, new memory regimes and new machine types, while matching them in interpolation.

**Workloads:** Spark MLlib (K-Means, logistic regression, GBT), SQL (TPC-DS queries), graph (PageRank), Sort and Grep. GPU (v1): step-limited PyTorch DDP and FSDP training of the smaller MLPerf Training reference models (RetinaNet, DLRMv2, RGAT, on subsampled or synthetic data) plus TorchBench or Hugging Face models such as ResNet-50, BERT-base and a GPT-2-size model. Extension: Spark RAPIDS on NDS, the TPC-DS-derived benchmark in NVIDIA's spark-rapids-benchmarks repository, across several scale factors. Collect a new dataset with resource metrics, since public runtime datasets (C3O, Bell) lack them. Enel's experiment repository is a starting point for the listener.

**v1 Spark jobs (`jobs/`).** The five of the Budget plan. Every input is Parquet part files, written identically on each node by a deterministic generator. Except for TPC-DS, a run at input fraction f reads the first f × 400 parts, so each fraction is a sample of the full-size input.

| Job | Family | Input | Repeated stages | Cache |
| --- | --- | --- | --- | --- |
| K-Means | 1 | Uniform points, 32 features | max_iter (10) iterations | Features, MEMORY_ONLY: evicted partitions are recomputed |
| Logistic regression | 1 | The same points, labeled with one of 10 bands of a feature mean | 12–14 loss evaluations for 10 L-BFGS iterations | MLlib's own blocks, MEMORY_AND_DISK: evicted blocks are reread from disk |
| TPC-DS query 25 | 2 | dsdgen's tables at scale factor f × S, one dataset per scale factor, for an s_target at scale factor S | None | None |
| PageRank | 2 | R-MAT edges with Graph500's parameters over 2^26 vertices | iterations (10) | Weighted links and each iteration's ranks, MEMORY_AND_DISK |
| Sort | 4 | The points | None | None |

- **Logistic regression is multinomial.** Spark's L-BFGS stops once the gradient is below 1e-8, even with tol = 0. A binary label over these features converged in 9–10 iterations, a count that changed with input size. 10 classes had not converged after 100 iterations.
- **TPC-DS scales by scale factor, not by a prefix of pieces.** A first version took the first f × 400 pieces of one large dataset, as for the points. It failed on two counts:
  - dsdgen writes catalog_sales in date order, so its first pieces are its first weeks. Every TPC-DS query filters on dates, so date-filtered queries read nothing at small fractions: query 40 was empty below 4% of SF 7.
  - Two independently sampled fact tables, joined on customer and item, match in proportion to f². Query 25's three-fact join matched 0–5 rows at 1–8%.

  dsdgen writes whole scale factors only (it writes nothing for SF 0.5), so f × S must be a whole number. Phase A therefore runs at SF 1, 2 and 4 for TPC-DS, and S must be at least 100 for 1% to be a fraction. Each node holds every scale factor a lease runs, about 1.7 S in all for fractions 1–100%. One SF unit of query 25's tables is about 330 MB of Parquet.
- **Broadcast joins and runtime bloom filters are disabled** in the query, PageRank and the self-join, so the plan is the same at every input size. Spark 3.5 adds a bloom filter only when the scan it filters exceeds 10 GB. On the December 2026 smoke lease, query 25 at 100% on 8 machines got one on store_sales and 18 stages none of the 8% and 25% runs had. The model predicts every stage of a job for every run, so that run was predicted under both plans at once, at twice its time. The 3 other SQL-planned jobs had one stage set at every size. `experiments/fit_store.py` warns when a job's runs ran different stage sets.
- **Query 25** joins store sales, their returns and later catalog purchases, with five dimension tables; its text is dsqgen's with the qualification values (year 2000). Query 72, the usual join-heavy pick, would reshuffle its exploded inventory join about nine times without broadcasts. Query 25's three-fact join is selective: the kit's SF 1 answer set has a few rows. On the local cluster at SF 1–4, its plan had the same 22 stages at every scale factor. Its fact-table stages grew with SF; its last six stages read under 2 KB, so their time is per-stage overhead.
- **PageRank's ranks grow more slowly than its edges.** A sample of edges reaches a growing share of the vertices: 8× the edges gave 2.3× the ranked vertices on the local cluster. So its shuffle volume is not linear in input, the case family 2 is for.

The hash aggregations and the self-join of leases 2 and 3 remain in `jobs/` as development jobs.

**Workload priorities.** The largest accuracy gains are expected where runtime or memory changes abruptly with scale; smooth scalers are already handled well by Ernest-style models. Gains should appear mainly in extrapolation, not interpolation. These are hypotheses for the evaluation to test.

| Priority | Family | Examples | Why baselines struggle | Model features that target it | Expected gain |
| --- | --- | --- | --- | --- | --- |
| 1 | Iterative ML with in-memory caching | K-Means, logistic regression / SGD, GBT, ALS | Memory cliff: once cached data no longer fits, every iteration recomputes or rereads it. Maros et al. measured Ernest errors of 126.7–187.0% on K-Means; Bellamy's largest gains were on K-Means and SGD | Memory pressure ρ, spill and recompute threshold h(ρ), memory-shrink profiling runs | Largest |
| 2 | Shuffle-heavy SQL and graph | Join- and aggregation-heavy TPC-DS queries, PageRank | Shuffle volume grows non-linearly and depends on data characteristics (e.g., unique pages in PageRank); spill begins at larger inputs | Stage-level volume laws, distinct-key and skew features, spill function | Large, mainly when extrapolating to larger inputs |
| 3 | Multi-node GPU training near its memory limit | FSDP and DDP training spanning 2+ machines, batch sizes near the limit | Step time breaks when communication moves from NVLink or PCIe to the network; jobs fail past the GPU memory limit; GPU baselines model a single GPU only | Interconnect switch in the step-time equation, out-of-memory model, largest-feasible-batch query | Moderate to large, on multi-node scaling and batch-limit queries |
| 4 | Simple, regular jobs (controls) | Sort, Grep, map-only jobs, scan-dominated queries | Little: they scale predictably (Ernest error 1.5–1.7% on TPC-DS Query 26; 5.82% on Sort in C3O's evaluation) | None specific | Little or none; included to show no added error or profiling cost |

Implications for the evaluation design:

- Weight the workload mix toward families 1–3; choose join- and aggregation-heavy SQL queries rather than scan-dominated ones.
- Make test runs cross the regime boundaries: datasets that stop fitting in memory, shuffles that start spilling, training that spans more than one machine.
- Report every metric per family as well as overall; the regime-extrapolation split is where families 1 and 2 should show their gains most clearly.

**Splits (each tests one claim):**

| Split | Train on | Test on |
| --- | --- | --- |
| Interpolation | Profiling grid | Held-out grid points |
| Size extrapolation | Inputs up to 8% of s_target | 2×, 5×, 10× the largest training input, up to full size |
| Regime extrapolation | Runs with ρ < 1 only, plus Phase A step 2 | Runs with ρ > 1 at large input |
| Machine-type transfer | All jobs on types A, B; profiled job on A | Same job on type C |
| Cold start | Other jobs only | New job with 0, 2, 4, 8 runs |

Form discovery is part of training in every split: it is rerun per split on that split's training runs. In the cold-start and machine-type transfer splits it also excludes the test job, so the forms are tested on a job they were not selected on.

**Baselines:** Ernest (NNLS), Bell, C3O's GBM and optimistic models, Bellamy for runtime; Ruya-style memory model and a peak-memory regression (KS+ style) for memory; DNNPerf, TraPPM and GPUMemNet for per-GPU memory and step time, using their public datasets (TraPPM, GPUMemNet) plus our runs; Ernest-style NNLS on GPU count as the multi-GPU scaling baseline, since the GPU baselines predict single-GPU behavior only; for the RAPIDS extension, NVIDIA's QualX model as an industry reference (it is trained on NDS, so NDS results favor it); a black-box multi-output GBM on Tier 0 features as the correlational control.

- **What the baselines see.** Ernest and Bell take input size and machine count, as published, fitted per job. The black-box GBM, C3O and the generic-functions ablation take every Tier 0 column of the runs table: the memory settings (M_e and f_spark), shuffle partitions, file sizes, machine specs, interference load, job parameters and data characteristics. For C3O, these are the execution context besides the scale-out. Without f_spark, which Phase A step 2 shrinks, runs of equal size, machines and M_e differed in runtime by up to 2×, and the black box's interpolation MAPE on leases 2 and 3 was 6–17% per job instead of 5–12%. The black box fits the log of runtime; C3O's models fit runtime itself.
- **Data characteristics.** Each run records its dataset's name and the generator's fixed settings as d_* columns: the points' feature columns, record bytes, key domain and Zipf exponent; the graph's vertex count, record bytes and R-MAT probabilities; and the tables and fact tables a TPC-DS query reads. Counts that grow with input (rows, edges, scale factor) are left out, because s carries them. The settings are constant within a job, so the TCPP's fit, which uses the d_* columns that vary, ignores them. They describe runs across jobs for C3O, Bellamy and the cold-start split.
- **External sources** (checked December 2026; `experiments/external.py` fetches the usable ones, pinned by commit and SHA-256, to results/external):

  | Baseline | Code | Data | Usable here |
  | --- | --- | --- | --- |
  | C3O | dos-group/c3o, no license | 4,650 Spark 2.4 runs on Amazon EMR (930 configurations × 5) of Grep, K-Means, PageRank, SGD and Sort, 3 machine types, 2–12 nodes | Data as historical runs (`c3o_runs`); the code read, not copied |
  | Bellamy | dos-group/bellamy-runtime-prediction, GPL-3.0, PyTorch 1.8 and PyTorch Geometric 1.7 | Pretrains on C3O's runs; also Bell's (Grep, PageRank, SGD against node count) | Reimplemented in JAX (`tcpp/eval/bellamy.py`), pretraining on C3O's runs and ours |
  | TraPPM | karthickai/trappm, MIT, archived | The training data link is dead (HTTP 404); weights pretrained on A100 runs of torchvision and timm vision models | Ported to JAX (`tcpp/eval/trappm.py`). Its graph autoencoder is reused; its regressor, which takes no hardware feature, is retrained on our runs |
  | GPUMemNet | itu-rad/GPUMemNet, Apache-2.0 | 3,000 MLP, 9,000 CNN and 5,011 Transformer configurations on one A100 (40 GB), with peak memory and OOM status (also on Hugging Face, CC-BY-4.0) | Ported to JAX (`tcpp/eval/gpumemnet.py`) and retrained on its data; GPT-2's Conv1D layers count as Linear, as its test pipeline does |
  | DNNPerf | Not released | Not released (TensorFlow 1.13 on P40, PyTorch 1.5.1 on P100) | Reimplemented in JAX from the paper (`tcpp/eval/dnnperf.py`), on graphs traced from our runs' models; trains on our runs alone |

- **C3O is ported from its code** (dos-group/c3o at 4ee5a4b, `harness.C3O`). It fits one predictor per job on the median runtime of each repeated configuration, with the scale-out first and then the context, data size first. It has four models:
  - scikit-learn's GBM (learning rate 0.1, 1,000 trees) on standardized features;
  - Ernest on scale-out and data size;
  - a basic optimistic model: a cubic speedup curve in scale-out, fitted on the largest group of runs that differ only in scale-out and flat beyond the largest, times a linear model of the runtime projected to the smallest scale-out;
  - the same with GBM parts (50 trees at 0.5 for the speedup, 300 at 0.05 for the rest).

  Per job it keeps the model with the lowest leave-one-out mean absolute error. A job with no training runs gets no prediction, and a baseline without a finite MAPE is left out of the frozen comparisons. `C3OGbm` and `C3OOptimistic` are its GBM and GBM-optimistic models alone. The port was run beside C3O's own modules on C3O's K-Means runs, in C3O's own setup (r4.2xlarge, more than 2 nodes, the median of each configuration's repeats: 128 configurations for training, 12 held out). Ernest and both optimistic models gave identical predictions, and the selector chose the same model with the same predictions on 20 and 30 configurations. The GBM differed by at most 0.5%, because C3O fixes no random seed and its own predictions change between runs (0.08% and 0.47% on two runs of the same port). The first comparison found one mismatch: of equally large groups, C3O fits the speedup curve on the last (`sorted(groups, key=len)[-1]`) and the port had taken the first, which moved the optimistic models' predictions by up to 12%. On leases 2 and 3 it picked Ernest for the join and Sort, matching Ernest's held-out MAPE (2.1% and 5.5%), and a GBM or optimistic model for K-Means and the aggregations, which do worse at the held-out runs' larger inputs (50% and 23%, against Ernest's 32% and 11%).
- **Bellamy is reimplemented in JAX** from its paper and code (`tcpp/eval/bellamy.py`; no code copied, since the original is GPL-3.0). A run's context is eight properties:
  - essential: machine type, job arguments, data size, data characteristics, environment;
  - optional: job type, cluster memory, cluster slots.

  Each becomes 40 values: numbers as 39 bits, text as hashed character 1–3-grams after Bellamy's character filter. A shared autoencoder (40 → 8 → 4) compresses each property; the runtime is a SELU network over the scale-out features (1/m, log m, m, min-max scaled), the essential codes and the mean optional code.
  - **Pretraining**, per algorithm, uses every run of it, the target job's training runs included. It minimizes Smooth L1 on runtime plus the reconstruction errors, on targets jittered as |y + N(0, 0.25)|, and keeps the best epoch of the best of 12 trials over dropout, learning rate and weight decay.
  - **Fine-tuning** retrains the final layer, with Ignite's cyclical learning rate, on the training runs whose context matches the test run's exactly; they differ only in scale-out. It stops once the training error is under 5 s, or after 1,000 epochs without improvement. Without matching runs, the pretrained model answers.

  Our runs' job arguments are the job id and its parameters, their data characteristics the dataset and its d_* settings, and their environment carries M_e and f_spark. C3O's runs get the properties Bellamy gave them, and C3O's SGD stands in for logistic regression. Two parts are approximated: the search is 12 configurations drawn at random from Bellamy's grid under synchronous successive halving at its rungs (1,000 and 2,000 epochs), where Bellamy ran Optuna's TPE sampler under Ray Tune's asynchronous scheduler; and its validation split is unstratified when a context has a single run, which scikit-learn's stratified split refuses. `harness.all_baselines(corpus)` adds it to the default baselines; `evaluate` leaves it out unless given, because pretraining takes minutes per algorithm.

  On leases 2 and 3, at its published settings, it fit in 1.8 minutes on our runs alone. With C3O's runs it took 27 minutes, before it was changed to pretrain only the algorithms with training runs. On the held-out runs it missed by 30% (aggregation), 50% (join), 52–58% (K-Means) and 63% (Sort). Those runs are at larger inputs than any training run, so their contexts are new, and the pretrained model answers: data size is one binary-encoded property among eight, and nothing in the network extrapolates in it. C3O's runs moved only K-Means, from 58% to 52%. On an interpolation split of the training runs (a random quarter held out), it missed K-Means by 6.1% (Ernest 22.6%, C3O 9.4%), K-Means with disk caching by 6.6%, the aggregations by 5.6–8.5%, Sort by 23% and the join by 38% (Ernest and C3O 1.3–1.6% on both). Only 3 of the 29 test contexts had training runs to fine-tune on, because each run's memory settings are part of its environment and most Phase A step 2 runs have their own.
- **DNNPerf is reimplemented in JAX** from its paper (Gao et al., ICSE-SEIP 2023; `tcpp/eval/dnnperf.py`), since neither its code nor its data was released. It reads a training step's operator graph, which `tcpp/eval/dnnperf_graph.py` traces at PyTorch's aten level, the counterpart of the TensorFlow graph operators the paper parsed.
  - **Tracing.** One step (forward, `backward()`, `optimizer.step()`) runs under a dispatch mode on fake tensors, so nothing is allocated and no GPU is needed, and a run's graph rebuilds from its ModelSpec at any batch size. A first, untraced step creates the optimizer's state. Graphs are cached in results/graphs by model, batch size, precision, device and PyTorch version.
  - **Features** (the paper's Tables I and II). Nodes: operator type; hyperparameters, one slot per operator argument seen in training; input, output, weight and weight-gradient bytes; FLOPs (PyTorch's flop-counter formulas, else one per output element); the device's peak FLOPS and memory. Edges: forward or backward, the tensor's bytes and the device's memory bandwidth. All are min-max scaled over the training graphs.
  - **Network.** The paper's Attention-based Node-Edge Encoder, a sum readout and a perceptron (512, 128 and 16 units). The settings are those of the paper's PyTorch variant: batch normalization before the perceptron, 2 rounds, Adam at 0.001, batches of 64, 200 epochs, and mean squared error in milliseconds and gigabytes. There is one model per outcome, step time and peak GPU memory (`harness.gpu_baselines`).
  - **Approximations.** The perceptron's activation is unstated (LeakyReLU is used, as in the encoder). Temporary tensors (cuDNN workspaces) are invisible above the backend, so that feature is left out. A node's update sums its in-edges' messages as the paper writes it, so a node without in-edges passes nothing on after the first round.
  - **Where to trace.** Graphs depend on the device and the PyTorch version: attention kernels and multi-tensor optimizer updates differ on CUDA, and so do autocast's casts. A run's graph is best traced on the GPU node that ran it; CPU tracing offline approximates mixed-precision runs. RetinaNet's loss matches anchors to boxes by value, which fake tensors cannot trace, so its graph comes from one real step on the GPU node that runs it (`DATA_DEPENDENT` sources trace that way); a full step at its batch of 32 does not fit a CPU host. Real-tensor tracing forgets a tensor when it is freed, so a reused address cannot name a stale operator, and credits a parameter's gradient through the detached alias autograd stores it as.
  - **One GPU.** DNNPerf models a single GPU. It trains on single-GPU runs that finished (an out-of-memory run's G_peak is only a lower bound), and predicts a multi-GPU run as one GPU at the same per-GPU batch; `ErnestGpu` is the multi-GPU baseline.

  The paper reports 7.4% error on step time and 13.7% on memory for TensorFlow, and 18.5% and 14.6% for its PyTorch variant on a P100. Here it has only been checked on traced transformer graphs (60 configurations of 659–3,659 operators) with synthetic outcomes: it learned them, and each outcome took about 3 minutes and 5.3 GB of memory on CPU. No GPU runs have been measured yet.
- **GPUMemNet is ported to JAX** from its code (itu-rad/GPUMemNet at 1029288, Apache-2.0; `tcpp/eval/gpumemnet.py`) and retrained on its public datasets, which `experiments/external.py` fetches. It classifies peak GPU memory into bins (8 GB for CNNs and transformers, 1 GB for MLPs, runs that ran out of memory in the top bin) with its MLP-based estimator: an ensemble of 13–16 small MLPs (8 and 4 units per layer, batch normalization, ReLU) whose logits are averaged. It trains with cross-entropy and Adam at 0.001 in batches of 128 for up to 600 epochs, stopping after 30 without a lower validation loss, on unscaled features, with its loaders' 70/20/10 split.
  - **Features.** Per family, layer counts, total activations, activations × batch size, parameters, batch size and (CNNs, MLPs) the activation function. For our runs they come from the run's model on the meta device, as its data cleaners computed them from model summaries. Those differ from its own real-model pipeline in places: a CNN's depth counts activation layers, the attention's output projection also counts as a Linear, and parameters leave out nn.MultiheadAttention's, which the summaries missed. Followed this way, our features match all 191 of 200 sampled transformer rows that finished; the other 9 ran out of memory, and their rows record 0 parameters. torchvision and timm models use the CNN estimator and Hugging Face models the transformer one, with GPT-2's Conv1D counted as Linear, as its pipeline does.
  - **Retrained accuracy** on its test split, over 3 seeds: 0.98 (MLP), 0.84–0.85 (CNN) and 0.85 (transformer), against the 0.97–0.98, 0.78–0.82 and 0.84–0.87 its repository reports. Its reported numbers are 3-fold, but its script trains one model across the folds, so later folds test on rows an earlier fold trained on. 99% of test predictions are within one bin, and 8% are below the true bin. Training takes 20–40 seconds per family.
  - **Scoring.** A bin is reported as its midpoint (the top bin's, 45,000 MiB, means out of memory on the A100), so it can be scored like the other memory baselines, and `bin_of` gives a measured peak's bin for accuracy. It trains on its own generated models only, on an A100, and sees no precision, optimizer or GPU features. Its transformer-based estimator is not ported.
- **TraPPM is ported to JAX** from its code (karthickai/trappm at ef155de, MIT; `tcpp/eval/trappm.py`). A model is its inference graph, exported to ONNX at the run's batch size as TraPPM exported it (PyTorch's TorchScript exporter, weights left out) and profiled by onnx-tool 0.6.4, the version TraPPM vendors, unchanged apart from returning the profile. Each operator has 113 features: its type one-hot over 98 ONNX types, its first input's and output's shapes, and onnx-tool's MACs, parameters and memory. Six graph values (batch size, node and edge counts, total MACs, parameters and memory) are standardized within the graph.
  - **Semi-supervised.** A graph autoencoder (4 SAGEConv layers with batch normalization) was trained without labels on model graphs, which were not released. It depends on graphs only, not on a GPU, so its released weights are loaded. A regressor (2 normalized SAGEConv layers summed over nodes, joined with the autoencoder's summed embedding and the graph values, then 2 dense layers and a -log(sigmoid) output) is trained per outcome on our single-GPU runs as TraPPM trains it: mean squared error on milliseconds or MiB, Adam at 0.001, one graph per step, 100 epochs, keeping the epoch with the lowest training loss. Its released regressors were trained on A100 runs and take no hardware feature, so they predict an A100.
  - **Port check.** TraPPM's example graph (ResNet-101 at batch 32, exported with PyTorch 2.0) gives 6,633.54 MiB and 58.52 ms through the port with its released autoencoder and fold-1 regressors, the numbers its own report shows (`examples/resnet101_32.svg`).
  - **Export artifacts.** The exporter replaces weights that are identical at initialization (zero biases after folding batch normalization, zero-initialized layers) with Identity nodes, so their number depends on the model's initialization. torchvision's ResNet-101 exported with PyTorch 2.14 has 98 such nodes where TraPPM's timm export has 127, and nothing else differs (MACs equal, memory within 0.6%). Yet its A100 regressors predict 13% more memory and 37% more step time for it. Graphs for training and test are exported the same way here, so the retrained regressor is not affected; the released regressors are kept only for the port check.
  - **Scope.** The graph is the model's inference graph: no optimizer, precision or device. Exporting runs the forward pass on CPU at the run's batch size; 30 graphs of 6 torchvision models at batch sizes 4–64 took 58 seconds, and graphs are cached in results/graphs/trappm. A multi-GPU run is predicted as one GPU at its per-GPU batch. Trained on 22 of those graphs (33–617 operators) with synthetic outcomes, it missed the other 8 by 13% (step time) and 23% (memory), in about 30 seconds per outcome.
- **Real models for the GPU baselines.** The `gpu` extra holds what building the four models needs: torchvision (ResNet-50, RetinaNet), transformers (BERT, GPT-2), onnx and onnx-tool. A Hugging Face model is built from the hub's config.json at the run's pinned revision (or offline, from a ModelSpec config with `model_type` and `architectures`), with its output layer tied to the input embedding as in training. All three baselines compute features for the four models, checked against the models' known sizes:

  | Model (batch) | DNNPerf: operators, FLOPs per step, gradient bytes | GPUMemNet: estimator, parameters | TraPPM: ONNX nodes, MACs |
  | --- | --- | --- | --- |
  | ResNet-50 (32) | 1,277; 7.8e11; 102 MB (25.6M parameters) | CNN; 25,557,032 | 169; 1.3e11 |
  | BERT-base, 512 tokens (8) | 4,337; 2.9e12; 438 MB (109.5M) | transformer; 133.0M | 952; 5.0e11 |
  | GPT-2, 1,024 tokens (8) | 3,582; 7.0e12; 498 MB (124.4M) | transformer; 163.0M | 1,079; 1.6e12 |
  | RetinaNet, 800 × 800 (8) | traced on the GPU node; at 256 × 256, batch 2: 2,340 operators, 147 MB (36.8M trainable) | CNN; 78.3M | 8,165; 1.6e12 |

  - GPUMemNet counts parameters per layer, as the model summaries behind its data did, so the tied output layer counts the embedding again. Its layer counts are BERT's 74 Linear, 26 LayerNorm and 37 Dropout layers and GPT-2's 49 Linear (Conv1D), 25 LayerNorm and 37 Dropout.
  - TraPPM's export needed four changes for transformers, none for ResNet-50:
    - opset 14, PyTorch 2.0's default, which TraPPM's graphs had;
    - the logits alone, with the key-value cache off, since GPT-2's cache object cannot be traced;
    - an attention mask of ones, as for inference, since without one transformers looks for packed sequences with torch.diff, which opset 14 cannot export;
    - transformers' eager attention (explicit matrix products, like the timm vision transformers TraPPM was trained on), since onnx-tool 0.6.4 infers a wrong shape for the Where that scaled-dot-product attention exports to.

    TraPPM's converter takes the batch size from the first node with a nonzero first input dimension. That is the input convolution in its vision graphs but a mask operation (giving 1) in transformers, so graphs we export record the batch they were exported at. With these changes, 2 of BERT's 952 nodes (in mask building) fall outside TraPPM's 98 operator types, and none of GPT-2's.
  - **RetinaNet** is MLPerf Training's reference (mlcommons/training at e309244, Apache-2.0, now in retired_benchmarks/retinanet), rebuilt from torchvision's parts (`dnnperf_graph.BUILDERS["mlperf"]`). The reference's ssd/model is a fork of torchvision's RetinaNet with the same ResNeXt50-32x4d backbone (frozen batch normalization; the stem and layer1 frozen, 3 trainable layers), FPN on layers 2–4 with P6 and P7 from P5, 9 anchors per location, heads, matcher, box coder, focal and L1 losses, and initialization. Its preprocessing differs: images are resized to a fixed 800 × 800 and stacked without padding, then made channels-last; the builder does the same. Its settings are train.py's defaults: 264 OpenImages classes, Adam, mixed precision, 32 images per GPU. The model has 37,060,652 parameters, 36,849,004 trainable. Training data are synthetic (uniform images, 8 random boxes each, random labels), so the builder doubles as the training script's data.
    - GPUMemNet reads it as a CNN through its backbone and head, which hold every layer; the detection post-processing has none and cannot run on the meta device. Counting per call, as torchsummary lists layers, the shared head counts once per pyramid level and frozen batch norms' weights and biases count too: 78.3M against 37.1M.
    - TraPPM exports its inference graph, detections included. The non-maximum suppression is scripted when traced, so it exports as an ONNX If that onnx-tool profiles as one node, and the graph does not depend on how many boxes the untrained model detects. Post-processing runs per image, so the graph grows by about 900 nodes an image: exporting at 800 × 800 took 10 seconds at batch 2 (2,773 nodes, 1.8 GB) and 45 seconds at batch 8 (8,165 nodes, 3.4 GB).
- **Within a job, the parameters are fixed** (K-Means' k and iterations, logistic regression's classes). C3O's and Bellamy's reuse of runs across a job's contexts therefore goes untested here; Bellamy's cross-context pretraining needs C3O's public runs.

**Metrics:** MAPE and median APE for T and M_peak; error of M_req against the measured minimum memory without slowdown (found by sweep); 90% interval coverage; profiling cost to reach 15% MAPE; regret of the deadline query (cost of chosen vs best configuration).

**Ablations:**

- No regime model (set h = 0, constant g).
- Generic structural functions (GBM per node) instead of scaling laws.
- Reference forms only (no form discovery).
- Free symbolic regression on every node instead of term libraries.
- Single best form per node instead of stacking.
- Forms selected per workload family instead of per operator type.
- Whole-job instead of per-stage model.
- No tiers (unconstrained discovery).
- No cross-job priors.
- No Phase A step 2 (memory-shrink runs).

**Freeze (2026-12-07).** Discovery thresholds, the test-data rule, the success targets and the baseline set are fixed in `tcpp/eval/frozen.py`, before milestone 1's 8-node data. The plan was to tune the thresholds on milestone 1 data first. Two rules (the machine-count rule and keeping warm-up out of stage-level selection) had already been changed after looking at held-out runs, so the freeze comes now, to stop further tuning against held-out results.

- **Thresholds.** Form selection:
  - at least 3 jobs and 20 stage instances per unit
  - 3 machine counts before terms in m are judged
  - 10% stability over 200 bootstrap resamples
  - at most 5 forms per unit
  - at most 2 coordination terms

  Symbolic regression: complexity at most 15, the operators listed above, admissibility checked up to 10 × the largest observed ρ, at least 2 executor memories for a job to be scored in the GC unit, and candidates equal within 10⁻⁴ on every row counted once (the last two added on 2026-12-07, before any test split was scored; `frozen.CHANGES`). Graph discovery: 30 jobs, α = 0.05, 70% stability over 200 resamples. Also frozen, because targets are measured against them: the M_req tolerance (5% of unlimited-memory runtime), Phase C's ±20% stopping rule and the 10× size guard. A test fails if any live value differs from the frozen one.
- **Baselines** (frozen 2026-12-07, `frozen.BASELINES`). A split's best baseline is whichever of Ernest, Bell, C3O, Bellamy and the black-box GBM has the lowest MAPE over the split: one method for every job, as a practitioner would choose, not the best per job. Each runs as published:
  - Ernest and Bell are fitted to each job's runs alone (`harness.PerJob`). Fitted to several jobs at once, they would average the jobs.
  - C3O makes its own leave-one-out choice among its four models.
  - Bellamy pretrains with C3O's runs.
  - The black-box GBM is the correlational control, not a published method. It is in the set because leaving out the strongest in-distribution model would flatter the TCPP.

  C3O's GBM and optimistic models alone (`frozen.REPORTED_BASELINES`) are scored beside the set but never chosen as the best baseline. Choosing among them by test error is a choice C3O cannot make, and with about 20 test runs per split the lowest of several noisy errors is biased low. The memory baselines (KS+ regression, Ruya, KS+ segments) are reported only, because milestone 3's memory target is absolute. Every setting and seed is frozen (`frozen.BASELINE_SETTINGS`, under the thresholds' drift test), and a test checks the fast baselines' predictions against values recorded at the freeze. `harness.evaluate(final=True)` refuses a baseline set that lacks one of the frozen baselines or configures one differently (`harness.frozen_baselines(c3o_corpus())`).
- **Test data.** Only evaluation runs that start after the freeze are scored as test data; `harness.evaluate(final=True)` refuses any other run. The 37 held-out runs of leases de0a4ca6 and fa881f35 shaped the rule changes above, so they are development data.
- **Changes.** Model code may still change, on evidence from training and development runs only. A threshold change is logged in `frozen.CHANGES` and here, with its reason; a target change in `frozen.TARGET_CHANGES`. On 2026-12-07, before any test split was scored, milestone 4 gained peak-memory interval coverage, judged like runtime's. If it comes after a test split was scored, the scores before and after it are both reported.

**Success targets.** Each is judged once, on test runs, at the end of its milestone. A missed target is reported, not tuned away.

| Milestone | Split | Target |
| --- | --- | --- |
| 2 | NUTS fit | R̂ ≤ 1.01, bulk ESS ≥ 400 and at most 1% divergent draws |
| 2 | Interpolation | Runtime MAPE ≤ 10%, and at most 2 points above the best baseline |
| 2 | Size extrapolation | Runtime MAPE ≤ 20%; at most 0.7 × the best baseline's; no job above 35% |
| 3 | Regime extrapolation | Runtime MAPE ≤ 25%, at most 0.5 × the best baseline's; peak-memory MAPE ≤ 15% |
| 3 | Memory sweep | Median M_req error ≤ 25% against the bisected knee |
| 4 | Every split | 90% interval coverage of runtime, and of peak executor memory, each not rejected by a two-sided binomial test at α = 0.05 (with 40 runs: 80–98%); at least 20 runs |
| 4 | Interpolation | Median 90% interval width ≤ 50% of the median prediction |
| 5 | Machine-type transfer | Runtime MAPE ≤ 20%, with calibration only |
| 6 | Cold start | Runtime MAPE ≤ 30% with 0 runs of the job, ≤ 15% with 4 |
| 7 | GPU, one machine | Step-time MAPE ≤ 10%; peak GPU memory MAPE ≤ 10% |
| 7 | GPU, two machines | Step-time MAPE ≤ 20% |

The interpolation targets follow published accuracy: Ernest and C3O report 5–15%. The extrapolation ratios state the central claim as a number. The regime ratio is stricter, because that is where baselines fail most (Ernest: 127–187% on K-Means). The coverage rule replaces an 88–92% band, which a few dozen test runs cannot resolve.

## Budget plan

The project's Chameleon allocation is 20,000 SU shared by 16 people, and this work may spend at most 1,250 SU. An 8-node CPU lease costs 8 SU per hour, so the whole share buys about 156 hours of one 8-node cluster. The plan fits the evaluation into that share by sizing inputs to the budget, not the budget to the inputs. Its durations were estimates until the first Spark smoke batch measured real ones; the plan was re-costed from it on 2026-12-07.

**Scope cuts relative to the sections above:**

- Machine counts stop at 8. Phase B candidates are input fractions {1, 2, 4, 8}% × machines {2, 4, 8}.
- Five Spark jobs: K-Means and logistic regression (family 1), one join-heavy TPC-DS query and PageRank (family 2), and Sort (family 4, the control). GBT and Grep are dropped.
- Four GPU models: ResNet-50, BERT-base, GPT-2 small (124M) and MLPerf RetinaNet on synthetic images.
- The M_req memory sweep runs at one target configuration per job (full input on 8 machines): about 5 runs, bisecting toward the knee. The same runs are the regime-extrapolation test set and the check that memory shrinking reproduces full-scale behavior (see Open questions and risks).
- Machine-type transfer uses 3 of the 5 jobs.
- Constrained discovery (milestone 6) is funded only if the gate below passes. Its 25 TPC-DS queries also supply most of the stage instances that form discovery needs for join and aggregation stages; without them, more operator types fall back to reference forms. Spark RAPIDS (milestone 8) is not funded.

**Sizing rule for s_target.** Each job's s_target is the provisional one, fixed in bytes, because one node's disk binds long before run time does. The plan was to size s_target so that a full-size run on 8 machines takes about 30 minutes, about 4 node-hours of work. The smoke batch (lease 7f97c133, 2026-12-07) measured T = a + b·f on 8 machines instead. Full-size runs took 1.3–1.6 minutes for K-Means, logistic regression and Sort, 14 minutes for PageRank and 0.4 minutes for TPC-DS query 25. A 30-minute K-Means, logistic regression or Sort run would need about 25 times the provisional data, but each node holds a copy of every input (decision 5): 395 GiB free held the points (130 GiB), PageRank's graph (103 GiB) and TPC-DS (about 55 GiB with its fractions) together, and the points alone could grow only 2.5-fold. At that bound no other dataset fits beside them, and every lease rewrites its data (about 14 minutes for all three at the provisional size). The bound would double run times but not change the tests: the size split's 12.5× range is relative to s_target, and regimes are crossed through M_e. So s_target stays at 400 parts of 332 MiB for the points jobs (130 GiB), the provisional R-MAT graph for PageRank (103 GiB) and scale factor 100 for TPC-DS. Longer runs, if wanted, come from more work per byte (K-Means and logistic regression iterations), not more data. Then cap executor memory M_e so that the job's cached or shuffled data stops fitting somewhere between 8% and 100% of s_target on 8 machines. Test runs then cross the regime boundary through M_e instead of through input sizes the budget cannot pay for. Since ρ is a ratio, the claim under test is the same.

**Cost of each Spark job.** CPU nodes cost 1 SU per node-hour. A run at input fraction f on m machines takes T = a + b·f·8/m minutes, with each job's a and b measured on 8 machines in the smoke batch (`results/smoke/7f97c133…/sizing.csv`). Spreading the per-byte work over m machines overstates small runs: logistic regression at 8% on one machine took 0.7 minutes against 1.1 predicted. Other assumptions: each run adds 1 minute per node of cluster start-up and log fetching (measured: median 0.7, 0.65–1.4 minutes; 5.4 for PageRank at full size); runs that spill take 1.75× longer; packing leaves 20% of reserved node time idle. The same method with the old 30-minute full-size run gives 83 SU per job, against the 86 first budgeted.

| Runs | Count | K-Means | Logistic regression | Sort | PageRank | TPC-DS q25 |
| --- | --- | --- | --- | --- | --- | --- |
| Phase A: 0.5, 1 and 2% on one machine, then 8 at reduced memory pressure | 11 | 0.6 | 0.5 | 0.5 | 1.3 | 0.5 |
| Phase B, each configuration twice | 12 | 1.7 | 1.7 | 1.5 | 2.8 | 1.5 |
| Phase C: 8% on 8 machines | 4 | 1.0 | 1.0 | 0.9 | 1.8 | 0.9 |
| Interpolation test: held-out grid points | 4 | 0.6 | 0.6 | 0.5 | 0.9 | 0.5 |
| Size-extrapolation test: 16%, 40% and 100% on 8 machines, 100% on 4 | 4 | 1.3 | 1.3 | 1.2 | 6.7 | 0.8 |
| Memory sweep at full size on 8 machines | 5 | 3.7 | 3.7 | 3.4 | 22.2 | 2.0 |
| Regime test: 40% with low M_e | 2 | 1.1 | 1.1 | 1.0 | 4.1 | 0.8 |
| Replicates of three test configurations | 3 | 1.0 | 1.0 | 0.9 | 4.3 | 0.7 |
| Total | 45 | 10.8 | 10.8 | 9.7 | 44.1 | 7.5 |

The five jobs together cost about 83 SU, against 430 at 30-minute full-size runs. Runs are short, so start-up is most of the cost: profiling is now 29–38% of each job's total (13% for PageRank), and PageRank, the one long job, is more than half of all of it. Per-lease costs now matter as much as the runs: the smoke lease spent about 30 minutes provisioning 8 nodes, 40 downloading Spark from the Apache archive (avoidable by uploading the tarball) and 14 writing full-size data.

**Allocation:**

| Milestone | What it pays for | SU |
| --- | --- | --- |
| Done | V100 telemetry and end-to-end tests, to 2026-12-05 | 10 |
| 1 | Smoke batches, Phase A step 2 on a cluster and driver debugging (40); generating and staging data (10); profiling 5 jobs (35); interference calibration (10); lease start-up (15) | 110 |
| 2–4 | Evaluation runs for 5 jobs (85, re-costed from the smoke batch); lease start-up: about 4 8-node leases at 6–11 SU each (45) | 130 |
| 5 | Machine-type transfer: 3 jobs profiled on a second CPU type and tested on a third (45); lease start-up (5) | 50 |
| 7 | GPU: 4 models on one `gpu_v100` node with DDP and FSDP (25); 2-machine runs on `gpu_v100`, or on `gpu_rtx_6000` if two V100 nodes are not free together (20); debugging (20); lease start-up (5) | 70 |
| | Reserve (10%) | 125 |
| | **Committed** | **495** |
| 6 (gated) | 25 more TPC-DS queries on data already staged: profiling for all, one full-size run for 10 | 225 |
| | Contingency for underestimated durations, and 295 SU freed by the re-costing, not yet assigned | 530 |
| | **Total** | **1,250** |

**The smoke batch** (`experiments/smoke.py`, one 8-node lease, about 1.2 hours and 10 SU estimated, 24 SU cap):

1. A gate: Sort at 8% on all 8 machines. The lease is released unless tasks ran on all 8 hosts and read shuffle data remotely.
2. The five jobs at 8% and 25% of the provisional s_target on 8 machines, and the three new jobs at 2% and 8% on one machine.
3. Each job at 100% on 8 machines, if the line through its two 8-machine times predicts at most 40 minutes, its data fits on the disk left, and the time fits in the lease.

Each wave's data is generated just before it, so a failed gate writes no large input. The sizing analysis fits T = a + b f per job on 8 machines and reports the s_target at 30 minutes beside the bound from one node's free disk. Leases 2 and 3 suggest the disk binds first: K-Means at 16% took 66 s on 2 machines, which puts a 30-minute run at about 6 times the provisional s_target on 2 machines and more on 8, while each node holds a copy of every input (decision 5). If so, the choices are a smaller target time, more work per byte (iterations), or shared storage.

It ran on 2026-12-07 (lease 7f97c133): 140 minutes and 18.66 SU. The gate passed, and 20 of 21 runs succeeded. The disk did bind first, and s_target keeps the provisional size (see Sizing rule). The failed run, query 25 at 2% on one machine, timed out before the job started: its limit, three times its planned time, also covers cluster setup. Three runs planned on one machine ran on 3–4. Their masters started on the host that had been the 8-machine clusters' master, and that cluster's idle workers reconnected to the new master at the same address. The idle-probe plugin paused executors for at most 0.8 s, at most 1.6% of a run's time. Since then: each run stops its partition's workers and master when it ends (`spark_teardown_script`), and ingest skips a run whose tasks ran on more hosts than planned; the three runs were removed from the store. Setup has its own 10-minute limit and a run's limit is at least 5 minutes (`chameleon.SETUP_SECONDS`, `MIN_RUN_SECONDS`). The Spark tarball is fetched here once, before any lease (`chameleon.fetch_spark`, into ~/.cache/tcpp), and uploaded to the head, which checks it and copies it to the workers.

**Target machine type.** On 2026-12-07 the target moved from `compute_cascadelake_r` at CHI@UC to `compute_zen5_grado` at CHI@NCAR (AMD EPYC 4545P, 16 cores and 32 threads, 64 GiB, 960 GB NVMe). UC had 1 of 42 nodes free and no 3-hour window with 8 free for two days, and every later milestone needs 8-node leases on the target. Profiling must run on the target type, so every v1 job is profiled again there. The UC runs (leases 1–3 and the smoke lease, about 330) stay in the store as another type's history: fits use the target's runs (`store.TARGET_MACHINE_TYPE`, `fit_store --machine-type`), and the UC runs can serve milestone 5 as a second, already-profiled type. SMT is off there, so a node has 16 hardware threads, and executors are 4 of 4 cores: one task slot per thread, as the UC layout (4 of 8 on 96 threads) never oversubscribed. A first run on the lease kept 4 of 8, 32 slots on 16 threads; it was replaced, and is kept in results/profiling/41f8b5d1…-8cores. Manifests record each lease's layout, which ingest reads. Generous executor memory falls from 32 to about 9 GiB, so cached and shuffled data stop fitting at smaller inputs. To hold nodes, an 8-node lease (41f8b5d1) runs from 2026-12-08 03:29 to 2026-12-09 05:59 UTC, about 212 SU if held to its end; scripts attach to it with `--lease-id`, reuse its servers, and leave it running.

**The profiling lease** (`experiments/profiling_lease.py`, on lease 41f8b5d1; about 4.4 hours of it, 156 runs), in three waves:

1. Generous runs: Phase A step 1 for all five jobs (0.5, 1 and 2% on one machine; query 25 at scale factors 1 and 2); Phase B, each configuration twice; sizing, each job at 8% and 25% on 8 machines, as the smoke lease did on UC; and a probe check, K-Means and Sort at 4% on two machines with and without the idle full-GC probes (and the heap kept from shrinking). Phase B picked {1, 4}% × {2, 4, 8} for K-Means, logistic regression and Sort, {1, 8}% for query 25 and {1, 2}% for PageRank, whose larger inputs cost more.
2. Phase A step 2 at 2% on one machine, ρ in {0.8, 1.25, 2, 4}, at executor memories of about 9 (generous), 6, 4 and 2 GiB; at 4 tasks per executor every job's user-memory floor allows all four. Runs below the page or user-memory floor are skipped on the lease.
3. Each job at 100% on 8 machines, if the line through its 8% and 25% times predicts at most 40 minutes (`smoke.full_size`).

Run times are planned from the UC smoke lease's T = a + b·f·8/m per job, doubled for half the physical cores, plus a minute of start-up, 1.75× past ρ = 1; they set the time limits and the packing until this lease times the new type.

It ran on 2026-12-08 at 4 executors of 4 cores, after a first run at 4 of 8 (32 slots on 16 threads) was replaced: 163 runs, 162 succeeded, 9 step 2 runs skipped at the floors, all five full-size runs fitted the 40-minute rule (PageRank 9.1 minutes, the rest 0.8–2.0). Two environment faults on CHI@NCAR were found and fixed:

- **Lost firewall rules.** Two nodes, the head among them, lost the runtime firewalld rules that admit the other nodes, most likely when firewalld reloaded; the trust rules are now written to the permanent configuration as well (`Cluster.connect_nodes`). While the head's were gone (06:21–06:38 UTC), 15 runs planned on 2–8 machines ran on the head alone, its master unreachable from the other workers, and one PageRank run failed fetching shuffle data from the other node. Ingest had recorded the 15 as one-machine runs; they were removed and rerun as planned (`profiling_lease.py retry --rerun`), and every one of the 164 runs on the target now ran on its planned machine count.
- **Slow and failed builds.** Two of eight servers failed to build and were relaunched, and python-chi's 20-minute wait ran out on a third still building (`chameleon.wait_for_server` waits again; relaunched servers are reused under their `-retryN` names).

Refit on the 164 runs (`results/fit/20261208-014427`, no PySR search, all runs training): runtime MAPE in-sample 2.6% (Sort), 4.0% (logistic regression), 5.1–7.0% (PageRank), 6.2% (K-Means) and 22% (query 25, overpredicted in every run, by 4–34%); peak memory 6–19%. At 4 of 8 cores the same fit had missed K-Means and PageRank by 23%. GC share stays within 1–10% of task time at every heap and ρ, and selection picks a constant GC form; spill selects c0 + log(relu(1 − 1/ρ)) at frequency 0.77.


**The evaluation lease** (`experiments/evaluation_lease.py`, planned for the rest of lease 41f8b5d1). Every run is an evaluation run, collected after the freeze, for the test splits of milestones 2–4:

1. Generous runs. Interpolation: every Phase B grid point without a profiling run of the job on the target, 5 or 6 per job (26). Size extrapolation: 16%, 40% and 100% on 8 machines and 100% on 4 (20). Replicates: each job's largest interpolation point and 40% and 100% on 8 machines, once more (15).
2. Regime extrapolation: 40% and 100% on 8 machines at ρ 1.5 and 3, less PageRank at 100% (18): its generous full-size runs already spill, so they test the regime themselves, and shrunk each would take 30–50 minutes. As in Phase A step 2, ρ is reached by shrinking f_spark at a fixed heap, 4 GiB unless the page or user-memory floor needs 6 GiB or generous, from wave 1's generous run of the same configuration. Each stage's W counts the tasks it runs at once per executor (`tier2.concurrent_tasks`): on 8 machines a 64-partition shuffle runs 2, and counting c_e = 4 would double the ρ of Sort and PageRank, whose W is about 2 GiB at 100%. So computed, ρ at generous memory on the profiling lease's full-size runs was 0.15–0.81 for the four jobs that did not spill and 1.00 for PageRank, which did.
3. The memory sweep, one bisection step per wave, 5 runs per job: M_e set directly at f_spark 0.6, as `queries.memory_requirement` varies it, at full size on 8 machines, or 40% where the generous full-size run spilled (PageRank), since its knee would lie above the largest M_e a node allows. The first run is at the lowest M_e whose user memory meets the job's floor (2.9 GiB; 1.9 GiB for Sort), then the bracket halves in log M_e between the largest M_e too slow and the smallest within 5% of the median of the generous runs of that configuration. A failed run counts as too slow; a job whose floor run is within tolerance has its knee at or below the floor. Sweep runs past ρ = 1 join the regime split's 20.

Planned from the profiling lease's times on 8 machines (T = a + b f, plus a minute of start-up; 1.75× where a generous run spilled, 3× for shrunk runs), it is at most 104 runs and 7.1 hours; at measured times, about 5.6. It started on 2026-12-08 at 03:15 CST with a hard stop at 10:45 (`--stop-by`: no wave starts after it, and runs are cut off by it), the last run before the final presentation.

**Scoring** (`experiments/evaluate_splits.py`). Each split is fitted on its own training runs, forms discovered on them, and scored with `harness.evaluate(final=True)` against the frozen baselines, with KS+, Ruya and KS+ segments for peak memory. Test runs are told apart by run id. A run's ρ is measured: per stage, the tasks it runs at once per executor times W, plus C, over the unified pool, and for a shrunk run the larger of its own demand and that of the generous run of its configuration (job, input, machines). Under a small pool the listener records what fit, not what was needed: logistic regression's blocks go to disk without spilling, and its regime runs measured ρ < 1 on their own. A run that spilled also counts as past ρ = 1, because a spilling run's measured W is capped by the memory it had: PageRank's full-size run spilled 48 GiB at a measured ρ of 0.998. `--rehearse` scores profiling runs as stand-in test runs, not final. On 2026-12-08, rehearsed on the 164 profiling runs (size: the 11 runs above 8%), TCPP's runtime MAPE was 4.7% in interpolation (C3O 8.3%) and 10.1% in size extrapolation (C3O 22%, Ernest 24%, black-box GBM 58%). `experiments/figures.py` draws the figures and tables from its results.


**The evaluation run** (2026-12-08, 03:15–05:52 CST, 21 SU of the held lease). Every wave finished before the hard stop. All 61 generous runs succeeded. Of the 18 regime runs, K-Means and Sort at 100% and ρ = 1.5 died of OutOfMemoryError: planned at f_spark 0.62 and 0.77 on 4 GiB heaps, they had less user memory than the floors measured at 2% needed at full size. Planning now never raises f_spark above Spark's default, and the retry moved both to 6 GiB at the same pool (f_spark 0.40 and 0.50); both succeeded. PageRank's generous 40% run spilled too, so it left the memory sweep: its knee lies above the largest M_e a node allows at 40% and at 100%. The sweep's brackets: query 25 at or below its floor (2.8 GiB), logistic regression 4.7–5.0 GiB, Sort 7.5–8.2 GiB and K-Means 8.5–9.1 GiB; K-Means' floor run (2.8 GiB) died of OutOfMemoryError and counted as too slow. The profiling lease used the same lease id and the same names for its full-size runs, so evaluation runs are stored as `41f8b5d1-eval-…` (`evaluation_lease.py ingest`).

**Results** (final scoring, `harness.evaluate(final=True)`, frozen baselines, forms discovered with PySR per split; `results/evaluation-scores/`):

| Split | Test runs | TCPP | Ernest | Bell | C3O | Bellamy | Black-box GBM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Interpolation | 31 | 6.5% | 13.3% | 10.1% | 9.2% | 54% | 24% |
| Size extrapolation | 30 | 12.2% | 19.1% | 22.4% | 21.6% | 89% | 58% |
| Regime extrapolation | 35 | 17.6% | 18.2% | 20.4% | 20.4% | 89% | 36% |

- Interpolation: TCPP 2.7 points below the best baseline; coverage 87% (p = 0.55), median 90% width 37%; peak memory 6.2% MAPE (KS+ 24%, KS+ segments 35%, Ruya 107%), coverage 100%.
- Size extrapolation: 0.64 × the best baseline (Ernest), worst job 23.9% (PageRank); coverage 80% (p = 0.12); peak memory 11.9% (KS+ segments 72%, KS+ 137%), coverage 93%. Per job, the gain is where the plan expected it: K-Means 13% against Ernest's 59% and C3O's 71%. On logistic regression, Sort and query 25, which scale smoothly, the baselines are as good or slightly better (4.7–7.7% against TCPP's 5.5–9.6%). PageRank is TCPP's worst: 24% against 19%, its larger runs underpredicted, 1 of 6 inside its interval.
- Every milestone 2 and 4 target of interpolation and size passes.
- Regime extrapolation (35 runs at 16% or more past ρ = 1: the 18 regime runs, the sweep runs past it, and the generous runs that spilled): TCPP 17.6% passes the 25% target, but at 0.97 × Ernest misses the 0.5 ratio; peak memory 13.2% passes the 15% target (KS+ 68%, KS+ segments 89%, Ruya 108%), coverage 97%. Runtime coverage is 69%, rejected (p < 0.001): the intervals are too narrow past ρ = 1. Per job, TCPP is better on K-Means (29% against Ernest's 56% and C3O's 69%; it predicts the 1.7–2.3× slowdowns of recomputing evicted partitions, though not the 4.9× of 5 GiB executors) and Sort (9.7% against 12%), and worse on logistic regression (14% against 9%), PageRank (21% against 14%, 1 of 7 inside its interval) and query 25 (20% against 2.7%, overpredicting slowdowns of the shrunk runs that did not happen).
- Memory sweep: median M_req error 39% against the 25% target, a miss. K-Means' predicted M_req is 6.3 GiB against a knee of 8.5–9.1 GiB (29%), Sort's 5.8 against 7.5–8.2 GiB (26%). Logistic regression's is 0.3 GiB against 4.7–5.0 GiB (94%): the model sees its disk-backed cache reread as costless, though runtime rose 5–23% below the knee. Query 25's knee is at or below the 2.8 GiB floor, and its prediction (1.4 GiB) is consistent with that; the score counts the floor as the knee (49%). Counted as no error, the median would be 27%, still a miss.
- NUTS (milestone 2, `experiments/nuts_check.py`, `results/nuts/20261208-034730`): not converged on any job. Max R̂ 2.0 (K-Means) to 3,128 (query 25), minimum bulk ESS about 2, divergent draws 0–26%; all three fit targets missed. The evaluation's predictions come from the modular fit and its noise model (`Posterior.from_point`), not from NUTS. A job without features had made `fit_bayes` fail on its empty (K, 0) parameters; fixed.

**Investigation and re-scoring** (2026-12-08, after every split had been scored). Each of the three misses was traced to its cause on the evaluation runs. Three changes followed, all made after scoring. Each uses training runs only, and the scores before and after are both reported here.

- **Shared cause.** Profiling runs are small, so they never fill the heap. Two effects at full size therefore never reach the fit: garbage collection when cached blocks fill the heap, and rereading a disk-backed cache. Fitting either to the evaluation runs would be tuning on the test set. The fix is profiling some runs at full heap occupancy, not a new form.
- **Regime extrapolation.**
  - Causes:
    - K-Means' GC took 20–48% of task time in the crossed full-size runs, against 4–10% in every training run, and the GC form (c0 + c2·log heap) cannot reach it.
    - TCPP underpredicted even its own calm full-size training runs, by 5–16%, while Ernest reproduces those configurations. On jobs with small regime penalties (query 25 0–3%, Sort about 12%, logistic regression 5–23%), Ernest's "no penalty" answer is already close.
    - Query 25's joins fitted θ_4 = 40–65 from 0.1 GiB of Phase A step 2 spill: a fixed cost per spilling task, read as a cost per byte.
    - The intervals carry no parameter or form uncertainty.
  - Changes:
    - θ_4 is capped at 4 disk passes per byte (`tcpp.fit.modular.SPILL_COST_MAX`, frozen and logged in `frozen.CHANGES`; a cap of 2 scores the same).
    - With `--anchor`, each runtime prediction's quantiles are scaled by the model's error on the nearest calm training run: same job, machines and job parameters, closest log input. This is the abduction step of a counterfactual query, so the structural model predicts only what changes from that run. It is applied on every split.
- **Memory sweep.**
  - Causes:
    - Demand and the pool are right: the model's ρ at generous memory is within 5% of the measured one.
    - Sort's spill cost is a step at ρ = 1, but the model's rises smoothly.
    - Logistic regression's reread cost θ_r fitted about 0, so the bisection fell to 0.3 GiB.
    - K-Means slows 15–29% above ρ = 1 from GC alone.
    - The slowdown curves are shallow, so a 2–3% error in predicted slowdown moves the knee more than 25%.
  - Change: `queries.memory_requirement` now answers the largest of three values (`required_bytes`): its bisection, the zero-spill closed form (ρ = 1), and the user-memory floor below which the job dies of OutOfMemoryError. Below ρ = 1 its runtime costs come from step 2 runs on a mostly empty heap, so they are an extrapolation. The bisection is kept as `tolerance_bytes`.
  - Neither bound alone passes: medians of 26% and 27%.
- **NUTS.**
  - Causes:
    - Parameters span about nine orders of magnitude at the mode, with Hessian eigenvalues from 1 to 8.6 × 10⁸. Every draw hits the maximum tree depth, at step sizes around 0.02.
    - η and σ_η form a funnel.
    - K-Means' HalfNormal prior on θ_5 conflicts with the point fit (log density −8 × 10⁹).
    - The regime forms' kinks break a Laplace whitening.
  - Change tried: standardized sites, non-centered η, and NUTS whitened by the Laplace covariance at the L-BFGS mode. It reached R̂ 1.07 and ESS 38 on Sort alone, but made the full run worse, so it is not adopted.
  - A defensible alternative is a Laplace approximation or bootstrap around the modular fit, or NUTS on the noise parameters alone.

Re-scored (`results/evaluation-scores/20261208-131614` interpolation, `-131617` size, `-130844` regime, `-130857` memory sweep; figures in `figures-final`, the earlier ones in `figures-pre-investigation`):

| Split | Test runs | TCPP before | TCPP after | Best baseline | Ratio after |
| --- | --- | --- | --- | --- | --- |
| Interpolation | 31 | 6.5% | 4.3% | 9.2% (C3O) | 0.47 |
| Size extrapolation | 30 | 12.2% | 11.0% | 19.1% (Ernest) | 0.58 |
| Regime extrapolation | 35 | 17.6% | 11.8% | 18.2% (Ernest) | 0.65 |

- **Every target passes except the regime ratio** (0.65 against ≤ 0.5).
  - Runtime coverage is 100% in interpolation (p = 0.07, wide rather than narrow), 80% in size (p = 0.12) and 80% in regime (p = 0.08, accepted; 69% before).
  - Peak memory is unchanged: 6.2%, 11.9% and 13.2%.
- **Per job, size extrapolation:**
  - K-Means 15% against Ernest's 59%.
  - Logistic regression 6.9% against 7.7%, query 25 3.3% against 5.2%, Sort 7.0% against 4.7%.
  - PageRank 23% against 19%, 1 of 6 inside its interval.
- **Per job, regime extrapolation:**
  - K-Means 26% against 56%.
  - Logistic regression 8.2% against 9.3%, query 25 2.1% against 2.7%, Sort 8.3% against 12%.
  - PageRank 14% against 14%.
- **The regime ratio** needs a MAPE of about 9.1%. Predicting K-Means' three GC-bound runs perfectly would give about 8.1%, and nothing in training shows that effect.
- **Memory sweep:** median M_req error 17%, a pass; it was 39%.
  - K-Means 6.3 GiB against a knee of 8.5–9.1 GiB (28%).
  - Logistic regression 6.0 against 4.7–5.0 GiB (24%; conservative, not modelled).
  - Sort 7.0 against 7.5–8.2 GiB (10%).
  - Query 25 2.8 GiB at its censored floor (0).
  - The pass rests on two jobs and on bounds chosen after seeing the misses.

**Baselines added after scoring** (2026-12-08, `frozen.ADDED_BASELINES`, `experiments/score_added_baselines.py`, `results/evaluation-scores/20261208-142945-added`). No frozen baseline gives 90% intervals or answers the memory-requirement query, so those results had nothing to be compared with. These baselines were added after every split had been scored and are reported only, never a split's best baseline. TCPP is not refitted: its intervals and answers are the re-scored ones above, and the baselines train on the same runs.

- **Intervals.**
  - Methods:
    - Runtime: jackknife+ (Barber et al., 2021) around Ernest; 10-fold CV+ around C3O, whose refits take 12 s per job; LightGBM quantile regression on the black-box GBM's features (`harness.Conformal`, `QuantileGbm`).
    - Peak memory: jackknife+ around KS+, and quantile regression.
  - Scoring: coverage, median relative width, and the interval score (Gneiting and Raftery, 2007: width plus 2/α times the miss), relative to the observation (`harness.interval_scores`). Coverage alone rewards wide intervals.

  | Split | Outcome | TCPP coverage · width · score | Best baseline by score | Its coverage · width · score |
  | --- | --- | --- | --- | --- |
  | Interpolation | Runtime | 100% · 37% · 0.43 | Conformal C3O | 100% · 19% · 0.48 |
  | Size | Runtime | 80% · 44% · 1.16 | Conformal Ernest | 50% · 15% · 0.99 |
  | Regime | Runtime | 80% · 47% · 1.22 | Conformal Ernest | 40% · 15% · 1.52 |
  | Interpolation | Peak memory | 100% · 50% · 0.61 | Conformal KS+ | 100% · 128% · 1.14 |
  | Size | Peak memory | 93% · 50% · 0.61 | Quantile GBM | 27% · 95% · 5.65 |
  | Regime | Peak memory | 97% · 50% · 0.73 | Quantile GBM | 74% · 100% · 1.57 |

  - TCPP has the lowest interval score in five of six, and the coverage nearest 90% in every extrapolation split.
  - The exception is runtime size extrapolation: conformal Ernest's narrow intervals hold only half the runs, but its point error is small enough that its misses cost less than TCPP's wider intervals.
  - Conformal C3O's median interpolation interval is half as wide as TCPP's at the same coverage; its mean width is not (a few jobs' folds disagree).
  - Every baseline's coverage collapses under extrapolation (17–57% for runtime), as exchangeability predicts. The quantile GBM covers 65% even in interpolation.
- **Memory requirement.**
  - Methods:
    - The runtime baselines answer TCPP's query: runtime predicted on a log grid of M_e from the job's user-memory floor to 16 times the generous heap, at f_spark 0.6, the answer being the smallest M_e from which every larger one is within 5% (`harness.baseline_memory_requirement`).
    - KS+, KS+ segments and Ruya allocate their predicted peak memory at the generous configuration, as published, never below the floor.

  | Model | K-Means | Logistic regression | Sort | Query 25 | Median | Mean |
  | --- | --- | --- | --- | --- | --- | --- |
  | TCPP | 28% | 24% | 10% | 0 | 17% | 16% |
  | KS+ | 28% | 88% | 8.5% | 0 | 18% | 31% |
  | KS+ segments | 68% | 108% | 8.2% | 0.6% | 38% | 46% |
  | Ruya | 78% | 129% | 1.2% | 3.5% | 41% | 53% |
  | Black-box GBM | 66% | 38% | 77% | 0 | 52% | 45% |
  | Ernest, Bell, C3O | 68% | 43% | 77% | 0 | 55% | 47% |

  - The runtime baselines see no slowdown from less memory, so all but the black-box GBM answer the floor (the GBM 3.0 GiB for K-Means and logistic regression). Their only training runs with less memory are Phase A step 2's, at 2% on one machine.
  - KS+ is TCPP's closest rival on the median, but it errs the other way: it allocates above the knee (K-Means 11.3 GiB, more than the 9.1 GiB heap a node allows at 4 executors; logistic regression 9.2 GiB), where TCPP is below it for K-Means and Sort.
  - With four jobs, one censored at the floor where every answer at the floor scores 0, the medians are fragile; the means separate TCPP (16%) from KS+ (31%) more clearly.

**Leases.**

- Start-up took about 20 minutes on `gpu_v100` (0.71 SU for a whole one-node test lease). On an 8-node CPU lease that is about 3 SU, so the loop keeps a lease across batches whenever the refit is shorter than a new lease's start-up, instead of releasing and leasing again.
- No lease runs longer than a day. One 8-node CPU lease for 7 days (1,344 SU) would exceed the whole share.
- Use 1 SU CPU types and 2 SU GPU types. A100 and H100 nodes (4 SU per hour) and GH200 (8) need a specific reason.

**Gates.** Compare spending with the allocation at the end of each milestone.

- After the first smoke batch, replace the duration assumptions with measured ones. If a job would cost more than 100 SU, shrink its s_target. Done 2026-12-07: no job exceeds 45 SU (see Cost of each Spark job).
- Start milestone 6 only if at least 350 SU remain after milestone 7: its 225 plus the reserve.
- If spending runs ahead of plan, cut in this order: test replicates (saves 80), transfer down to 2 jobs (15), memory sweeps at 50% of s_target on 4 machines (95), then logistic regression (85).

## Open questions and risks

| Risk | Why it matters | Mitigation or test |
| --- | --- | --- |
| Volume laws break at scale (e.g., joins, skewed keys) | Tier 1 errors propagate to every downstream node | Fit b_k from 3+ input fractions; flag stages whose log-log fit has curvature |
| Memory shrinking does not reproduce full-scale behavior | Phase A step 2 is the regime-learning mechanism | Tested at 2%, 8% and 16% of s_target: spill per byte agreed within 5% across scales, recompute slowdown within 26% (see Chameleon environment). Repeat at full size on 2–3 jobs during evaluation |
| Shrinking memory fails instead of reaching the regime | Without ρ > 1 runs, the spill and GC forms rest on the reference forms | Shrink f_spark, not M_e; respect the page and user-memory floors (see Profiling and experiment design) |
| Step 2 runs do not reach GC pressure | Shrinking f_spark leaves most of the heap empty, so γ_1 is weakly identified | Two executor memories identify the heap term; add a smaller-M_e level for jobs whose user memory allows it |
| Adaptive Query Execution changes the plan with size | Stage DAG and signatures differ across runs | AQE is disabled in v1 (see Pre-implementation decisions) |
| Multi-tenant interference | Adds noise and hidden confounding | Co-location is controlled and recorded (shared-cluster section); solo anchor runs check the interference terms |
| Stage straggling and data skew | Wave model assumes similar task durations | Add a max-task term using skew; compare to wave-only model |
| Discovery finds spurious edges | Wrong structure hurts transfer | Stability selection and domain check; ablate discovery |
| Candidate forms indistinguishable on the profiling range (e.g., log m and m log m with m ≤ 8) | Forms that fit equally well can diverge several-fold at m = 64 | Keep them all and stack, so intervals widen; the form-disagreement flag points Phase C at the query region |
| Too few jobs per operator type for selection | Selected forms overfit the few jobs seen | Fallback to reference forms below 3 jobs or 20 stage instances; milestone 6 adds TPC-DS stages |
| Discovery sees test data | Extrapolation results become optimistic | Rerun discovery per split on training runs only; freeze discovery thresholds before evaluation |
| Symbolic regression returns implausible equations | Uninterpretable or unstable extrapolation | Dimensionless inputs, complexity cap, admissibility checks, human review of selected forms |
| Heterogeneous clusters | Single h per run assumed | Out of scope for v1 |

**Questions to settle early:**

- Decided: report both memory requirements. The runtime-tolerance version (smallest memory within 5% of unlimited-memory runtime) is primary once the spill and GC terms are fitted; the zero-spill version is an early estimate from Tiers 1–2. Evaluation ground truth uses the tolerance definition. GPU training uses a hard limit with a safety margin instead, since exceeding GPU memory fails the job.
- Decided: workload families are prioritized as iterative ML with caching, shuffle-heavy SQL and graph, multi-node GPU training, then simple jobs as controls (see Workload priorities in the Evaluation plan). These families also define the stage types for the hierarchical priors.
- Decided: PyTorch DDP and FSDP training comes first for GPU evaluation, because it has runnable benchmarks and published GPU baselines with public data; Spark RAPIDS on NDS follows as an extension. Decided: ResNet-50, BERT-base, GPT-2 small and MLPerf RetinaNet are the subset that fits the SU budget (see Budget plan).
