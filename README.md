# Tiered Causal Performance Prediction (TCPP)

TCPP is a tiered structural causal model that predicts a job's runtime and resource use, per
stage, for any input size, machine count, machine type and memory allocation. It covers batch
Spark jobs and distributed PyTorch training. The design is in [ARCHITECTURE.md](ARCHITECTURE.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.11 is pinned in `.python-version`.

```bash
uv sync                      # core package, including python-chi and the OpenStack CLI
uv sync --extra gpu          # torch, torchvision, transformers, onnx: GPU hooks and baselines
uv sync --extra symbolic     # adds PySR; its first import downloads Julia (about 1.4 GB)
uv sync --all-extras         # all of them (each uv sync removes the extras it is not given)
uv run pytest -m "not slow"  # fast tests
uv run pytest                # includes NUTS fits
TCPP_PYSR=1 uv run pytest -m slow  # also runs a real PySR search
uv run python examples/quickstart.py
```

The Scala listener builds separately; see
[tcpp/collect/listener/README.md](tcpp/collect/listener/README.md).

## Layout

| Path | Contents |
| --- | --- |
| `tcpp/model.py` | Tier 0 config, stage DAG, and the parameter table every fitter shares |
| `tcpp/collect/` | Listener, stage signatures, data characteristics, GPU telemetry, Parquet store, job specs |
| `tcpp/graph/` | Tiers, required and forbidden edges, constrained discovery |
| `tcpp/mechanisms/` | Structural equations for each tier, GPU jobs and the residual learner |
| `tcpp/forms/` | Functional-form discovery: term libraries, selection, symbolic regression, stacking, rediscovery |
| `tcpp/fit/` | Modular fit, joint refinement, NumPyro model, cross-job transfer, GPU fitting |
| `tcpp/design/` | Profiling phases, lease packing and SU budget, Chameleon integration |
| `tcpp/query/` | Monte Carlo forward pass, the supported queries, extrapolation guards |
| `tcpp/eval/` | Splits, baselines, metrics and ablations |
| `tcpp/simulate.py` | Synthetic cluster with known parameters, for tests and the example |
| `calibration/` | Measured Chameleon node types, one file per site; pass as `execute_batch(calibration_cache=...)` |
| `jobs/` | Spark workloads (the v1 five: K-Means, logistic regression, TPC-DS query 25, PageRank, Sort; plus the development jobs: hash aggregation and sort-merge join) and their data generators (`points.py`, `graph.py`, `tpcds_data.py`) |
| `experiments/` | Driver scripts for Chameleon experiments; results go to `results/`, which git ignores |

## Where the code differs from ARCHITECTURE.md

The design could not be implemented literally in these places.

| Topic | Design | Code | Why |
| --- | --- | --- | --- |
| `h(ρ)` | `(1 − 1/ρ) σ(...)` | First factor clamped at 0 | Unclamped, spill is negative for ρ < 1 |
| Stage input | `V_in` is `inputMetrics.bytesRead` | Adds shuffle reads | Shuffle-reading stages read no input files, so `log V` is undefined for them |
| `U_storage` | Undefined | The whole unified pool, `U_e` | Storage can borrow all of it while execution is idle |
| Storage | Two tables | Adds a `tasks` table | Decisions 2 and 3 need per-task peak memory and duration |
| `u_k` | Compute time / `T_k` | Also scaled by slots filled, `n_k / (w_k N)` | Otherwise 4 tasks on 16 slots report full utilization |
| Spill base | `V_sh` | Falls back to `V_in` when a stage writes no shuffle | A final sort still spills |
| Task counts | Input or shuffle stages | Adds `fixed`, for stages whose count never changes | RDD jobs set partitions outside `spark.sql.shuffle.partitions` |
| Family priors | Hierarchical model | Empirical Bayes from per-job posteriors | Adding a job costs one fit, not a refit of the family |
| `M_e → ∞` | Unlimited memory | 16× the larger of the zero-spill estimate and `M_e` | `log M_e` in the GC term has no finite limit |
| `L_node`, `L_net`, `L_disk` | Count and summed rates of co-runners | Each co-runner weighted by the fraction of the run it overlapped, from actual start and end times | Runs end earlier or later than planned, so a short co-runner would otherwise count in full |
| Sort term | `(V/n) log(V/n)` | `(V/n) log(1 + V/(n · 1 MiB))` | Bytes have no natural unit for the log; this keeps the term non-negative for tiny tasks |
| Skew in `W_k` | Selected as its own term | Kept as the reference's multiplier `ω_1 (V/n)(1 + ω_2 skew)` | One parameter table serves every form; selection scores it as the separate term `ω_2' (V/n) skew` |
| Regime constants | Per job | Per job and stage | The reference GC form already has a per-stage `γ_0` |
| Interference | `1/(1 − βL)` per resource | One `1/(1 − Σ βL)` in calibration, per resource in the forward pass | Calibration pairs vary several loads at once; first order, the two agree |
| Form review | Show forms that drop a reference term to a human | Forms, frequencies and rejected candidates are recorded in `Forms`; no review step | Nothing in the pipeline waits for a person yet |

Normalization of stage signatures also strips JVM identity hashes (`Foo@165391b6`), which the
design does not mention. Plans of cached data contain them, and they differ on every run.

## Status

**Tested with real Spark, locally.** The listener compiles against Spark 3.5.1, and real
local-mode runs were ingested and fitted. Two of those event logs are the fixtures in
`tests/fixtures/`. The sample is small: four input sizes of one job, where 3 of 12 stages
exceeded the 25% MAPE check in-sample (worst 74%).

**Tested with real Spark on Chameleon (2 × `compute_cascadelake_r`, CHI@UC, two leases, about
3.3 SU).** `experiments/memory_regime.py` ran 142 Spark runs of five jobs through
`provision`, `prepare_nodes(spark=True)`, `calibrate` and `run_batch`. That exercised:

- the listener built with `sbt package`
- the Spark install with its hash check
- standalone clusters on one machine, side by side and back to back. Runs planned on two
  machines ran on one: the second node's executors could not resolve the driver's hostname
  and died at start-up. `spark_partition_script` now sets `spark.driver.host`, which the
  two-machine lease confirmed (below).
- SSH between nodes and the firewall trust
- network calibration with `iperf3` (2.57 GB/s; the node type is now in `calibration/chi-uc.json`)

**Phase A step 2 now has an answer.** The results are in ARCHITECTURE.md (Profiling and
experiment design, Tier 2, Chameleon environment):

- **Shrinking executor memory, as first designed, fails.** 12 of 13 such runs died of
  `OutOfMemoryError` in Spark's Parquet reader, because shrinking `M_e` also shrinks the user
  memory that `ρ` does not count. The local-mode failures had the same cause, not the shared
  heap.
- **Shrinking `spark.memory.fraction` works,** above a page floor and a user-memory floor:
  - spill per input byte at the same `ρ` agreed within 5% across 2%, 8% and 16% of `s_target`
  - K-Means recompute slowdown agreed at `ρ = 1.5` but grew 26% with scale at `ρ = 3`
- **Spill is close to a step at `ρ = 1`,** unlike the reference `h(ρ)`.
- **GC barely rises with `ρ`** under this method.

**Ingested and fitted.** `memory_regime.py ingest` turns a lease's results into the runs,
stages and tasks tables through `chameleon.ingest_batch`. It adds the lease bookkeeping and
the interference columns. It also records each run with the machines that actually ran its
tasks, and its input as bytes on disk. Evaluation runs are stored with
`source = "evaluation"`, which `store.training_runs` drops. Lease 2 gave 111 runs in
`results/store` (git-ignored): 90 training runs, 62 of them Phase A step 2 runs, and 21
evaluation runs. The 6 failed runs are skipped. Lease 1 is not ingested: its pages were sized
from the pool, so its working sets are inflated.

`experiments/fit_store.py` fits each of the six jobs (the Zipf-key aggregation is its own
job, since its plan differs) and runs form discovery with PySR on the training runs only.
It then scores the held-out runs (8% and 16% of `s_target`, at generous memory and `ρ` = 1.5
and 3) under the reference and the discovered forms. It takes about 6 minutes.

The first fit missed badly: 25–54% held-out MAPE, with Sort and the join 20–40% low even at
generous memory and K-Means at 0.52–0.64× of observed in the recompute regime. The causes were
in how stage times combine, not in any one constant (details in ARCHITECTURE.md, Chameleon
environment):

- a result stage and a shuffle-map stage with the same operators shared a signature
- the stage DAG lacked the order in which the driver ran its Spark jobs, so sequential stages
  looked parallel
- concurrent stages (a join's scans) were not charged for sharing slots
- waves were whole, and per-task overhead and first-wave warm-up had no terms
- one-wave stages over a partly evicted cache end with their slowest task
- the fits were relative to each observation, which pulls toward the short values

After those fixes and a rebuild of the store from the raw events
(`results/fit/20261206-034253`):

| Job | Training MAPE | Held-out MAPE | Held-out 90% coverage |
| --- | --- | --- | --- |
| Hash aggregation | 3.5% | 17% | 40% |
| Hash aggregation, Zipf key | 2.9% | none held out | |
| Sort-merge join | 2.0% | 7.1% | 100% |
| K-Means, cache in memory | 3.8% | 2.2% | 100% |
| K-Means, cache on disk | 3.9% | none held out | |
| Sort | 1.8% | 6.6% | 83% |

These are the reference forms; the discovered ones are within 1.5 points, except the
aggregation's held-out error (23%). The aggregation's misses are its deepest-spill runs,
overpredicted by 25–41%: its spill cost was fitted at 2.8 GB, where spill landed in the
page cache.

Discovery selected a step for spill (a constant share of the shuffle volume once a stage
spills) and heap-only GC forms. It kept the reference coordination and remote-shuffle terms,
because no job ran on more than one machine count, and the reference stage runtime, with or
without the per-task term for shuffle-map stages.

Getting there fixed several faults that only real data exposed. The task-count rule now
follows Spark's file splits (see ARCHITECTURE.md, Tier 1); with the old rule the aggregation's
error was 350%. Stage signatures no longer depend on MLlib call sites. A volume coefficient
is no longer fitted for a stage whose feature never varies. Spill amounts are fitted only
above `ρ = 1`, after one below-threshold spill inflated the spill noise to 254.

**Tested on Chameleon GPU hardware (one `gpu_v100` node, CHI@UC).**

- `execute_batch` ran end to end on 2026-12-05: lease, provisioning, node setup, calibration,
  three GPU runs (two node-shared 2-GPU runs, then a back-to-back 4-GPU run), result copy-back
  and release.
- Calibration measured cores, memory, disk and the all-reduce bus bandwidth `B_ic` at 2 and 4
  GPUs. It is cached in `calibration/chi-uc.json`.
- GPU telemetry ran on 4 V100s: the `nvidia-smi` sampler, all-reduce timing and the DDP
  communication terms. The measurements behind `B_ic(n_g, m)` are in ARCHITECTURE.md.
- Two failures are unexplained. A first calibration run's `fio` failed, and calibration now
  records the error and carries on. On another lease the server reached ACTIVE but never
  answered SSH.
- Blazar once answered a lease delete with a 504 timeout although the delete went through;
  `release_lease` now checks whether the lease is gone and retries otherwise.

**Tested on simulated data only.** Fitting, queries and profiling design have only been checked
against `tcpp/simulate.py`. That simulator shares the model's equations, so these tests show the
code recovers known parameters, not that the model describes real Spark jobs.

Form discovery is in the same position. On four simulated K-Means-like jobs it recovers a true
`m log m` coordination term and a GC expression that differs from the seed, and falls back to
reference forms below 3 jobs. Where truth terms are nearly collinear on the profiling grid
(sort against straggler, hash keys against `V/n` when distinct keys grow with input), it keeps
several forms and stacks them rather than recovering the truth. PySR's template search ran for
real (PySR 2.7.3) on a toy spill problem and on simulated GC data; its output parses.

**Spark on two machines works (lease fa881f35, 2026-12-06, 48 minutes, 1.59 SU).**
`experiments/two_machines.py` ran 48 runs of the four scale jobs, all successful:
- training: generous runs at 2–8% on one and two machines, and memory-shrunk runs
  (`ρ` = 1.5 and 3) on two machines at 4%
- held out: generous runs at 16% on each machine count, and the shrunk runs at 16% on two
  machines

Every two-machine run had executors on both hosts and read shuffle data over the network
(2.1 GiB for Sort at 4%), and no executor was lost. A gate run went first and would have
released the lease otherwise. The runs are in `results/store` (159 runs in all).

Fitted together with lease 2's runs (`results/fit/20261206-194431`), held-out MAPE under the
reference forms is 2.5% for the join, 7.2% for K-Means, 8.8% for Sort and 12.7% for the
aggregation, with 2–5% training error for every job. On the new 16% held-out runs on two
machines, predicted over observed is 1.00–1.04 for the join and 0.94–1.14 for the
aggregation, including the memory-shrunk runs. K-Means (0.86–0.92) and Sort (0.85–0.91)
are underpredicted. Sort is also 9% low at 16% on one machine.

Discovery kept the reference coordination and remote-shuffle forms: terms in m are now
judged only once 3 jobs have runs on 3 machine counts. A first run that judged them from
one and two machines dropped both, and underpredicted Sort on two machines by about 20%.

The listener now also records each task's launch and finish times and host, and executor
added and removed events. Ingest uses them to measure each stage's wait for an earlier
stage's slots (the stages table's `wait` column) and each run's hosts and lost executors
(`hosts`, `executors_lost`). Events from earlier leases lack them, so their waits are
still inferred. A local-cluster run of the join with the rebuilt listener is a test
fixture (`tests/fixtures/join_local_cluster.jsonl`).

**The five v1 Spark jobs exist (2026-12-07).** `jobs/logreg.py`, `jobs/pagerank.py` (with
the R-MAT generator `jobs/graph.py`) and `jobs/tpcds.py` with query 25 (with
`jobs/tpcds_data.py`, which builds the TPC-DS kit and runs dsdgen) join K-Means and Sort;
ARCHITECTURE.md (Evaluation plan, v1 Spark jobs) explains the choices. All three new jobs
ran on a local two-worker cluster with the listener, logistic regression and PageRank at
four input sizes, generous and with `spark.memory.fraction` at 0.02, and query 25 at SF 1,
2 and 4. Each was ingested and fitted with `fit_store`'s path. That turned up four
problems, now fixed:

- A binary logistic regression converged in 9–10 iterations, varying with input size, even
  with tol = 0. The label is now multinomial (10 classes), which runs max_iter iterations.
- MLlib names its cached blocks with a per-run uid, so no logistic-regression stage matched
  across runs. Signatures strip it.
- PageRank's plan printed every earlier iteration's cached ranks, so its iterations never
  shared a signature. Signatures now cut the lineage of a cache read inside a cache. A
  three-iteration run is a test fixture (`tests/fixtures/pagerank_local_cluster.jsonl`).
- TPC-DS fractions first read a prefix of one dataset's pieces. dsdgen writes catalog_sales
  in date order, so date-filtered queries read nothing at small fractions. Each fraction is
  now its own dataset at scale factor f × S, which must be a whole number.

Neither signature change alters a signature already in the store; all 243 stored plans were
checked. The local runs show that the jobs, ingest and fit work, not how accurate the model
is. They last 15–30 s, mostly Spark start-up, and query 25 took longer at SF 1 than at
SF 2, twice.

**SQL stages are typed by their operators (2026-12-07).** Every SQL stage had been typed a
shuffle-map stage, because Spark names a SQL stage's RDDs after its codegen regions, not
the joins and aggregates inside them. `signatures.stage_operators` now reads which operators
each region holds from the formatted plan. Codegen ids repeat across cached plans, so it
keeps the region whose inputs the stage also read. `results/store` was rebuilt from the
raw events: the same 159 runs and signatures, new stage types; the old store is
`results/store-v2`. In the refit (`results/fit/20261206-212931`), the aggregation unit
(four jobs) is selected and join, sort and shuffle-map fall back to reference forms
(fewer than 3 jobs each). Reference-form results are unchanged; with discovered forms,
the join's held-out MAPE went from 5.0% to 2.2% and Sort's from 8.3% to 9.7%.

**Task counts per table.** Spark splits each scan's files separately, so a TPC-DS run
records each table's bytes and file count (`Config.inputs`, the runs table's `inputs`), and
each scan stage records the table it reads (`scan_table`, from its scan's Location in the
plan). On the local q25 runs at SF 1–5, the split rule now predicts all 88 stage
executions; with one size for all tables it mispredicted 5 of 66 at SF 1–4 and took the
fact-table scans for fixed task counts. Jobs reading one input are unchanged: the store,
rebuilt with the new columns, gives the same stage kinds and task counts (the old store is
`results/store-v3`).

**The 8-node smoke batch ran** (`experiments/smoke.py`, lease 7f97c133, 2026-12-07;
ARCHITECTURE.md, Budget plan): 20 of 21 runs succeeded, in 140 minutes and 18.66 SU against
10 SU planned (slow provisioning, and 40 minutes downloading Spark). Full-size runs on 8
machines took 1.3–1.6 minutes for K-Means, logistic regression and Sort, 14 for PageRank
and 0.4 for TPC-DS query 25. Disk, not run time, bounds s_target, so it stays at the
provisional size, and the evaluation is re-costed at about 83 SU for all five jobs instead
of 430. Three runs planned on one machine ran on 3–4: workers left from the 8-machine
runs joined their masters. They were removed from the store, and the next lease is fixed
three ways: each run stops its Spark cluster when it ends, setup no longer shares the run's
time limit (which a short run's setup outlasted), and Spark is uploaded from a local copy
(`chameleon.fetch_spark`) rather than downloaded on the head.

**The target machine type moved to `compute_zen5_grado` at CHI@NCAR** (2026-12-07;
ARCHITECTURE.md, Budget plan): UC had no 8 free `compute_cascadelake_r` nodes for two
days. Every v1 job is profiled again on the new type (`experiments/profiling_lease.py`:
Phase A, Phase B with each configuration twice, sizing at 8%, 25% and 100% on 8 machines,
and a check of the idle GC probes), on an 8-node lease held until 2026-12-09 05:59 UTC.
Fits use the target's runs by default (`fit_store --machine-type`); the UC runs stay in
the store for machine transfer. Phase B's D-optimal design had scaled each candidate by
itself, so it chose by cost alone; it now scales over the candidate grid and counts the
runs a job already has on the target.

**Profiling on the new target ran** (lease 41f8b5d1, 2026-12-08), at 4 executors of 4
cores (one task slot per hardware thread; SMT is off). 164 runs, each on its planned
machine count after 15 that a firewall fault confined to one host were rerun. In-sample
runtime MAPE is 2.6–7% for four jobs and 22% for query 25, which is overpredicted in every
run; peak memory 6–19% (`results/fit/20261208-014427`). Selection now picks a constant GC
form and c0 + log(relu(1 − 1/ρ)) for spill. On review (2026-12-08) the spill form was
approved and GC keeps c0 + c2·log(heap); `forms.reviewed.REVIEWED` records reviews, and
selection puts a reviewed form on top while it stays admissible.

**Query 25's overprediction was the stage noise, not the forms.** Its mean path was
unbiased, but stage noise was centered on the median of a mean-fitted time, with one σ_T
(0.69) set by its noisiest small stages, so the median of 17 summed stages ran 22% high.
Stage noise is now mean-preserving, per stage (shrunk toward the pooled value) and averaged
over a stage's repeats (`forward.stage_noise`, `modular.stage_sigmas`). In-sample MAPE is
2.7–5.3% for all five jobs (`results/fit/20261208-021136`), and median interval widths
fell from 31–157% to 19–92%.

**The evaluation runs are planned** (`experiments/evaluation_lease.py`, for the rest of
lease 41f8b5d1): interpolation at the Phase B grid points no profiling run used, size
extrapolation at 16%, 40% and 100% on 8 machines and 100% on 4, replicates of three
configurations per job, regime runs at 40% and 100% with ρ 1.5 and 3, and a memory sweep
that bisects each job's M_e at full size (40% for PageRank) toward the knee. All are
evaluation runs, at most 104, with a hard stop at 10:45 CST on 2026-12-08 (`--stop-by`).
`experiments/evaluate_splits.py` scores each split against the frozen baselines (or, with
`--rehearse`, profiling runs as stand-ins), and `experiments/figures.py` draws the
figures and tables from its results. A full fit with the PySR search
(`results/fit/20261208-022903`) keeps the reviewed GC and spill forms on top and matches
the fit without it, though neither reviewed form wins a bootstrap resample against PySR's
candidates.

**Evaluation results** (2026-12-08; ARCHITECTURE.md, Budget plan): runtime MAPE on held-out
test runs, TCPP against the best frozen baseline, was 6.5% against 9.2% (interpolation),
12.2% against 19.1% (size extrapolation, 0.64×) and 17.6% against 18.2% (regime
extrapolation). Every interpolation and size target passed; regime missed its 0.5× ratio
and its coverage (69%), the memory sweep its 25% M_req error (39%), and NUTS did not
converge. The gains are on K-Means (13% against 59% extrapolating size), as the evaluation
plan expected for jobs that change regime with scale; on the smooth scalers the baselines
are as good. An investigation of the three misses traced them mainly to profiling runs that
never fill the heap, so full-size GC and disk-cache costs never reach the fit. Three changes
followed, all after scoring and from training runs only: an anchor to the nearest calm
profiling run (`evaluate_splits.py --anchor`), a spill-cost cap (`frozen.CHANGES`), and a
memory requirement bounded below by ρ = 1 and the out-of-memory floor. Re-scored, TCPP is at
4.3%, 11.0% (0.58×) and 11.8% (0.65×), and the memory sweep's error at 17% (a pass). Every
target now passes except the regime ratio; NUTS still does not converge. Figures and tables:
results/evaluation-scores/figures-final (before the investigation: figures-pre-investigation).
No frozen baseline gives intervals or a memory requirement, so baselines for both were added
afterwards, reported only (`experiments/score_added_baselines.py`, `frozen.ADDED_BASELINES`):
jackknife+ and CV+ intervals around Ernest, C3O and KS+, quantile-regression GBMs, the
runtime baselines answering the memory-requirement query, and KS+'s and Ruya's allocations.
TCPP has the lowest interval score in five of six split and outcome pairs (not runtime size
extrapolation, where conformal Ernest's narrow intervals cost less) and the lowest
memory-requirement error, 17% median against KS+'s 18% and 52-55% for the runtime baselines,
which see no slowdown from less memory.

**Baseline audit (findings 1 and 3 fixed).** The black-box GBM, C3O's models and the
generic-functions ablation now see every Tier 0 column (`harness.tier0_columns`). Before,
they saw five settings and missed `f_spark`, which leases 2 and 3 shrank in 94 of 159 runs.
On interpolation over those runs the black box's MAPE fell from 6–17% to 5–12% per job.
`C3OGbm` had been identical to the black box (trees ignore a log of the features); it now
fits runtime rather than its log. Runs record their dataset's name (`dataset`) and fixed
generator settings (`d_*`; ARCHITECTURE.md, Evaluation plan); the store was rebuilt with
them, the old one is `results/store-v4`, and no other column changed.

**Memory over time (audit finding 4).** The listener now emits each executor's memory at
every heartbeat (2 s on leases) and each executor's peak at the end. The store keeps them
in a `memory` table and adds `M_total` (the executors' peaks summed) and `M_driver` to
runs. `harness.KsPlusSegments` is KS+ proper, with segment peaks predicted from input share
and placed in time, and `RuyaMemory(total=True)` models the total need, as Ruya does.
Found on the way: the driver's heartbeats entered the stage peaks, so `M_peak` could be the
driver's memory; locally the driver peaked at 2.3–2.5 times the largest executor. The listener now
leaves the driver out. Leases 1–3's `M_peak` cannot be corrected (it is certainly an
executor's above 8 GiB, the driver's size). Build the listener without sbt:
`SPARK_HOME=... tcpp/collect/listener/build.sh`, which uses the Scala compiler Spark ships.
Tested on the local cluster; no lease has run it.

**GPU runs table (audit finding 5).** The store has a `gpu_runs` table
(`tcpp/collect/gpu_runs.py`): the configuration, step time and memory, and a `ModelSpec`
naming the model exactly enough to rebuild its graph for DNNPerf, TraPPM and GPUMemNet,
with the GPU and PyTorch versions. A training script writes `gpu_metrics.run_result`
per run; `gpu_runs.ingest_result` stores it and `gpu_runs.load_runs` returns the `GpuRuns`
the GPU fit takes. Tested on synthetic results only: no training script writes these
files yet, and the result test that needs PyTorch is skipped without the `gpu` extra.

**Thresholds and success targets are frozen** (`tcpp/eval/frozen.py`; ARCHITECTURE.md,
Evaluation plan, Freeze). A test fails if a discovery threshold changes without a logged
entry. Only evaluation runs started after 2026-12-07 02:15 UTC count as test data, so the 37
held-out runs of leases 2 and 3 are development data. `harness.evaluate(final=True)`
enforces this, and reports each milestone target as passed, failed or not measured.

**Never run against real systems:**

- Spark on more than two machines: the coordination terms have data at `m ∈ {1, 2}` only,
  not from Phase B's `m ∈ {2, 4, 8}` grid.
- Logistic regression, PageRank and TPC-DS query 25 on Chameleon. The lease scripts can
  now prepare their data: `memory_regime.prepare_data` generates every dataset a plan reads
  on each node, building the TPC-DS kit first; node setup installs the kit's build tools.
  It then measures input sizes and key skew into the manifest's `inputs` and `skew`. Ingest
  still reads leases 1–3's single file size. This ran locally with the lease's own
  commands, one run of each new job, and the points data and skew came out identical to
  lease 3's. The smoke batch is the first plan to use them. TPC-DS needs one
  dataset per scale factor (s_target is SF 100, kept after the smoke batch), about
  1.7 × s_target per node for fractions 1–100%.
- Multi-machine GPU training and `B_ic` across machines.
- The `dcgm=True` node setup through `execute_batch`.
- GPU training of real models: the V100 runs trained a small synthetic network with DDP. No
  ResNet, BERT or GPT-2 runs, no FSDP.
- Interference: `interference_fields` and `store.io_rates` fill the `L` columns from measured
  rates, but no node-shared Spark runs exist to fit the β values.
- The loop from design to data: Phase A and B designs become runs in
  `experiments/profiling_lease.py`, but nothing yet turns Phase C's picks into runs or
  triggers a refit once a batch is in the store. `chameleon.ingest_batch` covers the step
  from batch to store rows.

**Known gaps:**

- Query 25's last six stages read under 2 KB at SF 1–4 (its three-fact join is selective),
  so their volume laws rest on near-empty stages.
- Logistic regression's repeated stages run 12–14 times for 10 iterations (L-BFGS line
  searches), so their count is the observed mean, not a job parameter.

- User-memory floors (`profiling.USER_MEMORY_FLOORS`) come from lease 2's 2 GiB runs: K-Means
  failed at 133 and 196 MiB per task, the others never failed. Jobs not run there get
  K-Means' 256 MiB, which may be more than they need.
- Peak memory (ARCHITECTURE.md, Tier 3) is 9% off on training runs and 14.1% on the 37
  development held-out runs, with 84% of them inside their 90% intervals. Identical
  held-out configurations differ by 25–38%, so the 15% target sits near the noise floor;
  the aggregation (18.5%) and Sort (17.7%) are above it.
- Step 2 runs barely raise GC, so no GC form with a `ρ` term survives selection. Selection
  is now stable (GC `c0 + c2·log(heap)`, spill `c0 − c1/ρ`); both drop a reference term
  and were approved on review (2026-12-07).
- The aggregation's deepest-spill held-out runs are overpredicted by 25–41%; its spill cost
  `θ_4` comes from 2.8 GB runs whose spill stayed in the page cache.
- A stage's wait for an earlier sibling's slots is inferred, not measured, for the first two
  leases' runs; the listener records the task times needed from now on.
- Warm-up belongs to whichever of a join's scans runs first, which varies between runs, so
  the per-stage warm-up term only averages it.
- Coordination and remote-shuffle forms are the reference forms until 3 jobs have runs on
  3 machine counts; Spark has run on 1 and 2 machines only.
- K-Means and Sort are underpredicted by 8–15% on two machines at 8–16% of `s_target`, and
  Sort by 9% at 16% on one machine.
- Spill selection is unstable once two-machine runs are included (top form in 25% of
  resamples).
- `s` is bytes on disk, and the experiment measures the input file size with `stat` from the
  next lease on. Lease 2's size (332.05 MiB per file) was inferred from Sort's scans.
- NUTS takes about 5 minutes for 13 runs on 16 cores, not the design's "seconds to a minute".
  It converges (R̂ 1.03), but about 3% of draws diverge. The stiff direction is `θ_2`, `θ_3`
  and the per-run effects, which a run-level shift can trade off against each other.
- Edges found by discovery are reported and logged, but not yet added to the structural
  equations. Discovery is skipped below 30 jobs, the expected v1 setting.
- The residual learner corrects job runtime only, not each Tier 3 node.
- Baselines from their authors' sources (checked December 2026; ARCHITECTURE.md, Evaluation
  plan): C3O's 4,650 runs and GPUMemNet's datasets are fetched by `experiments/external.py`.
  Bellamy is reimplemented in JAX (`tcpp/eval/bellamy.py`; added by
  `harness.all_baselines`, since pretraining takes minutes per algorithm). It misses the
  held-out runs of leases 2 and 3 by 30–63%: they are new contexts at larger inputs, where
  it falls back to its pretrained model. On an interpolation split it misses K-Means and the
  aggregations by 6–9% but Sort by 23% and the join by 38%. DNNPerf (never released) is
  reimplemented in JAX (`tcpp/eval/dnnperf.py`, `harness.gpu_baselines`) on training-step
  graphs traced from each run's model on fake tensors (`tcpp/eval/dnnperf_graph.py`); it is
  checked on synthetic outcomes only, since no GPU runs exist yet. GPUMemNet is ported to
  JAX and retrained on its public data (`tcpp/eval/gpumemnet.py`): it reaches 0.98 (MLP),
  0.84–0.85 (CNN) and 0.85 (transformer) bin accuracy on its test split, as its repository
  reports, and computes its features for our runs' models as its data cleaners did.
  TraPPM is ported to JAX (`tcpp/eval/trappm.py`): its graph autoencoder is reused and its
  regressor, whose training data is gone, is retrained on our runs; with its released
  weights, the port reproduces its own example report exactly. All three compute their
  features for ResNet-50, BERT-base, GPT-2 and MLPerf's RetinaNet, rebuilt from
  torchvision's parts as its reference builds it (`tests/test_gpu_models.py`); TraPPM's
  export of transformers needed opset 14, eager attention and an attention mask, and
  DNNPerf traces RetinaNet with real tensors on the GPU node, since its anchor matching
  depends on values. C3O is ported from its
  code (`harness.C3O`: four models, chosen per job by leave-one-out error). Run beside C3O's
  own modules on C3O's K-Means runs, it gave identical predictions for Ernest, both
  optimistic models and the selector; the GBM differed by at most 0.5%, because C3O sets no
  random seed. Bell, KS+ and Ruya are reimplementations.
- The Spark RAPIDS extension has its transfer term only, as planned for after v1.
- Form discovery needs several jobs per operator type; with the five v1 Spark jobs most units
  will fall back to reference forms. On the design's `m ∈ {2, 4, 8}` grid, the coordination terms
  cannot be told apart, as the simulated runs showed (holding out `m = 8` leaves only two machine
  counts).
- The "free symbolic regression on every node" ablation is not implemented: Tier 1 and 3 nodes
  accept only library forms in the forward pass. The blind Tier 3 search in
  `tcpp/forms/rediscover.py` runs PySR but its equations are only reported, not used.
- GPU stacking mixes point estimates; NUTS runs one form at a time (`fit_gpu_bayes(step_terms=...)`).
- Selecting forms over all GPU step-time subsets takes about 3 s per model.
