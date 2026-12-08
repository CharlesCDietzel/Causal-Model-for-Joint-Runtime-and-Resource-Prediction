"""Score the baselines added after the freeze: 90% intervals and the memory requirement.

    uv run python experiments/score_added_baselines.py \\
        --tcpp results/evaluation-scores/20261208-131614 \\
               results/evaluation-scores/20261208-131617 \\
               results/evaluation-scores/20261208-130844 \\
        --sweep results/evaluation-scores/20261208-130857

No frozen baseline gives intervals or answers the memory-requirement query, so these were
added on 2026-12-08, after every test split was scored (`frozen.ADDED_BASELINES`). They
are reported beside TCPP, never chosen as a split's best baseline.

TCPP is not refitted: its intervals come from the scoring runs' predictions.csv and its
memory requirements from the sweep's sweep.csv. The baselines are fitted to the same
training runs (`evaluate_splits.splits`; the sweep's model trains on every profiling run)
and scored on the same test runs:

- Intervals, runtime: jackknife+ around Ernest, 10-fold CV+ around C3O, LightGBM quantile
  regression on the black-box GBM's features. Peak memory: jackknife+ around KS+, quantile
  regression. Each is scored on coverage, median relative width and the relative interval
  score (`harness.interval_scores`).
- Memory requirement, at each swept job's generous configuration on 8 machines: the runtime
  baselines answer TCPP's query (`harness.baseline_memory_requirement`), with the same
  user-memory floor; Ruya and KS+ allocate their predicted memory, never below the floor.

Writes results/evaluation-scores/<time>-added/.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_splits as es  # noqa: E402

from tcpp.collect import store  # noqa: E402
from tcpp.eval import frozen  # noqa: E402
from tcpp.eval import harness as hx  # noqa: E402

MiB = 2**20


def interval_models(n_jobs: int) -> dict[str, tuple[str, object]]:
    """Label -> (outcome column, interval baseline)."""
    made = {
        "conformal_ernest": ("T", hx.PerJob(hx.Conformal(hx.Ernest()))),
        "conformal_c3o": ("T", hx.PerJob(hx.Conformal(hx.C3O(), folds=hx.CONFORMAL_FOLDS,
                                                      n_jobs=n_jobs))),
        "quantile_gbm": ("T", hx.QuantileGbm()),
        "conformal_ks_plus": ("M_peak", hx.PerJob(hx.Conformal(hx.KsPlusMemory(),
                                                               target="M_peak"))),
        "quantile_gbm_memory": ("M_peak", hx.QuantileGbm(target="M_peak")),
    }
    assert tuple(made) == frozen.ADDED_BASELINES
    return made


def score_intervals(name, train, test, tcpp, n_jobs, clock) -> tuple[list, pd.DataFrame]:
    """Score rows and per-run intervals for TCPP and each interval baseline on one split."""
    test = test.reset_index(drop=True)
    mine = tcpp.set_index("run_id").loc[test["run_id"]].reset_index()
    per_run = test[["run_id", "job_id", "fraction", "kind", "T", "M_peak"]].copy()
    per_run.insert(0, "split", name)
    rows = []

    def add(label, outcome, interval):
        observed = test[outcome].to_numpy(float)
        seen = np.isfinite(observed) & np.isfinite(interval["p50"])
        scores = hx.interval_scores(*(np.asarray(interval[q], float)[seen]
                                      for q in ("p50", "lo", "hi")), observed[seen])
        scores["coverage_p"] = frozen.coverage_p(scores["coverage"], int(seen.sum()))
        rows.append({"split": name, "outcome": outcome, "model": label, **scores})
        for q in ("p50", "lo", "hi"):
            per_run[f"{outcome}_{label}_{q}"] = interval[q]

    for outcome in ("T", "M_peak"):
        add("tcpp", outcome, {q: mine[f"{outcome}_{q}"].to_numpy(float)
                              for q in ("p50", "lo", "hi")})
    for label, (outcome, model) in interval_models(n_jobs).items():
        fitted = model.fit(train.reset_index(drop=True))
        add(label, outcome, fitted.predict_interval(test))
        print(f"{clock()} {name}: {label} scored", flush=True)
    return rows, per_run


def sweep_rows(runs: pd.DataFrame, truth: pd.DataFrame, samples: pd.DataFrame) -> list[dict]:
    """Every baseline's memory requirement at each swept job against its knee.

    ``samples`` is the memory table, which KS+ segments reads.
    """
    train = store.training_runs(runs)
    train = train[train["source"] == store.PROFILING].reset_index(drop=True)
    runtime = {"ernest": hx.PerJob(hx.Ernest()), "bell": hx.PerJob(hx.Bell()),
               "c3o": hx.C3O(), "c3o_gbm": hx.C3OGbm(), "black_box_gbm": hx.BlackBoxGbm()}
    memory = {"ks_plus": hx.PerJob(hx.KsPlusMemory()),
              "ruya": hx.PerJob(hx.RuyaMemory(total=True)),
              "ks_plus_segments": hx.PerJob(hx.KsPlusSegments(samples))}
    fitted = {label: model.fit(train) for label, model in {**runtime, **memory}.items()}
    out = []
    for job in truth.to_dict("records"):
        base = runs[(runs["job_id"] == job["job_id"]) & (runs["kind"] == "gen")
                    & np.isclose(runs["fraction"], job["fraction"]) & (runs["m"] == 8)]
        config = base.iloc[[0]].reset_index(drop=True)
        floor = float(job["floor_mib"]) * MiB
        answers = {"tcpp": job["predicted_mib"] * MiB,
                   "tcpp_bisection_only": job["bisection_mib"] * MiB}
        for label in runtime:
            answers[label] = hx.baseline_memory_requirement(fitted[label], config, floor)
        for label in memory:
            answers[label] = max(float(fitted[label].predict(config)[0]), floor)
        for label, answer in answers.items():
            out.append({"job_id": job["job_id"], "model": label,
                        "kind": ("tcpp" if label.startswith("tcpp") else
                                 "runtime scan" if label in runtime else "allocation"),
                        "predicted_mib": answer / MiB, "knee_mib": job["knee_mib"],
                        "low_mib": job["low_mib"], "high_mib": job["high_mib"],
                        "censored": job["censored"], "floor_mib": job["floor_mib"],
                        "error": hx.memory_requirement_error(answer / MiB, job["knee_mib"])})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", default=str(es.STORE))
    parser.add_argument("--tcpp", nargs="+", required=True,
                        help="scoring folders whose predictions.csv holds TCPP's intervals")
    parser.add_argument("--sweep", required=True, help="scoring folder with sweep.csv")
    parser.add_argument("--jobs", type=int, default=11, help="processes for CV+ refits")
    args = parser.parse_args()
    out = es.OUT / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-added")
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    clock = lambda: f"[{time.time() - started:.0f}s]"  # noqa: E731

    tables = es.load(Path(args.store))
    runs = tables["runs"]
    tcpp = pd.concat([pd.read_csv(Path(f) / "predictions.csv") for f in args.tcpp],
                     ignore_index=True)
    score_table, per_runs = [], []
    for name, (train, test) in es.splits(runs).items():
        theirs = tcpp[tcpp["split"] == name]
        if set(theirs["run_id"]) != set(test["run_id"]):
            raise SystemExit(f"{name}: TCPP's predictions are for other test runs "
                             f"({len(theirs)} against {len(test)})")
        print(f"{clock()} {name}: {len(train)} training runs, {len(test)} test runs",
              flush=True)
        rows, per_run = score_intervals(name, train, test, theirs, args.jobs, clock)
        score_table += rows
        per_runs.append(per_run)
    scores = pd.DataFrame(score_table)
    scores.to_csv(out / "intervals.csv", index=False)
    pd.concat(per_runs, ignore_index=True).to_csv(out / "interval_predictions.csv",
                                                  index=False)

    truth = pd.read_csv(Path(args.sweep) / "sweep.csv")
    sweep = pd.DataFrame(sweep_rows(runs, truth, tables["memory"]))
    sweep.to_csv(out / "sweep_baselines.csv", index=False)
    medians = sweep.groupby("model", sort=False)["error"].median()
    print(f"{clock()} memory sweep scored", flush=True)

    (out / "report.json").write_text(json.dumps({
        "args": vars(args), "added_on": frozen.ADDED_BASELINES_ON,
        "intervals": score_table,
        "memory_requirement_median_error": medians.to_dict(),
        "memory_requirement": sweep.to_dict("records")}, indent=2, default=float))
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(scores.to_string(index=False, float_format="{:.3f}".format))
        print(sweep.pivot(index="model", columns="job_id", values="predicted_mib")
              .round(0).assign(median_error=medians).to_string())
    print(f"{clock()} results in {out}")


if __name__ == "__main__":
    main()
