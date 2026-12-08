"""Score the test splits of milestones 2-4 on the target: TCPP against the frozen baselines.

Training runs are the target's profiling runs; test runs are its evaluation runs from the
evaluation lease (`experiments/evaluation_lease.py`), told apart by their run ids:

- interpolation: trains on every profiling run; tests on generous runs at up to 8%.
- size: trains on profiling runs at up to 8% of s_target; tests on generous runs above 8%.
- regime: trains on profiling runs whose largest rho is under 1, plus Phase A step 2;
  tests on runs at 16% or more whose largest rho is 1 or more: the shrunk regime runs, the
  memory sweep's runs past rho = 1, and generous runs that crossed it (PageRank at 100%).
- memory_sweep: each job's M_req (`queries.memory_requirement`), fitted on every profiling
  run, against the knee its sweep bracketed (`sweep.json`).

rho is measured: per stage, the tasks it runs at once per executor times its working
set, plus the cache, over the unified pool; for a shrunk run, the larger of its own
demand and that of the generous run of its configuration (`run_pressure`). A run crossed rho = 1
if that is 1 or more or it spilled, since a spilling run's measured working set is capped
by the memory it had. Form discovery runs on
each split's training runs (PySR too unless --no-search); reviewed forms stay on top
(`forms.reviewed`). Each split is scored with `harness.evaluate(final=True)` against the
frozen baselines, which checks that every test run is an evaluation run collected after
the freeze; --rehearse instead scores profiling runs as stand-in test runs (size: above
8%; regime: past rho = 1 at 16% or more; interpolation: a random quarter), not final, to
exercise the code and the figures before the evaluation runs exist.

    uv run python experiments/evaluate_splits.py [--evaluation results/evaluation/<lease>]
        [--splits interpolation size regime memory_sweep] [--no-search] [--no-bellamy]
        [--rehearse]

Writes report.json, scores.csv, verdicts.csv, predictions.csv and sweep.csv to
results/evaluation-scores/<time>/.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from tcpp.collect import store
from tcpp.design import profiling
from tcpp.eval import frozen
from tcpp.eval import harness as hx
from tcpp.fit.data import build_fit_data, build_job
from tcpp.fit.modular import fit_modular
from tcpp.forms import library as lib
from tcpp.forms import symbolic
from tcpp.forms.select import discover
from tcpp.mechanisms import tier2
from tcpp.model import SPARK_RESERVED
from tcpp.query import forward as fwd
from tcpp.query import queries

STORE = Path("results/store")
EVALUATION = Path("results/evaluation")
OUT = Path("results/evaluation-scores")
SPLITS = ("interpolation", "size", "regime", "memory_sweep")
SAMPLES = 400
TRAIN_MAX_FRACTION = 0.08  # the size split's training range
LARGE_FRACTION = 0.16  # the regime split's "large input"
DEFAULT_F_SPARK = 0.6
ITERATION_PARAM = {"kmeans": "max_iter", "kmeans_disk": "max_iter", "pagerank": "iterations"}
_RUN_ID = re.compile(r"(?P<job>[a-z0-9_]+)-(?P<pct>[\d.]+)pct-m(?P<m>\d+)-"
                     r"(?P<memory>gen|rho[\d.]+|me\d+m)")
FAMILIES = {"kmeans": 1, "logreg": 1, "tpcds_q25": 2, "pagerank": 2, "sort": 4}


# Runs and their measured pressure


def describe(runs: pd.DataFrame) -> pd.DataFrame:
    """Add fraction (of s_target) and kind (gen, rho or me) from each run id."""
    parsed = runs["run_id"].str.extract(_RUN_ID)
    return runs.assign(fraction=parsed["pct"].astype(float) / 100.0,
                       kind=parsed["memory"].str.extract(r"^(gen|rho|me)")[0])


def run_demand(runs: pd.DataFrame, stages: pd.DataFrame) -> pd.Series:
    """Each run's largest stage demand on the pool: concurrent tasks x W + C, in bytes."""
    config = runs.set_index("run_id")[["m", "e", "c_e"]]
    rows = stages[stages["run_id"].isin(config.index)].join(config, on="run_id")
    concurrent = tier2.concurrent_tasks(rows["n"].to_numpy(float), rows["c_e"].to_numpy(float),
                                        rows["m"].to_numpy(float), rows["e"].to_numpy(float))
    demand = (concurrent * np.nan_to_num(rows["W_p95"].to_numpy(float))
              + np.nan_to_num(rows["C"].to_numpy(float)))
    by_run = pd.Series(demand, index=rows.index).groupby(rows["run_id"]).max()
    return by_run.reindex(runs["run_id"]).fillna(0.0).set_axis(runs.index)


def pool(runs: pd.DataFrame) -> pd.Series:
    """The unified pool, f_spark (M_e - 300 MB)."""
    return runs["f_spark"].fillna(DEFAULT_F_SPARK) * (runs["M_e"] - SPARK_RESERVED)


def run_pressure(runs: pd.DataFrame, stages: pd.DataFrame) -> pd.Series:
    """Each run's rho: the larger of its own demand and the generous demand, over its pool.

    Under a small pool the listener records what fit, not what was needed: cache that did
    not fit is not counted, and logistic regression's blocks go to disk without spilling.
    So a shrunk run is also measured against the demand of the generous run of its
    configuration (job, input fraction, machines), the largest over replicates, which is
    what its memory was planned from and what the model sees.
    """
    demand = run_demand(runs, stages)
    generous = runs["kind"] == "gen" if "kind" in runs else pd.Series(True, index=runs.index)
    key = ["job_id", "fraction", "m"]
    if all(k in runs for k in key):
        needed = demand[generous].groupby([runs.loc[generous, k] for k in key]).max()
        index = pd.MultiIndex.from_frame(runs[key])
        demand = np.maximum(demand, needed.reindex(index).fillna(0.0).to_numpy())
    return demand / pool(runs)


def load(root: Path) -> dict:
    target = store.Store(root)
    tables = {t: target.load(t) for t in ("runs", "stages", "tasks", "memory")}
    runs = describe(store.on_machine(tables["runs"]).reset_index(drop=True))
    runs["rho_max"] = run_pressure(runs, tables["stages"])
    spilled = tables["stages"].groupby("run_id")["S"].sum()
    runs["spilled"] = runs["run_id"].map(spilled).fillna(0.0) > 0
    # A run that spills records a working set capped by the memory it got, so its rho
    # reads low: PageRank's full-size run spilled 48 GiB at a measured rho of 0.998.
    runs["crossed"] = (runs["rho_max"] >= 1.0) | runs["spilled"]
    runs["family"] = runs["job_id"].map(FAMILIES).fillna(runs["family"])
    return {**tables, "runs": runs}


def splits(runs: pd.DataFrame, rehearse: bool = False, seed: int = 0) -> dict:
    """Split name -> (train, test) on the target's runs (see the module docstring)."""
    train = store.training_runs(runs)
    train = train[train["source"] == store.PROFILING]
    test = runs[frozen.scorable(runs)]
    if rehearse:
        test = train
    out = {}
    generous = test["kind"] == "gen"
    if rehearse:
        inner, outer = hx.interpolation_split(train[train["fraction"] <= TRAIN_MAX_FRACTION],
                                              seed=seed)
        out["interpolation"] = (train.drop(outer.index), outer)
    else:
        out["interpolation"] = (train, test[generous & (test["fraction"] <= TRAIN_MAX_FRACTION)])
    out["size"] = (train[train["fraction"] <= TRAIN_MAX_FRACTION],
                   test[generous & (test["fraction"] > TRAIN_MAX_FRACTION)])
    calm = ~train["crossed"] | (train["phase"] == "A2")
    crossed = test["crossed"] & (test["fraction"] >= LARGE_FRACTION)
    out["regime"] = (train[calm], test[crossed & (test["phase"] != "A2")])
    return out


# TCPP per split


class Tcpp:
    """TCPP fitted per job on a split's training runs, with forms discovered on them."""

    def __init__(self, train: pd.DataFrame, tables: dict, search: bool, seed: int = 0,
                 anchor: bool = False):
        self.posteriors, base = {}, {}
        self.datasets = datasets = {}
        stages, tasks = tables["stages"], tables["tasks"]
        for job_id, rows in train.groupby("job_id"):
            rows = rows.reset_index(drop=True)
            mine = stages[stages["run_id"].isin(rows["run_id"])]
            features = tuple(c[2:] for c in rows if c.startswith(("p_", "d_"))
                             and rows[c].nunique(dropna=True) > 1)
            job = build_job(job_id, rows["family"].iloc[0], rows, mine, features=features,
                            iteration_param=ITERATION_PARAM.get(job_id))
            datasets[job_id] = build_fit_data(job, rows, mine,
                                              tasks[tasks["run_id"].isin(rows["run_id"])])
            base[job_id] = fit_modular(datasets[job_id])
        candidates = {}
        if search:
            for node in (lib.SPILL, lib.GC):
                candidates[node] = symbolic.search(node, list(datasets.values()), base,
                                                   seed=seed)
        self.forms = discover(list(datasets.values()), candidates, seed=seed)
        for job_id, data in datasets.items():
            fit = fit_modular(data, self.forms)
            self.posteriors[job_id] = fwd.Posterior.from_point(data.job, fit.params,
                                                               data.hardware, forms=self.forms)
        self.anchors = self._anchors(train) if anchor else None

    def _anchors(self, train: pd.DataFrame) -> pd.DataFrame:
        """Each calm training run's log runtime residual against the model's P50.

        The abduction step of a counterfactual query: a configuration's own run effect
        (what the parametric forms miss at that s and m) is read off its factual run and
        carried to do(M_e), so the regime model predicts only the change memory makes.
        """
        calm = train[~train["crossed"]].reset_index(drop=True)
        calm = calm[calm["job_id"].isin(list(self.posteriors))]
        residual = np.full(len(calm), np.nan)
        for job_id, rows in calm.groupby("job_id"):
            cfgs = [store.config_from_row(r) for r in rows.to_dict("records")]
            p50 = hx.predict_runs(self.posteriors[job_id], cfgs, SAMPLES)["T"]["p50"]
            residual[rows.index] = np.log(rows["T"].to_numpy(float) / p50)
        return calm.assign(log_residual=residual)[np.isfinite(residual)]

    def anchor_factor(self, row: dict) -> float:
        """exp(mean log residual) of the calm training runs nearest the query: same job,
        machines and job parameters, closest input size in log s. 1 if there are none."""
        if self.anchors is None:
            return 1.0
        c = self.anchors[(self.anchors["job_id"] == row["job_id"])
                         & (self.anchors["m"] == row["m"])]
        params = [k for k in c if k.startswith("p_")]
        for k in params:
            if pd.notna(row.get(k)):
                c = c[np.isclose(c[k].astype(float), float(row[k]))]
        if c.empty:
            return 1.0
        distance = np.abs(np.log(c["s"].to_numpy(float) / float(row["s"])))
        nearest = c[np.isclose(distance, distance.min())]
        return float(np.exp(nearest["log_residual"].mean()))

    def predict(self, test: pd.DataFrame) -> dict:
        """p50, lo and hi of T and M_peak for each test run, in test's order."""
        test = test.reset_index(drop=True)
        out = {k: {q: np.full(len(test), np.nan) for q in ("p50", "lo", "hi")}
               for k in ("T", "M_peak")}
        for job_id, rows in test.groupby("job_id"):
            if job_id not in self.posteriors:
                continue
            records = rows.to_dict("records")
            cfgs = [store.config_from_row(r) for r in records]
            both = hx.predict_runs(self.posteriors[job_id], cfgs, SAMPLES)
            factor = np.array([self.anchor_factor(r) for r in records])
            for k in out:
                for q in out[k]:
                    out[k][q][rows.index] = both[k][q] * (factor if k == "T" else 1.0)
        return out


# Memory baselines


def memory_baselines(tables: dict) -> dict:
    return {"ks_plus": hx.PerJob(hx.KsPlusMemory()),
            "ruya": hx.PerJob(hx.RuyaMemory(total=True)),
            "ks_plus_segments": hx.PerJob(hx.KsPlusSegments(tables["memory"]))}


def score_memory(train, test, observed, baselines) -> dict:
    scores = {}
    for label, model in baselines.items():
        try:
            predicted = model.fit(train).predict(test)
        except (ValueError, np.linalg.LinAlgError) as error:
            print(f"  memory baseline {label} failed: {error}", flush=True)
            continue
        seen = np.isfinite(predicted) & np.isfinite(observed)
        if seen.any():
            scores[label] = {"memory_mape": hx.mape(predicted[seen], observed[seen])}
    return scores


# The memory sweep


def sweep_truth(folders: list[Path]) -> pd.DataFrame:
    """Each job's bracketed knee from its sweep.json, one row per job."""
    rows = []
    for folder in folders:
        path = folder / "sweep.json"
        if not path.exists():
            continue
        for job, entry in json.loads(path.read_text()).items():
            if not entry.get("fraction") or not entry["runs"]:
                continue
            low, high = entry["low_mib"], entry["high_mib"]
            censored = low is None  # within tolerance at the floor: knee <= floor
            rows.append({"job_id": job, "fraction": entry["fraction"],
                         "reference_s": entry["reference_s"], "low_mib": low,
                         "high_mib": high, "censored": censored,
                         "knee_mib": high if censored else float(np.sqrt(low * high)),
                         "runs": len(entry["runs"]), "done": entry.get("done"),
                         "sweep": entry["runs"]})
    return pd.DataFrame(rows)


def score_sweep(model: Tcpp, runs: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """The model's M_req at each job's sweep configuration against its bracketed knee.

    M_req is `queries.memory_requirement`'s answer with the job's user-memory floor, the
    one the sweep started from (`profiling.user_memory_floor`, set from profiling runs);
    bisection_mib is its runtime bisection alone, the answer scored before 2026-12-08.
    """
    rows = []
    for row in truth.to_dict("records"):
        base = runs[(runs["job_id"] == row["job_id"]) & (runs["kind"] == "gen")
                    & np.isclose(runs["fraction"], row["fraction"]) & (runs["m"] == 8)]
        if base.empty or row["job_id"] not in model.posteriors:
            continue
        cfg = store.config_from_row(base.iloc[0].to_dict())
        answer = queries.memory_requirement(
            model.posteriors[row["job_id"]], cfg,
            user_memory_per_task=profiling.user_memory_floor(row["job_id"]))
        predicted = answer.required_bytes / 2**20
        rows.append({**{k: v for k, v in row.items() if k != "sweep"},
                     "predicted_mib": predicted,
                     "bisection_mib": answer.tolerance_bytes / 2**20,
                     "zero_spill_mib": answer.zero_spill_bytes / 2**20,
                     "floor_mib": answer.floor_bytes / 2**20,
                     "error": hx.memory_requirement_error(predicted, row["knee_mib"]),
                     "bisection_error": hx.memory_requirement_error(
                         answer.tolerance_bytes / 2**20, row["knee_mib"]),
                     "within_bracket": (row["low_mib"] or 0) <= predicted <= row["high_mib"]})
    return pd.DataFrame(rows)


# Main


def prediction_rows(name, test, tcpp, baselines) -> pd.DataFrame:
    frame = test.reset_index(drop=True)[["run_id", "job_id", "family", "fraction", "kind",
                                         "s", "m", "M_e", "f_spark", "rho_max", "spilled",
                                         "T", "M_peak",
                                         "source"]].copy()
    frame.insert(0, "split", name)
    for k in ("T", "M_peak"):
        for q in ("p50", "lo", "hi"):
            frame[f"{k}_{q}"] = tcpp[k][q]
    for label, values in baselines.items():
        frame[label] = values
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", default=str(STORE))
    parser.add_argument("--evaluation", nargs="*", default=None,
                        help="evaluation lease results folders, for sweep.json")
    parser.add_argument("--splits", nargs="*", default=list(SPLITS), choices=SPLITS)
    parser.add_argument("--no-search", action="store_true")
    parser.add_argument("--no-bellamy", action="store_true",
                        help="skip Bellamy (not final: the frozen set includes it)")
    parser.add_argument("--rehearse", action="store_true")
    parser.add_argument("--anchor", action="store_true",
                        help="carry each configuration's calm-run residual to its queries")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = OUT / (datetime.now().strftime("%Y%m%d-%H%M%S") + ("-rehearse" if args.rehearse
                                                             else ""))
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    clock = lambda: f"[{time.time() - started:.0f}s]"  # noqa: E731
    tables = load(Path(args.store))
    runs = tables["runs"]
    final = not args.rehearse and not args.no_bellamy
    corpus = None
    if not args.no_bellamy:
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        import external
        corpus = external.c3o_corpus()

    report, score_rows, verdict_rows, predictions = {}, [], [], []
    for name, (train, test) in splits(runs, args.rehearse, args.seed).items():
        if name not in args.splits:
            continue
        print(f"{clock()} {name}: {len(train)} training runs, {len(test)} test runs "
              f"({test.groupby('job_id').size().to_dict()})", flush=True)
        if test.empty:
            continue
        model = Tcpp(train, tables, search=not args.no_search, seed=args.seed,
                     anchor=args.anchor)
        print(f"{clock()} {name}: TCPP fitted", flush=True)
        baselines = (hx.frozen_baselines(corpus) if corpus is not None else
                     {k: v for k, v in hx.default_baselines().items() if k in frozen.BASELINES})
        baselines.update(hx.reported_baselines())
        predicted = model.predict(test)
        result = hx.evaluate(name, train.reset_index(drop=True), test.reset_index(drop=True),
                             lambda _t, p=predicted: p, baselines, final=final)
        observed_memory = test["M_peak"].to_numpy(float)
        result.scores.update(score_memory(train, test, observed_memory,
                                          memory_baselines(tables)))
        baseline_predictions = {}
        for label, fitted in baselines.items():
            try:
                baseline_predictions[label] = np.asarray(fitted.predict(test), float)
            except Exception as error:  # noqa: BLE001 - one baseline must not stop the rest
                print(f"  {label} predict failed: {error}", flush=True)
        for label, fitted in memory_baselines(tables).items():
            try:
                baseline_predictions[f"M_{label}"] = fitted.fit(train).predict(test)
            except Exception as error:  # noqa: BLE001
                print(f"  {label} failed: {error}", flush=True)
        predictions.append(prediction_rows(name, test, predicted, baseline_predictions))
        if not final:
            result.verdicts = [v for milestone in sorted({t.milestone for t in frozen.TARGETS})
                               for v in frozen.check(milestone, name, result.scores)]
        report[name] = {"train": len(train), "test": len(test), "final": final,
                        "scores": result.scores,
                        "per_job": per_job(predictions[-1], list(result.scores))}
        for label, metrics in result.scores.items():
            score_rows.append({"split": name, "model": label, **metrics})
        for verdict in result.verdicts:
            verdict_rows.append({"split": name, "milestone": verdict.target.milestone,
                                 "metric": verdict.target.metric, "value": verdict.value,
                                 "low": verdict.target.low, "high": verdict.target.high,
                                 "passed": verdict.passed, "final": final})
        print(f"{clock()} {name}: " + ", ".join(
            f"{label} {metrics['mape']:.3f}" for label, metrics in result.scores.items()
            if "mape" in metrics), flush=True)

    if "memory_sweep" in args.splits:
        folders = [Path(f) for f in args.evaluation] if args.evaluation else sorted(
            p for p in EVALUATION.glob("*") if (p / "sweep.json").exists())
        truth = sweep_truth(folders)
        if not truth.empty:
            train = store.training_runs(runs)
            model = Tcpp(train[train["source"] == store.PROFILING], tables,
                         search=not args.no_search, seed=args.seed)
            swept = score_sweep(model, runs, truth)
            swept.to_csv(out / "sweep.csv", index=False)
            truth.to_json(out / "sweep_runs.json", orient="records", indent=2)
            median = float(swept["error"].median()) if len(swept) else float("nan")
            report["memory_sweep"] = {"median_m_req_error": median,
                                      "jobs": swept.drop(columns=[], errors="ignore")
                                      .to_dict("records")}
            for v in frozen.check(3, "memory_sweep",
                                  {"tcpp": {"median_m_req_error": median}}):
                verdict_rows.append({"split": "memory_sweep", "milestone": 3,
                                     "metric": v.target.metric, "value": v.value,
                                     "low": v.target.low, "high": v.target.high,
                                     "passed": v.passed, "final": not args.rehearse})
            print(f"{clock()} memory sweep: median M_req error {median:.3f}", flush=True)
        else:
            print(f"{clock()} memory sweep: no sweep.json with runs", flush=True)

    pd.DataFrame(score_rows).to_csv(out / "scores.csv", index=False)
    pd.DataFrame(verdict_rows).to_csv(out / "verdicts.csv", index=False)
    if predictions:
        pd.concat(predictions, ignore_index=True).to_csv(out / "predictions.csv", index=False)
    (out / "report.json").write_text(json.dumps(
        {"args": vars(args), "splits": report}, indent=2, default=float))
    with pd.option_context("display.width", 200, "display.max_columns", None):
        if score_rows:
            print(pd.DataFrame(score_rows).to_string(index=False, float_format="{:.3f}".format))
        if verdict_rows:
            print(pd.DataFrame(verdict_rows).to_string(index=False,
                                                       float_format="{:.3f}".format))
    print(f"{clock()} results in {out}")


def per_job(frame: pd.DataFrame, labels: list[str]) -> dict:
    """Runtime MAPE per job for TCPP and each baseline, and TCPP's coverage."""
    out = {}
    for job_id, rows in frame.groupby("job_id"):
        T = rows["T"].to_numpy(float)
        entry = {"n": len(rows), "tcpp": hx.mape(rows["T_p50"], T),
                 "coverage": hx.coverage(rows["T_lo"], rows["T_hi"], T),
                 "memory_mape": hx.mape(rows["M_peak_p50"], rows["M_peak"])}
        for label in labels:
            if label in rows and rows[label].notna().all():
                entry[label] = hx.mape(rows[label], T)
        out[job_id] = entry
    return out


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        main()
