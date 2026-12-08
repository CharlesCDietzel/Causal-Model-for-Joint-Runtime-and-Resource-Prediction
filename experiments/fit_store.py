"""Fit each job in the store, then run functional-form discovery and refit with its forms.

Training uses `store.training_runs` only: evaluation runs never reach a fit, the PySR
search or form selection. They are scored afterwards, under the reference forms and
under the discovered ones, as held-out predictions.

    uv run python experiments/fit_store.py [--store results/store] [--no-search]
        [--niterations 40] [--bootstrap N]

Runtime and peak memory are both scored. Writes report.json, predictions.csv and forms.csv
to results/fit/<time>/.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from tcpp.collect import store
from tcpp.eval.harness import coverage, mape, median_ape, predict_runs
from tcpp.fit.data import FitData, build_fit_data, build_job
from tcpp.fit.modular import ModularFit, fit_modular
from tcpp.forms import library as lib
from tcpp.forms import symbolic
from tcpp.forms.catalog import REFERENCE, Forms
from tcpp.forms.rediscover import library_report
from tcpp.forms.select import BOOTSTRAP, discover
from tcpp.query.forward import Posterior, run

STORE = Path("results/store")
OUT = Path("results/fit")
# The job parameter that counts a repeated stage's executions. Logistic regression has none:
# L-BFGS evaluates the loss once or more per iteration (12-14 passes for max_iter = 10), so
# its repeated stages keep their observed mean count.
ITERATION_PARAM = {"kmeans": "max_iter", "kmeans_disk": "max_iter", "pagerank": "iterations"}
SAMPLES = 400


def job_features(runs: pd.DataFrame) -> tuple[str, ...]:
    """The p_ and d_ columns that vary across a job's runs; a constant one is not a feature."""
    names = []
    for column in runs:
        if column.startswith(("p_", "d_")) and runs[column].nunique(dropna=True) > 1:
            names.append(column[2:])
    return tuple(names)


def load(root: Path, machine_type: str | None = store.TARGET_MACHINE_TYPE) -> dict[str, tuple]:
    """Per job: (training FitData, evaluation runs), on one machine type (None: all).

    A job is fitted per machine type: its runs on other types are another machine's
    history, for the machine-transfer split, not training data for the target.
    """
    target = store.Store(root)
    runs, stages, tasks = (target.load(t) for t in ("runs", "stages", "tasks"))
    runs = store.on_machine(runs, machine_type)
    jobs = {}
    for job_id, rows in runs.groupby("job_id"):
        train = store.training_runs(rows)
        held_out = rows[rows["source"] == store.EVALUATION].reset_index(drop=True)
        mine = stages[stages["run_id"].isin(train["run_id"])]
        job = build_job(job_id, train["family"].iloc[0], train, mine,
                        features=job_features(train), iteration_param=ITERATION_PARAM.get(job_id))
        data = build_fit_data(job, train, mine, tasks[tasks["run_id"].isin(train["run_id"])])
        jobs[job_id] = (data, held_out, stages)
    return jobs


def plans(stages: pd.DataFrame, run_ids) -> list[list[str]]:
    """The runs of each distinct stage set, largest first.

    A job's stages are the union over its runs, and every run is predicted to run all of
    them, so runs under different physical plans are predicted under both at once.
    """
    mine = stages[stages["run_id"].isin(run_ids)]
    groups: dict[frozenset, list[str]] = {}
    for run_id, rows in mine.groupby("run_id"):
        groups.setdefault(frozenset(rows["stage_signature"]), []).append(run_id)
    return sorted(groups.values(), key=len, reverse=True)


def observed_spill(stages: pd.DataFrame, run_ids) -> np.ndarray:
    return stages.groupby("run_id")["S"].sum().reindex(run_ids).to_numpy(float)


def score(data: FitData, fit: ModularFit, held_out: pd.DataFrame, stages: pd.DataFrame,
          forms: Forms, label: str) -> tuple[dict, pd.DataFrame]:
    """Training and held-out errors of one fit, and its per-run predictions."""
    post = Posterior.from_point(data.job, fit.params, data.hardware, forms=forms)
    rows, summary = [], {}
    for split, run_ids, cfgs, T in (
        ("train", data.run_ids, data.cfgs, data.T),
        ("evaluation", held_out["run_id"].tolist(),
         [store.config_from_row(r) for r in held_out.to_dict("records")],
         held_out["T"].to_numpy(float)),
    ):
        if not cfgs:
            continue
        both = predict_runs(post, cfgs, SAMPLES)
        predicted, memory = both["T"], both["M_peak"]
        point = run(post, cfgs, n_samples=1, noise=False)
        spill = point["S_total"][:, 0]
        frame = held_out if split == "evaluation" else None
        M = (frame["M_peak"].to_numpy(float) if frame is not None else data.M_peak)
        seen = np.isfinite(M) & (M > 0)
        summary[split] = {
            "runs": len(cfgs),
            "mape": mape(predicted["p50"], T),
            "median_ape": median_ape(predicted["p50"], T),
            "coverage": coverage(predicted["lo"], predicted["hi"], T),
            "memory_runs": int(seen.sum()),
            "memory_mape": mape(memory["p50"][seen], M[seen]) if seen.any() else None,
            "memory_coverage": (coverage(memory["lo"][seen], memory["hi"][seen], M[seen])
                                if seen.any() else None),
        }
        observed_S = observed_spill(stages, run_ids)
        for i, run_id in enumerate(run_ids):
            cfg = cfgs[i]
            rows.append({
                "forms": label, "split": split, "job_id": data.job.job_id, "run_id": run_id,
                "s": cfg.s, "m": cfg.m, "M_e": cfg.M_e, "f_spark": cfg.f_spark, "T": T[i],
                "T_p50": predicted["p50"][i], "T_lo": predicted["lo"][i],
                "T_hi": predicted["hi"][i], "S": observed_S[i], "S_pred": spill[i],
                "M_peak": M[i], "M_peak_p50": memory["p50"][i],
                "M_peak_lo": memory["lo"][i], "M_peak_hi": memory["hi"][i],
            })
    diagnostics = {k: v for k, v in fit.diagnostics.items()
                   if k in ("stages_over_mape_limit", "implausible_theta1")}
    diagnostics["memory_base"] = {
        "M_base": float(fit.params["M_base"]), "M_garbage": float(fit.params["M_garbage"]),
        "beta_garbage": float(fit.params["beta_garbage"]),
        "gamma_garbage": float(fit.params["gamma_garbage"]),
        "M_cap_offset": float(fit.params["M_cap_offset"]),
        "sigma_M": float(fit.params["sigma_M"]),
        "capped_runs": fit.diagnostics.get("memory_capped_runs", 0),
        **{f"sigma_M_{k}": v for k, v in fit.diagnostics.get("memory_sigma", {}).items()},
        "measured": bool(np.isfinite(data.M_base_measured).any())}
    return {**summary, **diagnostics}, pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", default=str(STORE))
    parser.add_argument("--no-search", action="store_true",
                        help="skip PySR: regime selection sees the seed expressions only")
    parser.add_argument("--niterations", type=int, default=40)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--machine-type", default=store.TARGET_MACHINE_TYPE,
                        help="fit runs on this machine type only; 'all' for every type")
    args = parser.parse_args()
    out = OUT / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    clock = lambda: f"{time.time() - started:.0f}s"  # noqa: E731

    jobs = load(Path(args.store), None if args.machine_type == "all" else args.machine_type)
    datasets = [data for data, _, _ in jobs.values()]
    report: dict = {"store": args.store, "jobs": {}, "args": vars(args)}
    for job_id, (data, held_out, stages) in jobs.items():
        report["jobs"][job_id] = {
            "train_runs": data.n_runs, "evaluation_runs": len(held_out),
            "stages": len(data.job.stages), "features": list(data.job.features),
            "spilling_rows": int((data.S > 0).sum()),
            "plans": plans(stages, data.run_ids),
        }
        print(f"{job_id}: {data.n_runs} training runs, {len(held_out)} held out, "
              f"{len(data.job.stages)} stages, features {data.job.features}", flush=True)
        if len(report["jobs"][job_id]["plans"]) > 1:
            minor = [r for group in report["jobs"][job_id]["plans"][1:] for r in group]
            print(f"warning: {job_id}'s runs ran {len(report['jobs'][job_id]['plans'])} "
                  f"different stage sets; outside the largest: {minor}", flush=True)

    predictions = []
    base = {}
    for job_id, (data, held_out, stages) in jobs.items():
        base[job_id] = fit_modular(data)
        summary, frame = score(data, base[job_id], held_out, stages, REFERENCE, "reference")
        report["jobs"][job_id]["reference"] = summary
        predictions.append(frame)
    print(f"[{clock()}] reference fits done", flush=True)

    candidates: dict[str, list] = {}
    if not args.no_search:
        for node in (lib.SPILL, lib.GC):
            found = symbolic.search(node, datasets, base, seed=args.seed,
                                    niterations=args.niterations)
            candidates[node] = found
            print(f"[{clock()}] PySR {node}: {len(found)} candidates", flush=True)
    report["pysr_candidates"] = {k: [e.text for e in v] for k, v in candidates.items()}

    forms = discover(datasets, candidates, seed=args.seed, bootstrap=args.bootstrap)
    print(f"[{clock()}] discovery done", flush=True)
    table = library_report(forms)
    table["top_frequency"] = [u.top.frequency for u in forms.units]
    table["instances"] = [u.instances for u in forms.units]
    table["reason"] = [u.reason for u in forms.units]
    table["retained"] = [" | ".join(f.label for f in u.forms) for u in forms.units]
    table.to_csv(out / "forms.csv", index=False)
    report["forms_notes"] = list(forms.notes)

    for job_id, (data, held_out, stages) in jobs.items():
        fit = fit_modular(data, forms)
        summary, frame = score(data, fit, held_out, stages, forms, "discovered")
        report["jobs"][job_id]["discovered"] = summary
        predictions.append(frame)
    print(f"[{clock()}] refits done", flush=True)

    pd.concat(predictions, ignore_index=True).to_csv(out / "predictions.csv", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))

    with pd.option_context("display.width", 250, "display.max_columns", None,
                           "display.max_colwidth", 90):
        print(table[["node", "op_type", "fallback", "instances", "reference_on_top",
                     "top_form", "top_frequency", "forms"]].to_string(index=False))
    for note in forms.notes:
        print("note:", note)
    rows = []
    for job_id, entry in report["jobs"].items():
        for label in ("reference", "discovered"):
            for split in ("train", "evaluation"):
                if split in entry.get(label, {}):
                    rows.append({"job": job_id, "forms": label, "split": split,
                                 **entry[label][split]})
    print(pd.DataFrame([{"job": job_id, **entry["reference"]["memory_base"]}
                        for job_id, entry in report["jobs"].items()]).to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False, float_format="{:.3f}".format))
    print(f"[{clock()}] results in {out}")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        main()
