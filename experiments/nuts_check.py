"""The NUTS fit's convergence on the target, against milestone 2's frozen "fit" targets.

Per job, on the target's profiling runs, with forms discovered on them (no PySR search;
the reviewed forms stay on top): `bayes.fit_bayes`, 4 chains of 1,000 draws after 500 of
warm-up, one host device per chain. Reports the largest R-hat, the smallest bulk effective
sample size and the share of divergent draws, per job and over all jobs, and the verdicts
of `frozen.TARGETS` (milestone 2, split "fit").

    uv run python experiments/nuts_check.py [--jobs kmeans sort] [--samples 1000]

Writes results/nuts/<time>/nuts.json.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpyro

numpyro.set_host_device_count(4)

import evaluate_splits as es  # noqa: E402

from tcpp.collect import store  # noqa: E402
from tcpp.eval import frozen  # noqa: E402
from tcpp.fit.bayes import fit_bayes  # noqa: E402
from tcpp.fit.modular import fit_modular  # noqa: E402

OUT = Path("results/nuts")
CHAINS = 4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", default=str(es.STORE))
    parser.add_argument("--jobs", nargs="*")
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--samples", type=int, default=1000)
    args = parser.parse_args()
    out = OUT / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    tables = es.load(Path(args.store))
    train = store.training_runs(tables["runs"])
    train = train[train["source"] == store.PROFILING]
    if args.jobs:
        train = train[train["job_id"].isin(args.jobs)]
    model = es.Tcpp(train, tables, search=False)
    results = {}
    for job_id, data in model.datasets.items():
        fit = fit_modular(data, model.forms)
        post = fit_bayes(data, fit, num_warmup=args.warmup, num_samples=args.samples,
                         num_chains=CHAINS)
        d = post.diagnostics
        results[job_id] = {"max_rhat": d["max_r_hat"], "min_ess": d["min_n_eff"],
                           "divergent_share": d["divergences"] / (CHAINS * args.samples),
                           "runs": data.n_runs}
        print(f"[{time.time() - started:.0f}s] {job_id}: " + ", ".join(
            f"{k} {v:.3f}" for k, v in results[job_id].items()), flush=True)
        (out / "nuts.json").write_text(json.dumps(results, indent=2))
    overall = {"max_rhat": max(r["max_rhat"] for r in results.values()),
               "min_ess": min(r["min_ess"] for r in results.values()),
               "divergent_share": max(r["divergent_share"] for r in results.values())}
    verdicts = [{"metric": v.target.metric, "value": v.value, "passed": v.passed}
                for v in frozen.check(2, "fit", {"tcpp": overall})]
    (out / "nuts.json").write_text(json.dumps(
        {"jobs": results, "overall": overall, "verdicts": verdicts,
         "args": vars(args)}, indent=2))
    for v in verdicts:
        print(f"{v['metric']}: {v['value']:.3f} {'pass' if v['passed'] else 'miss'}")
    print(f"results in {out}")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
