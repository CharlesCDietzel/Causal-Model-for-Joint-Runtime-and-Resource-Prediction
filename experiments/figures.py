"""Figures and tables for the presentation and report, from `evaluate_splits.py`'s results.

    uv run python experiments/figures.py results/evaluation-scores/<time> [<time> ...]
        [--out DIR] [--store results/store]

Splits scored in separate runs of evaluate_splits.py are combined, a later folder's
splits replacing an earlier one's. Writes PNGs (200 dpi, light background) and
slide-ready Markdown tables to <last results>/figures/ or --out:

- mape_by_split.png: runtime MAPE per split for TCPP and each baseline, with each split's
  target.
- size_by_job.png: per job, runtime against input size on 8 machines: training runs, test
  runs, TCPP's median and 90% interval, and the best baseline's prediction.
- predicted_vs_observed.png: TCPP and the best baseline per split, log-log.
- per_job_mape.png: per-job runtime MAPE in each split, TCPP against the best baseline.
- regime.png: test runs' slowdown over the generous run of the same configuration
  against measured rho, observed and as TCPP predicts it.
- memory.png: peak executor memory, TCPP against KS+ and Ruya, predicted against observed.
- coverage.png: 90%-interval coverage of runtime and peak memory per split, with the
  binomial test's acceptance band.
- sweep.png: each job's sweep runs, runtime over the reference against M_e, the measured
  bracket and TCPP's M_req.
- scores.md, verdicts.md: the tables.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binom  # noqa: E402

from tcpp.collect import store  # noqa: E402

# The reference categorical palette (dataviz skill, references/palette.md), light mode,
# in fixed order: a model keeps its color in every figure.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
         "#ec4647"]
MODELS = ["tcpp", "ernest", "bell", "c3o", "bellamy", "black_box_gbm", "c3o_gbm",
          "c3o_optimistic"]
COLOR = dict(zip(MODELS, SLOTS, strict=True))
MEMORY_MODELS = {"tcpp": SLOTS[0], "ks_plus": SLOTS[1], "ruya": SLOTS[2],
                 "ks_plus_segments": SLOTS[3]}
NAMES = {"tcpp": "TCPP", "ernest": "Ernest", "bell": "Bell", "c3o": "C3O",
         "bellamy": "Bellamy", "black_box_gbm": "Black-box GBM", "c3o_gbm": "C3O GBM",
         "c3o_optimistic": "C3O optimistic", "ks_plus": "KS+", "ruya": "Ruya",
         "ks_plus_segments": "KS+ segments"}
JOBS = {"kmeans": "K-Means", "logreg": "Logistic regression", "tpcds_q25": "TPC-DS q25",
        "pagerank": "PageRank", "sort": "Sort"}
SPLITS = {"interpolation": "Interpolation", "size": "Size extrapolation",
          "regime": "Regime extrapolation"}
TARGETS = {"interpolation": 0.10, "size": 0.20, "regime": 0.25}
FROZEN = ("ernest", "bell", "c3o", "bellamy", "black_box_gbm")
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
    })


def plain_log(ax, axes: str = "xy") -> None:
    """Log axes labeled with plain numbers (1, 2, 5, 10, ...), minor ticks unlabeled."""
    for name in axes:
        axis = ax.xaxis if name == "x" else ax.yaxis
        axis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
        axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def best_baseline(scores: pd.DataFrame, split: str) -> str | None:
    rows = scores[(scores["split"] == split) & scores["model"].isin(FROZEN)].dropna(
        subset=["mape"])
    return None if rows.empty else rows.sort_values("mape")["model"].iloc[0]


def mape_by_split(scores: pd.DataFrame, out: Path) -> None:
    splits = [s for s in SPLITS if s in set(scores["split"])]
    models = [m for m in ("tcpp", *FROZEN) if m in set(scores["model"])]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    width = 0.8 / len(models)
    for j, model in enumerate(models):
        values = [scores.loc[(scores["split"] == s) & (scores["model"] == model),
                             "mape"].mean() * 100 for s in splits]
        x = np.arange(len(splits)) + (j - (len(models) - 1) / 2) * width
        bars = ax.bar(x, values, width * 0.9, color=COLOR[model], label=NAMES[model])
        if model == "tcpp":
            for bar, value in zip(bars, values, strict=True):
                if np.isfinite(value):
                    ax.annotate(f"{value:.0f}%", (bar.get_x() + bar.get_width() / 2, value),
                                xytext=(0, 3), textcoords="offset points", ha="center",
                                fontsize=9, color=INK, fontweight="bold")
    for i, split in enumerate(splits):
        target = TARGETS[split] * 100
        ax.plot([i - 0.45, i + 0.45], [target, target], color=INK, linewidth=1,
                linestyle="--")
        ax.annotate(f"target {target:.0f}%", (i - 0.45, target), xytext=(0, 3),
                    textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_xticks(range(len(splits)), [SPLITS[s] for s in splits])
    ax.set_ylabel("Runtime MAPE (%)")
    ax.set_yscale("log")
    plain_log(ax, "y")
    ax.legend(ncol=min(len(models), 6), loc="upper left", fontsize=8.5)
    ax.set_title("Runtime error on held-out test runs, by split (lower is better)")
    fig.savefig(out / "mape_by_split.png")
    plt.close(fig)


def size_by_job(predictions: pd.DataFrame, scores: pd.DataFrame, runs: pd.DataFrame,
                out: Path) -> None:
    test = predictions[predictions["split"] == "size"]
    if test.empty:
        return
    best = best_baseline(scores, "size")
    jobs = [j for j in JOBS if j in set(test["job_id"])]
    fig, axes = plt.subplots(1, len(jobs), figsize=(3.2 * len(jobs), 3.6), squeeze=False,
                             layout="constrained")
    for ax, job in zip(axes[0], jobs, strict=True):
        train = runs[(runs["job_id"] == job) & (runs["source"] == store.PROFILING)
                     & (runs["kind"] == "gen") & (runs["m"] == 8)
                     & (runs["fraction"] <= 0.08)]
        ax.axvspan(0.3, 8.0, color=GRID, alpha=0.6, linewidth=0)
        ax.scatter(train["fraction"] * 100, train["T"], s=22, color=MUTED,
                   label="training runs (8 machines)", zorder=3)
        mine = test[(test["job_id"] == job) & (test["m"] == 8)].sort_values("fraction")
        x = mine["fraction"] * 100
        ax.errorbar(x * 1.04, mine["T_p50"], yerr=[mine["T_p50"] - mine["T_lo"],
                                                   mine["T_hi"] - mine["T_p50"]],
                    fmt="o", color=COLOR["tcpp"], capsize=3, label="TCPP (90% interval)",
                    zorder=4)
        if best and best in mine:
            ax.scatter(x / 1.04, mine[best], marker="s", s=26, color=COLOR[best],
                       label=NAMES[best], zorder=4)
        ax.scatter(x, mine["T"], marker="x", s=40, color=INK, label="observed", zorder=5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.7, 160)
        plain_log(ax)
        ax.set_title(JOBS[job])
        ax.set_xlabel("Input (% of full size)")
    axes[0][0].set_ylabel("Runtime on 8 machines (s)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4)
    fig.suptitle("Size extrapolation: trained up to 8% (shaded), tested at 16-100%",
                 fontweight="bold")
    fig.savefig(out / "size_by_job.png")
    plt.close(fig)


def predicted_vs_observed(predictions: pd.DataFrame, scores: pd.DataFrame, out: Path) -> None:
    splits = [s for s in SPLITS if s in set(predictions["split"])]
    fig, axes = plt.subplots(1, len(splits), figsize=(4 * len(splits), 4), squeeze=False,
                             layout="constrained")
    for ax, split in zip(axes[0], splits, strict=True):
        rows = predictions[predictions["split"] == split]
        best = best_baseline(scores, split)
        low = np.nanmin(rows[["T", "T_lo"]].to_numpy()) * 0.7
        high = np.nanmax(rows[["T", "T_hi"]].to_numpy()) * 1.4
        line = np.array([low, high])
        ax.fill_between(line, line / 1.2, line * 1.2, color=GRID, alpha=0.7, linewidth=0,
                        label="within 20%")
        ax.plot(line, line, color=MUTED, linewidth=1)
        if best and best in rows:
            ax.scatter(rows["T"], rows[best], marker="s", s=22, color=COLOR[best],
                       label=NAMES[best], zorder=3)
        ax.scatter(rows["T"], rows["T_p50"], s=26, color=COLOR["tcpp"], label="TCPP",
                   edgecolor="white", linewidth=0.8, zorder=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        plain_log(ax)
        ax.set_title(f"{SPLITS[split]} ({len(rows)} runs)")
        ax.set_xlabel("Observed runtime (s)")
        ax.legend(loc="upper left", fontsize=8.5)
    axes[0][0].set_ylabel("Predicted runtime (s)")
    fig.savefig(out / "predicted_vs_observed.png")
    plt.close(fig)


def per_job_mape(report: dict, scores: pd.DataFrame, out: Path) -> None:
    splits = [s for s in SPLITS if s in report]
    fig, axes = plt.subplots(1, len(splits), figsize=(4 * len(splits), 3.6), squeeze=False)
    for ax, split in zip(axes[0], splits, strict=True):
        per_job = report[split]["per_job"]
        best = best_baseline(scores, split)
        jobs = [j for j in JOBS if j in per_job]
        y = np.arange(len(jobs))
        ax.barh(y + 0.2, [per_job[j]["tcpp"] * 100 for j in jobs], 0.38,
                color=COLOR["tcpp"], label="TCPP")
        if best:
            ax.barh(y - 0.2, [per_job[j].get(best, np.nan) * 100 for j in jobs], 0.38,
                    color=COLOR[best], label=NAMES[best])
        for i, job in enumerate(jobs):
            ax.annotate(f"{per_job[job]['tcpp'] * 100:.0f}%", (per_job[job]["tcpp"] * 100,
                        i + 0.2), xytext=(3, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK)
        ax.set_yticks(y, [JOBS[j] for j in jobs])
        ax.invert_yaxis()
        ax.set_xlabel("Runtime MAPE (%)")
        ax.set_title(SPLITS[split])
        ax.legend(loc="lower right", fontsize=8.5)
    fig.savefig(out / "per_job_mape.png")
    plt.close(fig)


def regime(predictions: pd.DataFrame, out: Path) -> None:
    rows = predictions[predictions["split"] == "regime"].copy()
    if rows.empty:
        return
    reference = predictions[(predictions["kind"] == "gen")].groupby(
        ["job_id", "fraction", "m"])["T"].median()
    key = list(zip(rows["job_id"], rows["fraction"], rows["m"], strict=True))
    rows["base"] = [reference.get(k, np.nan) for k in key]
    rows = rows[np.isfinite(rows["base"])]
    if rows.empty:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, job in enumerate(j for j in JOBS if j in set(rows["job_id"])):
        mine = rows[rows["job_id"] == job]
        color = SLOTS[i]
        ax.scatter(mine["rho_max"], mine["T"] / mine["base"], marker="x", s=40, color=color,
                   label=f"{JOBS[job]} observed")
        ax.scatter(mine["rho_max"], mine["T_p50"] / mine["base"], marker="o", s=28,
                   facecolor="none", edgecolor=color, linewidth=1.5)
    ax.axvline(1.0, color=MUTED, linewidth=1, linestyle="--")
    ax.set_xscale("log")
    plain_log(ax, "x")
    ax.set_xlabel("Measured memory pressure ρ (largest stage)")
    ax.set_ylabel("Runtime / generous run's runtime")
    ax.set_title("Regime extrapolation: × observed, ○ TCPP")
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(out / "regime.png")
    plt.close(fig)


def memory(predictions: pd.DataFrame, out: Path) -> None:
    splits = [s for s in SPLITS if s in set(predictions["split"])]
    fig, axes = plt.subplots(1, len(splits), figsize=(4 * len(splits), 4), squeeze=False)
    gib = 2**30
    for ax, split in zip(axes[0], splits, strict=True):
        rows = predictions[(predictions["split"] == split) & predictions["M_peak"].notna()]
        if rows.empty:
            continue
        low, high = rows["M_peak"].min() / gib * 0.6, rows["M_peak"].max() / gib * 1.6
        line = np.array([low, high])
        ax.fill_between(line, line / 1.15, line * 1.15, color=GRID, alpha=0.7, linewidth=0,
                        label="within 15%")
        ax.plot(line, line, color=MUTED, linewidth=1)
        for label in ("ks_plus", "ruya"):
            column = f"M_{label}"
            if column in rows:
                ax.scatter(rows["M_peak"] / gib, rows[column] / gib, marker="s", s=18,
                           color=MEMORY_MODELS[label], label=NAMES[label], zorder=3)
        ax.scatter(rows["M_peak"] / gib, rows["M_peak_p50"] / gib, s=26,
                   color=MEMORY_MODELS["tcpp"], edgecolor="white", linewidth=0.8,
                   label="TCPP", zorder=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        plain_log(ax)
        ax.set_title(SPLITS[split])
        ax.set_xlabel("Observed peak executor memory (GiB)")
        ax.legend(loc="upper left", fontsize=8.5)
    axes[0][0].set_ylabel("Predicted (GiB)")
    fig.savefig(out / "memory.png")
    plt.close(fig)


def coverage(predictions: pd.DataFrame, out: Path) -> None:
    splits = [s for s in SPLITS if s in set(predictions["split"])]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for i, split in enumerate(splits):
        rows = predictions[predictions["split"] == split]
        n = len(rows)
        low, high = binom.ppf(0.025, n, 0.9) / n, binom.ppf(0.975, n, 0.9) / n
        ax.plot([i - 0.3, i + 0.3], [90, 90], color=INK, linewidth=1, linestyle="--")
        ax.fill_between([i - 0.3, i + 0.3], low * 100, high * 100, color=GRID, alpha=0.8,
                        linewidth=0)
        for offset, (column, label, color) in zip((-0.1, 0.1), (
                ("T", "runtime", SLOTS[0]), ("M_peak", "peak memory", SLOTS[1])), strict=True):
            seen = rows[column].notna()
            value = np.mean((rows.loc[seen, column] >= rows.loc[seen, f"{column}_lo"])
                            & (rows.loc[seen, column] <= rows.loc[seen, f"{column}_hi"])) * 100
            ax.scatter(i + offset, value, s=60, color=color, zorder=3,
                       label=label if i == 0 else None)
            ax.annotate(f"{value:.0f}%", (i + offset, value), xytext=(6, -3),
                        textcoords="offset points", fontsize=8, color=INK)
        ax.annotate(f"n={n}", (i, 101), ha="center", fontsize=8, color=MUTED)
    ax.set_xticks(range(len(splits)), [SPLITS[s] for s in splits])
    ax.set_ylim(min(50, ax.get_ylim()[0]), 104)
    ax.set_ylabel("Runs inside the 90% interval (%)")
    ax.set_title("Interval coverage; shaded: not rejected at α = 0.05")
    ax.legend(loc="lower left", fontsize=8.5)
    fig.savefig(out / "coverage.png")
    plt.close(fig)


def sweep(results: Path, out: Path) -> None:
    path, runs_path = results / "sweep.csv", results / "sweep_runs.json"
    if not path.exists() or not runs_path.exists():
        return
    scored = pd.read_csv(path).set_index("job_id")
    entries = json.loads(runs_path.read_text())
    jobs = [e for e in entries if e["job_id"] in scored.index]
    if not jobs:
        return
    fig, axes = plt.subplots(1, len(jobs), figsize=(3.2 * len(jobs), 3.5), squeeze=False,
                             layout="constrained")
    for ax, entry in zip(axes[0], jobs, strict=True):
        job, row = entry["job_id"], scored.loc[entry["job_id"]]
        points = pd.DataFrame(entry["sweep"])
        gib = 1024
        if row["low_mib"] == row["low_mib"] and row["low_mib"]:
            ax.axvspan(row["low_mib"] / gib, row["high_mib"] / gib, color=GRID, alpha=0.9,
                       linewidth=0, label="measured knee bracket")
        done = points["seconds"].notna()
        ax.scatter(points.loc[done, "M_e_mib"] / gib,
                   points.loc[done, "seconds"] / entry["reference_s"], color=INK, marker="x",
                   s=40, label="sweep run", zorder=3)
        failed = points.loc[~done, "M_e_mib"] / gib
        if len(failed):
            ax.scatter(failed, np.full(len(failed), ax.get_ylim()[1] if done.any() else 2.0),
                       marker="v", color=SLOTS[7], s=36, label="failed", zorder=3)
        ax.axhline(1.05, color=MUTED, linestyle="--", linewidth=1)
        ax.axvline(row["predicted_mib"] / gib, color=COLOR["tcpp"], linewidth=2,
                   label="TCPP M_req")
        ax.set_title(f"{JOBS.get(job, job)} at {entry['fraction']:.0%}")
        ax.set_xlabel("Executor memory M_e (GiB)")
    axes[0][0].set_ylabel("Runtime / generous runtime")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4)
    fig.suptitle("Memory sweep: smallest M_e within 5% of generous runtime",
                 fontweight="bold")
    fig.savefig(out / "sweep.png")
    plt.close(fig)


def tables(scores: pd.DataFrame, verdicts: pd.DataFrame, out: Path) -> None:
    if scores.empty:
        return
    lines = ["| Split | Runs | " + " | ".join(NAMES[m] for m in ("tcpp", *FROZEN)) + " |",
             "| --- | --- |" + " --- |" * (len(FROZEN) + 1)]
    for split, label in SPLITS.items():
        rows = scores[scores["split"] == split].set_index("model")
        if rows.empty:
            continue
        cells = [f"{rows.loc[m, 'mape'] * 100:.1f}%" if m in rows.index
                 and np.isfinite(rows.loc[m, "mape"]) else "–" for m in ("tcpp", *FROZEN)]
        n = rows.loc["tcpp", "n"] if "n" in rows else float("nan")
        lines.append(f"| {label} | {n:.0f} | " + " | ".join(cells) + " |")
    (out / "scores.md").write_text("\n".join(lines) + "\n")
    if verdicts.empty:
        return
    lines = ["| Milestone | Split | Target | Value | Result |", "| --- | --- | --- | --- | --- |"]
    for row in verdicts.to_dict("records"):
        bound = (f"≤ {row['high']:g}" if row["high"] == row["high"] and row["high"] is not None
                 else f"≥ {row['low']:g}")
        value = f"{row['value']:.3f}" if np.isfinite(row["value"]) else "not measured"
        result = ("pass" if row["passed"] else "miss") if np.isfinite(row["value"]) else "–"
        lines.append(f"| {row['milestone']} | {row['split']} | {row['metric']} {bound} | "
                     f"{value} | {result} |")
    (out / "verdicts.md").write_text("\n".join(lines) + "\n")


def read(folder: Path, name: str) -> pd.DataFrame:
    path = folder / name
    if not path.exists() or path.stat().st_size <= 1:
        return pd.DataFrame()
    return pd.read_csv(path)


def latest_per_split(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """The frames together, each split from the last folder that scored it."""
    kept, seen = [], set()
    for frame in reversed(frames):
        if frame.empty or "split" not in frame:
            continue
        mine = frame[~frame["split"].isin(seen)]
        seen |= set(frame["split"])
        kept.append(mine)
    return pd.concat(kept[::-1], ignore_index=True) if kept else pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", nargs="+",
                        help="evaluate_splits.py folders; a later one's splits win")
    parser.add_argument("--out", help="default: <last results folder>/figures")
    parser.add_argument("--store", default="results/store")
    args = parser.parse_args()
    folders = [Path(r) for r in args.results]
    out = Path(args.out) if args.out else folders[-1] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    style()
    scores = latest_per_split([read(f, "scores.csv") for f in folders])
    verdicts = latest_per_split([read(f, "verdicts.csv") for f in folders])
    predictions = latest_per_split([read(f, "predictions.csv") for f in folders])
    report = {}
    for folder in folders:
        if (folder / "report.json").exists():
            report.update(json.loads((folder / "report.json").read_text())["splits"])
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import evaluate_splits as es
    runs = es.describe(store.on_machine(store.Store(Path(args.store)).load("runs")))
    if not scores.empty:
        mape_by_split(scores, out)
        size_by_job(predictions, scores, runs, out)
        predicted_vs_observed(predictions, scores, out)
        per_job_mape(report, scores, out)
        regime(predictions, out)
        memory(predictions, out)
        coverage(predictions, out)
    for folder in reversed(folders):
        if (folder / "sweep.csv").exists():
            sweep(folder, out)
            break
    tables(scores, verdicts, out)
    print(f"figures in {out}: {sorted(p.name for p in out.iterdir())}")


if __name__ == "__main__":
    main()
