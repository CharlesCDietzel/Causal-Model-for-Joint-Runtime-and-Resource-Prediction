"""External data the baselines need, pinned to a commit and checked by SHA-256.

Nothing here is copied into the repository: C3O's data carries no license, and Bellamy's
code is GPL-3.0. `fetch` downloads the pinned files to results/external (ignored by git)
and refuses any whose hash differs.

- C3O's runtime runs (dos-group/c3o-experiments): 4,650 Spark 2.4 runs on Amazon EMR of
  Grep, K-Means, PageRank, SGD and Sort, 930 configurations run 5 times each, on 3
  machine types and 2-12 nodes, with each job's parameters and data characteristics.
  Bellamy pretrains on them across contexts (`c3o_runs` gives them the runs table's
  columns).
- Bell's runs (in dos-group/bellamy-runtime-prediction): Grep, PageRank and SGD runtimes
  against node count only, Bellamy's second dataset.
- GPUMemNet's datasets (itu-rad/GPUMemNet, code Apache-2.0, data CC-BY-4.0, also on Hugging
  Face): 3,000 MLP, 9,000 CNN and 5,011 Transformer training configurations of generated
  models on one A100 (40 GB), with peak GPU memory and whether the run ran out of memory.
  Its estimators are retrained on them (`tcpp/eval/gpumemnet.py`).
- TraPPM's weights (karthickai/trappm, MIT, archived): its graph autoencoder, which
  depends on model graphs only and is reused (`tcpp/eval/trappm.py`); two of its
  regressors trained on A100 runs, and its example ResNet-101 graph, which check the
  port against its own report. The weights are pickles: load them only with
  torch.load(weights_only=True).

Not fetched, and why (ARCHITECTURE.md, Evaluation plan):

- TraPPM's training data: the link is dead (HTTP 404 in December 2026), so its regressor
  is retrained on our runs.
- DNNPerf: no code or data was released. It was trained on thousands of TensorFlow 1.13
  (P40) and PyTorch 1.5.1 (P100) configurations; the reimplementation
  (`tcpp/eval/dnnperf.py`) trains on our runs alone.

    uv run python experiments/external.py fetch [--root results/external]
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path("results/external")
MB = 1e6  # C3O's data_size_MB and memory columns


@dataclass(frozen=True)
class Source:
    repo: str
    commit: str
    path: str
    sha256: str
    license: str

    @property
    def url(self) -> str:
        return f"https://raw.githubusercontent.com/{self.repo}/{self.commit}/{self.path}"

    def local(self, root: Path = ROOT) -> Path:
        return Path(root) / self.repo / self.path


C3O = "dos-group/c3o-experiments", "ccdbbaa4142225d7c057aeabde6cf1d09eae7efb", "none stated"
BELLAMY = "dos-group/bellamy-runtime-prediction", "08272a2aa004c44ce59c1334e2cc847b75900618", \
    "GPL-3.0"
GPUMEMNET = "itu-rad/GPUMemNet", "1029288675829c55ad027936fe086ce5380736b0", "Apache-2.0"
TRAPPM = "karthickai/trappm", "ef155de5d6c9c6d17bd5b340fc99a67430237118", "MIT"

SOURCES = (
    Source(*C3O[:2], "grep.tsv",
           "17d9e628fbc4b0309037ac465fb5876c500817aadf0d330f47961c3401291045", C3O[2]),
    Source(*C3O[:2], "kmeans.tsv",
           "67f423ffec5a8f6dad01a7b44fe47511f88035ec402456363f4235cd293bf144", C3O[2]),
    Source(*C3O[:2], "pagerank.tsv",
           "b52cd9416b4ea3112af5dc60993451b48d077a2d7610917f8024d1834e298b37", C3O[2]),
    Source(*C3O[:2], "sgd.tsv",
           "1988532c3f517c5082504c3f891c3d2e6f69e2163c8a4723ae7c1d550212c5c5", C3O[2]),
    Source(*C3O[:2], "sort.tsv",
           "b375902b90584b1f7f9579a2d26d589e9835e93b637d6ec6fa7cf8b1a75dc679", C3O[2]),
    Source(*BELLAMY[:2], "data/bell/grep.csv",
           "43036b7b37669ffae24d562838fa09ba64a67a4756e28735f67469d8262f9d49", BELLAMY[2]),
    Source(*BELLAMY[:2], "data/bell/pagerank.csv",
           "4599516eed361008d8a295bbf9cb11cf26db59fd0069c253351fb45afbc320c7", BELLAMY[2]),
    Source(*BELLAMY[:2], "data/bell/sgd.csv",
           "78fbffaeaba9a6b5d63361ef05fd6ed381bf60563f97834adb0f4c33b0da99e6", BELLAMY[2]),
    Source(*GPUMEMNET[:2], "Datasets/MLP/mlp_data_step2.csv",
           "c095068ad3925800dbd171b93476c3120052d3e49a3b486f79aa60abbb38acaf", GPUMEMNET[2]),
    # cnn_data1.csv in GPUMemNet's code: the CNN runs with their architecture, which its
    # estimators train on.
    Source(*GPUMEMNET[:2], "Datasets/CNN/cnn_data_step1.csv",
           "1856b809c115cd314e0acfe2ff5baf5752e6f1da3d874d7c7a3ce492c59b590c", GPUMEMNET[2]),
    Source(*GPUMEMNET[:2], "Datasets/CNN/cnn_data_new_approach.csv",
           "3da214ca99692da6f6a4ae1f4346fae162ff6037e9d590284105551ce7b01e30", GPUMEMNET[2]),
    Source(*GPUMEMNET[:2], "Datasets/Transformers/transformer_data.csv",
           "957857b58141220d9fc7acd663ebd977d424d0cd940b248897efbe7e2f8e8815", GPUMEMNET[2]),
    Source(*TRAPPM[:2], "trappm/models/autoenc_343.pth",
           "ba29dd4ec8aa36dcb78242eceb6e6a60ca2b4901fb6ced205968200eb4988671", TRAPPM[2]),
    Source(*TRAPPM[:2], "trappm/models/fold_1_Train_Step_Time.pth",
           "083f31eaa986aada6b3531d4f6c2801c026c9e3df3df7e6478375c5a433332ee", TRAPPM[2]),
    Source(*TRAPPM[:2], "trappm/models/fold_1_Train_Gpu_Memory_Mb.pth",
           "59bc2aa59b95136a13f714ed209b1c6b9f2aff96dc2973b6a7ce0553d314fef5", TRAPPM[2]),
    Source(*TRAPPM[:2], "examples/resnet101_32.onnx",
           "0eba01949f5a005c66661c1b8e23b0a353a2f0dd2b66e5ad52f8212d91588e9a", TRAPPM[2]),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verified(source: Source, root: Path = ROOT) -> bool:
    path = source.local(root)
    return path.is_file() and sha256(path) == source.sha256


def fetch(root: Path = ROOT, sources=SOURCES, opener=urllib.request.urlopen) -> list[Path]:
    """Download what is missing or altered; raise if a download's hash is not the pinned one."""
    paths = []
    for source in sources:
        path = source.local(root)
        if not verified(source, root):
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(path.suffix + ".part")
            request = urllib.request.Request(source.url, headers={"User-Agent": "tcpp-fetch"})
            with opener(request) as response, open(partial, "wb") as out:
                out.write(response.read())
            found = sha256(partial)
            if found != source.sha256:
                partial.unlink()
                raise ValueError(f"{source.url} has SHA-256 {found}, not the pinned "
                                 f"{source.sha256}")
            partial.rename(path)
        paths.append(path)
    return paths


_C3O_CONTEXT = ("instance_count", "machine_type", "slots", "memory", "data_size_MB",
                "gross_runtime")


def c3o_runs(job: str, root: Path = ROOT) -> pd.DataFrame:
    """C3O's runs of one job with the runs table's columns, as historical runs.

    slots and memory are cluster totals in C3O's files (16 and 64,000 MB for two
    m4.2xlarge), so per node they are divided by the node count. data_size_MB and memory
    are taken as decimal megabytes. Each job's other columns (k, features, observations,
    pages, links, ...) become p_* columns.
    """
    source = next(s for s in SOURCES if s.repo == C3O[0] and s.path == f"{job}.tsv")
    if not verified(source, root):
        raise FileNotFoundError(f"{source.local(root)} is missing or altered: run fetch")
    raw = pd.read_csv(source.local(root), sep="\t")
    nodes = raw["instance_count"].astype(int)
    runs = pd.DataFrame({
        "run_id": [f"c3o-{job}-{i}" for i in range(len(raw))],
        "job_id": f"c3o_{job}",
        "family": "c3o",
        "s": raw["data_size_MB"].astype(float) * MB,
        "m": nodes,
        "machine_type": raw["machine_type"],
        "c_h": raw["slots"] / nodes,
        "R_h": raw["memory"].astype(float) * MB / nodes,
        "T": raw["gross_runtime"].astype(float),
        "source": "historical",
        "dataset": f"c3o/{job}",
    })
    for column in raw.columns:
        if column not in _C3O_CONTEXT:
            runs[f"p_{column}"] = raw[column].astype(float)
    return runs


def c3o_corpus(root: Path = ROOT) -> pd.DataFrame:
    """Every C3O job's runs (`c3o_runs`), Bellamy's pretraining corpus."""
    jobs = [s.path.removesuffix(".tsv") for s in SOURCES if s.repo == C3O[0]]
    return pd.concat([c3o_runs(job, root) for job in jobs], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    get = sub.add_parser("fetch")
    get.add_argument("--root", default=str(ROOT))
    args = parser.parse_args()
    for path in fetch(Path(args.root)):
        print(path)


if __name__ == "__main__":
    main()
