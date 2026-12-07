"""The GPU runs table: one row per step-limited training run, and the model it trained.

The Spark tables (`store`) describe a run by its configuration and its stages. A GPU run
is a `GpuConfig` and its measured step time and memory, plus what the GPU baselines need
and the model's aggregates leave out. DNNPerf and TraPPM read the model's computation
graph, GPUMemNet its layers; none of them is stored. A `ModelSpec` names the model exactly
enough to rebuild the graph offline at any batch size (source, name, revision,
configuration, per-sample input shape, optimizer), and the row records the GPU (name, SM
count, compute capability) and the software that ran it, since an exported graph depends
on the PyTorch version.

A training script writes one result file per run (`gpu_metrics.run_result`), which
`ingest_result` turns into a row. `load_runs` reads a job's rows back as the `GpuRuns`
the GPU fit takes.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from tcpp.collect import store
from tcpp.collect.store import GPU_RUN_COLUMNS  # noqa: F401 - the table's columns
from tcpp.mechanisms.gpu import GpuConfig, Interconnect

SOURCES = ("torchvision", "huggingface", "mlperf", "timm", "synthetic")

@dataclass(frozen=True)
class ModelSpec:
    """Which model a run trained, exactly enough to rebuild its training graph.

    ``name`` is the source's own identifier (torchvision's ``resnet50``, Hugging Face's
    ``gpt2``); ``revision`` pins it (the package version, or a hub commit); ``config``
    holds overrides of the source's defaults (``num_labels``, ``n_layer``), or, with a
    ``model_type`` and ``architectures``, a whole Hugging Face configuration, which builds
    without the hub; ``sample_shape`` is one sample's input shape without the batch dimension
    ((3, 224, 224), or (1024,) tokens).
    """

    name: str
    source: str
    revision: str
    sample_shape: tuple[int, ...]
    optimizer: str = "adam"
    config: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"model source must be one of {SOURCES}, got {self.source!r}")
        if not self.sample_shape or any(int(n) < 1 for n in self.sample_shape):
            raise ValueError(f"sample shape must be positive sizes, got {self.sample_shape!r}")


def _bus(interconnect: Interconnect) -> str:
    return json.dumps([[n_g, m, value] for (n_g, m), value in interconnect.bus])


def _interconnect(text: str, uniform: bool) -> Interconnect:
    bus = tuple(((int(n_g), int(m)), float(value)) for n_g, m, value in json.loads(text))
    return Interconnect(bus, uniform=bool(uniform))


def run_row(cfg: GpuConfig, model: ModelSpec, run_id: str, job_id: str, family: str,
            **fields) -> dict:
    """A GPU runs-table row for a configuration, with outcomes and bookkeeping unset."""
    row = {
        "run_id": run_id, "job_id": job_id, "family": family,
        "dataset_size": float(cfg.dataset_size), "epochs": float(cfg.epochs), "b": int(cfg.b),
        "P": float(cfg.P), "phi": float(cfg.phi), "n_g": int(cfg.n_g), "m": int(cfg.m),
        "R_gpu": float(cfg.R_gpu), "F_gpu": float(cfg.F_gpu),
        "B_mem": np.nan if cfg.B_mem is None else float(cfg.B_mem),
        "precision": cfg.precision, "shard": cfg.shard, "ckpt": bool(cfg.ckpt),
        "n_load": int(cfg.n_load), "seq_len": np.nan if cfg.seq_len is None else float(cfg.seq_len),
        "interconnect": _bus(cfg.interconnect),
        "interconnect_uniform": bool(cfg.interconnect.uniform),
        "B_ic": float(cfg.B_ic), "memory_fraction": 1.0,
        "model_name": model.name, "model_source": model.source,
        "model_revision": model.revision,
        "model_config": json.dumps(dict(model.config), sort_keys=True),
        "sample_shape": json.dumps([int(n) for n in model.sample_shape]),
        "optimizer": model.optimizer,
        "node_type": "", "rate": np.nan, "gpu_name": "", "gpu_memory": np.nan,
        "sm_count": np.nan, "compute_capability": "", "torch_version": "", "cuda_version": "",
        "T_step": np.nan, "t_data_loading": np.nan, "t_forward_backward": np.nan,
        "t_optimizer": np.nan, "steps_measured": np.nan, "G_peak": np.nan,
        "G_allocated": np.nan, "G_reserved": np.nan, "oom": False, "utilization_peak": np.nan,
        "compute": np.nan, "communication_exposed": np.nan, "communication_total": np.nan,
        "omega": np.nan,
        "start_time": np.nan, "end_time": np.nan, "T": np.nan, "node_seconds": np.nan,
        "lease_id": "", "node_partition": "", "sharing_mode": "partitioned", "co_runners": "[]",
        "source": store.PROFILING, "phase": "",
    }
    row.update(fields)
    return row


def config_from_row(row) -> GpuConfig:
    seq_len, B_mem = row.get("seq_len"), row.get("B_mem")
    return GpuConfig(
        dataset_size=float(row["dataset_size"]), epochs=float(row["epochs"]), b=int(row["b"]),
        P=float(row["P"]), phi=float(row["phi"]), n_g=int(row["n_g"]), m=int(row["m"]),
        R_gpu=float(row["R_gpu"]), F_gpu=float(row["F_gpu"]),
        interconnect=_interconnect(row["interconnect"], row["interconnect_uniform"]),
        precision=str(row["precision"]), shard=str(row["shard"]), ckpt=bool(row["ckpt"]),
        n_load=int(row["n_load"]),
        seq_len=None if pd.isna(seq_len) else int(seq_len),
        B_mem=None if pd.isna(B_mem) else float(B_mem),
    )


def model_from_row(row) -> ModelSpec:
    return ModelSpec(
        name=str(row["model_name"]), source=str(row["model_source"]),
        revision=str(row["model_revision"]),
        sample_shape=tuple(int(n) for n in json.loads(row["sample_shape"])),
        optimizer=str(row["optimizer"]), config=json.loads(row["model_config"]),
    )


def read_result(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def ingest_result(result: Mapping, cfg: GpuConfig, model: ModelSpec, run_id: str,
                  job_id: str, family: str, **fields) -> pd.DataFrame:
    """One run's result file (`gpu_metrics.run_result`) as a one-row GPU runs table.

    G_peak is the sampler's peak on the run's GPUs, which counts the CUDA context and NCCL
    buffers the allocator does not; without a sampler, the allocator's reserved peak. A run
    that ran out of memory has no step time, and its G_peak is the memory it was allowed,
    a lower bound on what it needed. ``fields`` (e.g. `RunRecord.row_fields`, source,
    node_type) fill or override the rest.
    """
    step = result.get("step") or {}
    sampler = result.get("sampler") or {}
    device = result.get("device") or {}
    software = result.get("software") or {}
    communication = result.get("communication") or {}
    oom = bool(result.get("oom", False))
    sampled = sampler.get("memory_mib")
    peak = (cfg.R_gpu if oom
            else sampled * 1024.0**2 if sampled is not None
            else step.get("G_reserved", np.nan))
    start, end = result.get("start_time", np.nan), result.get("end_time", np.nan)
    measured = {
        "T_step": np.nan if oom else step.get("T_step", np.nan),
        "t_data_loading": step.get("data_loading", np.nan),
        "t_forward_backward": step.get("forward_backward", np.nan),
        "t_optimizer": step.get("optimizer", np.nan),
        "steps_measured": result.get("steps_measured", np.nan),
        "G_peak": float(peak), "G_allocated": step.get("G_allocated", np.nan),
        "G_reserved": step.get("G_reserved", np.nan), "oom": oom,
        "utilization_peak": sampler.get("utilization", np.nan),
        "memory_fraction": float(result.get("memory_fraction", 1.0)),
        "gpu_name": device.get("name", ""), "gpu_memory": device.get("memory", np.nan),
        "sm_count": device.get("sm_count", np.nan),
        "compute_capability": device.get("compute_capability", ""),
        "torch_version": software.get("torch", ""), "cuda_version": software.get("cuda", ""),
        **{k: communication[k] for k in ("compute", "communication_exposed",
                                         "communication_total", "omega") if k in communication},
        "start_time": start, "end_time": end, "T": end - start,
        "node_seconds": cfg.m * (end - start),
    }
    return pd.DataFrame([run_row(cfg, model, run_id, job_id, family, **{**measured, **fields})])


def load_runs(target: store.Store, job_id: str, training: bool = True):
    """A job's GPU runs as the `GpuRuns` the GPU fit takes; evaluation runs only if asked."""
    from tcpp.fit.gpu import GpuRuns  # JAX and NumPyro load only when fitting

    rows = target.load("gpu_runs", job_id)
    if training:
        rows = store.training_runs(rows)
    # Parts load in file-name order, which is random: order by when and which run.
    rows = rows.sort_values(["start_time", "run_id"], kind="stable").reset_index(drop=True)
    records = rows.to_dict("records")
    return GpuRuns([config_from_row(r) for r in records], rows["T_step"].to_numpy(float),
                   rows["G_peak"].to_numpy(float), rows["oom"].to_numpy(bool))
