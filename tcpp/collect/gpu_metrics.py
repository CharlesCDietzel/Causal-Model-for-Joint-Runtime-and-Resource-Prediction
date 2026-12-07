"""GPU telemetry: DCGM or nvidia-smi sampling, and PyTorch memory and step hooks.

torch is imported on first use, so this module loads without the ``gpu`` extra.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

# DCGM field ids: framebuffer used (MiB), GPU util (%), SM activity (0-1), PCIe tx and rx,
# NVLink tx and rx (bytes/s). The last four and SM activity need DCGM's profiling module
# (datacenter-gpu-manager-4-proprietary); without it `dcgmi dmon` fails to set watches.
DCGM_FIELDS = (252, 203, 1002, 1009, 1010, 1011, 1012)
_DCGM_RATES = ("sm_active", "pcie_tx", "pcie_rx", "nvlink_tx", "nvlink_rx")
SAMPLE_MS = 1000
# Under DDP and FSDP the gradient all-reduce runs inside backward, so no step phase isolates
# communication: forward_backward holds compute plus the exposed part of it. See
# `communication_terms` for how to separate the two.
PHASES = ("data_loading", "forward_backward", "optimizer")


def sampler_command(sample_ms: int = SAMPLE_MS) -> list[str]:
    """DCGM when installed, otherwise nvidia-smi, which still gives memory.used and util."""
    if shutil.which("dcgmi"):
        fields = ",".join(str(f) for f in DCGM_FIELDS)
        return ["dcgmi", "dmon", "-e", fields, "-d", str(sample_ms)]
    return [
        "nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits", f"--loop-ms={sample_ms}",
    ]


@dataclass
class GpuSample:
    """One reading for one GPU. Rate fields are None when the sampler does not report them."""

    gpu: int
    memory_mib: float
    utilization: float
    sm_active: float | None = None
    pcie_tx: float | None = None
    pcie_rx: float | None = None
    nvlink_tx: float | None = None
    nvlink_rx: float | None = None


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:  # DCGM prints N/A for fields a GPU does not support
        return None


def parse_nvidia_smi(line: str) -> GpuSample | None:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != 3 or not parts[0].isdigit():
        return None
    return GpuSample(int(parts[0]), float(parts[1]), float(parts[2]))


def parse_dcgm(line: str) -> GpuSample | None:
    """One `dcgmi dmon` row: 'GPU 0  <fb used> <gpu util> <sm active> ...'. Headers return None.

    Columns follow DCGM_FIELDS; a row with fewer columns leaves the missing rates as None.
    """
    parts = line.split()
    if len(parts) < 4 or parts[0] != "GPU" or not parts[1].isdigit():
        return None
    memory, utilization = _number(parts[2]), _number(parts[3])
    if memory is None or utilization is None:
        return None
    rates = {name: _number(value) for name, value in zip(_DCGM_RATES, parts[4:], strict=False)}
    return GpuSample(int(parts[1]), memory, utilization, **rates)


class GpuSampler:
    """Background sampler with a process lifetime around the measured window.

    The sampler sees every GPU on the node. ``devices`` lists the physical indices the job
    uses (the values given to CUDA_VISIBLE_DEVICES); readings for other GPUs are ignored, so
    runs sharing a node by whole GPUs do not report each other's memory.
    """

    def __init__(self, output: Path, sample_ms: int = SAMPLE_MS,
                 devices: Sequence[int] | None = None):
        self.output, self.sample_ms = Path(output), sample_ms
        self.devices = None if devices is None else frozenset(devices)
        self._process: subprocess.Popen | None = None
        self._handle = None

    def __enter__(self) -> GpuSampler:
        self._handle = open(self.output, "w")
        self._process = subprocess.Popen(
            sampler_command(self.sample_ms), stdout=self._handle, stderr=subprocess.DEVNULL)
        return self

    def __exit__(self, *exc) -> None:
        self._process.terminate()
        self._process.wait(timeout=10)
        self._handle.close()

    def samples(self) -> list[GpuSample]:
        """Readings for the job's GPUs, in file order."""
        found = []
        with open(self.output) as handle:
            for line in handle:
                sample = parse_dcgm(line) or parse_nvidia_smi(line)
                if sample is not None and (self.devices is None or sample.gpu in self.devices):
                    found.append(sample)
        return found

    def peak_memory_bytes(self) -> float:
        """Largest memory used on any one of the job's GPUs, CUDA context and NCCL included."""
        return max((s.memory_mib * 1024.0**2 for s in self.samples()), default=0.0)

    def peaks(self) -> dict[str, float]:
        """Per-field maximum over the job's GPUs; fields the sampler never reported are left out."""
        result: dict[str, float] = {}
        for sample in self.samples():
            for name in ("memory_mib", "utilization", *_DCGM_RATES):
                value = getattr(sample, name)
                if value is not None:
                    result[name] = max(result.get(name, value), value)
        return result


@dataclass
class StepRecorder:
    """Per-step time split by phase, plus allocator peaks, for step-limited profiling runs.

    Mark phases from the training loop, synchronizing CUDA at the end of each so the time lands
    in the phase that caused it:

        with recorder.step() as step:
            with step.phase("data_loading"): batch = next(loader)
            with step.phase("forward_backward"): loss = model(batch); loss.backward()
            with step.phase("optimizer"): optimizer.step(); optimizer.zero_grad()

    The first ``warmup`` steps are discarded. Runs execute 10 warmup plus 50 measured steps.
    For communication, record a second set of steps under ``model.no_sync()`` and pass both
    summaries to `communication_terms`.
    """

    warmup: int = 10
    records: list[dict] = field(default_factory=list)
    _count: int = 0

    def step(self) -> _Step:
        return _Step(self)

    def _finish(self, phases: dict[str, float], total: float) -> None:
        self._count += 1
        if self._count > self.warmup:
            self.records.append({"step": self._count, "total": total, **phases, **_allocator()})

    def summary(self) -> dict[str, float]:
        if not self.records:
            return {}
        count = len(self.records)
        mean = lambda key: sum(r.get(key, 0.0) for r in self.records) / count  # noqa: E731
        return {
            "T_step": mean("total"),
            **{name: mean(name) for name in PHASES},
            "G_allocated": max(r.get("allocated", 0.0) for r in self.records),
            "G_reserved": max(r.get("reserved", 0.0) for r in self.records),
        }

    def dump(self, path: Path) -> None:
        with open(path, "w") as handle:
            for record in self.records:
                handle.write(json.dumps(record) + "\n")


class _Step:
    def __init__(self, recorder: StepRecorder):
        self.recorder = recorder
        self.phases: dict[str, float] = {}

    def __enter__(self) -> _Step:
        self.started = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.recorder._finish(self.phases, time.perf_counter() - self.started)

    def phase(self, name: str) -> _Phase:
        return _Phase(self, name)


class _Phase:
    def __init__(self, step: _Step, name: str):
        self.step, self.name = step, name

    def __enter__(self) -> None:
        self.started = time.perf_counter()

    def __exit__(self, *exc) -> None:
        elapsed = time.perf_counter() - self.started
        self.step.phases[self.name] = self.step.phases.get(self.name, 0.0) + elapsed


def _allocator() -> dict[str, float]:
    try:
        import torch
    except ImportError:
        return {}
    if not torch.cuda.is_available():
        return {}
    return {
        "allocated": float(torch.cuda.max_memory_allocated()),
        "reserved": float(torch.cuda.max_memory_reserved()),
    }


def time_allreduce(numel: int, dtype=None, repeats: int = 20, warmup: int = 5) -> float:
    """Seconds for one all-reduce of ``numel`` elements across the process group, run alone.

    With ``numel`` the model's gradient count this is the communication a step would cost
    with no overlap. DDP reduces in buckets of about 25 MB, so this single call runs slightly
    faster than the bucketed total. Every rank must call it.
    """
    import torch
    import torch.distributed as dist

    buffer = torch.zeros(numel, dtype=dtype or torch.float32, device="cuda")
    for _ in range(warmup):
        dist.all_reduce(buffer)
    torch.cuda.synchronize()
    dist.barrier()
    started = time.perf_counter()
    for _ in range(repeats):
        dist.all_reduce(buffer)
    torch.cuda.synchronize()
    return (time.perf_counter() - started) / repeats


def communication_terms(synced: dict[str, float], compute_only: dict[str, float],
                        allreduce: float, ddp_overhead: float = 0.0) -> dict[str, float]:
    """Split communication out of ``forward_backward``.

    ``synced`` and ``compute_only`` are `StepRecorder.summary` results for the same model and
    batch, the second recorded under ``model.no_sync()``, which skips the all-reduce. Their
    difference is the communication left exposed after overlap with backward, plus DDP's own
    per-step work (copying gradients into buckets), which ``no_sync`` also skips. Pass that
    work as ``ddp_overhead``: the same difference measured on one GPU, where nothing is
    communicated. On 4x V100 it was 2.8 ms of a 17 ms backward, and did not depend on order.

    ``allreduce`` (from `time_allreduce`) is the communication's full length. ``omega`` is the
    overlapped share, the model's ω, clipped to [0, 1] because timing noise can push it out.

    Steps under ``no_sync`` leave replicas with different gradients, so take them in a
    profiling window, not in a run whose model you keep.
    """
    difference = synced["forward_backward"] - compute_only["forward_backward"]
    exposed = max(difference - ddp_overhead, 0.0)
    omega = 1.0 - exposed / allreduce if allreduce > 0 else 0.0
    return {
        "compute": compute_only["forward_backward"],
        "communication_exposed": exposed,
        "communication_total": allreduce,
        "omega": min(max(omega, 0.0), 1.0),
    }


def cap_gpu_memory(fraction: float, device: int = 0) -> None:
    """The memory-shrink trick for GPUs: locate the OOM boundary without a smaller GPU."""
    import torch

    torch.cuda.set_per_process_memory_fraction(fraction, device)


def describe_device(index: int = 0) -> dict:
    """The GPU a run used, as the GPU baselines describe hardware: empty without CUDA."""
    import torch

    if not torch.cuda.is_available():
        return {}
    properties = torch.cuda.get_device_properties(index)
    return {"name": properties.name, "memory": float(properties.total_memory),
            "sm_count": int(properties.multi_processor_count),
            "compute_capability": f"{properties.major}.{properties.minor}"}


def software() -> dict:
    """Versions an exported model graph depends on."""
    import torch

    return {"torch": torch.__version__, "cuda": torch.version.cuda or ""}


def run_result(recorder: StepRecorder | None, *, start_time: float, end_time: float,
               sampler: GpuSampler | None = None, oom: bool = False,
               communication: dict | None = None, memory_fraction: float = 1.0,
               device: int = 0) -> dict:
    """What a training script saves per run, for `tcpp.collect.gpu_runs.ingest_result`.

    Write it with json.dump on rank 0 once the measured steps are done, or when the run
    fails with torch.cuda.OutOfMemoryError (``oom=True``). ``communication`` is
    `communication_terms`' result, for runs on more than one GPU.
    """
    return {
        "step": recorder.summary() if recorder else {},
        "steps_measured": len(recorder.records) if recorder else 0,
        "sampler": sampler.peaks() if sampler else {},
        "oom": oom,
        "communication": communication or {},
        "memory_fraction": memory_fraction,
        "device": describe_device(device),
        "software": software(),
        "start_time": start_time,
        "end_time": end_time,
    }
