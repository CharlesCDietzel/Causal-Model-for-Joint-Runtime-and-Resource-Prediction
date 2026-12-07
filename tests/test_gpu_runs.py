"""The GPU runs table (tscm.collect.gpu_runs)."""

import numpy as np
import pandas as pd
import pytest

from tscm.collect import gpu_metrics, gpu_runs, store
from tscm.fit import gpu as gpu_fit
from tscm.mechanisms import gpu
from tscm.mechanisms.gpu import GpuConfig, Interconnect
from tscm.model import GiB

V100 = Interconnect.from_measurements({(2, 1): 40.4e9, (4, 1): 121e9})
RESNET = gpu_runs.ModelSpec("resnet50", "torchvision", "0.20.1", (3, 224, 224), "sgd")
GPT2 = gpu_runs.ModelSpec("gpt2", "huggingface", "607a30d", (1024,), "adamw",
                          {"n_layer": 12})


def config(**changes):
    base = dict(dataset_size=1e6, epochs=1, b=32, P=25e6, phi=4e9, n_g=1, m=1, R_gpu=32 * GiB,
                F_gpu=1.25e14, interconnect=V100, B_mem=9e11)
    return GpuConfig(**{**base, **changes})


def result(T_step=0.2, memory_mib=9000.0, oom=False, **extra):
    return {"step": {"T_step": T_step, "data_loading": 0.01, "forward_backward": 0.15,
                     "optimizer": 0.04, "G_allocated": 7e9, "G_reserved": 8e9},
            "steps_measured": 50, "sampler": {"memory_mib": memory_mib, "utilization": 97.0},
            "oom": oom, "device": {"name": "Tesla V100-SXM2-32GB", "memory": 34e9,
                                   "sm_count": 80, "compute_capability": "7.0"},
            "software": {"torch": "2.5.1", "cuda": "12.4"},
            "start_time": 100.0, "end_time": 160.0, **extra}


def test_a_row_rebuilds_the_config_and_the_model():
    for cfg, model in ((config(n_g=4, shard="fsdp", ckpt=True), RESNET),
                       (config(seq_len=1024, precision="fp32"), GPT2),
                       (config(interconnect=Interconnect.two_level(16e9, 1.2e9), m=2), RESNET)):
        row = gpu_runs.run_row(cfg, model, "r", "j", "dl")
        assert set(row) == set(store.GPU_RUN_COLUMNS)
        assert gpu_runs.config_from_row(row) == cfg
        assert gpu_runs.model_from_row(row) == model


def test_model_specs_must_name_a_source_and_a_shape():
    with pytest.raises(ValueError, match="source"):
        gpu_runs.ModelSpec("resnet50", "somewhere", "1", (3, 224, 224))
    with pytest.raises(ValueError, match="shape"):
        gpu_runs.ModelSpec("resnet50", "torchvision", "1", ())


def test_results_become_rows_with_the_gpu_and_software():
    row = gpu_runs.ingest_result(result(), config(), RESNET, "r", "resnet", "dl",
                                 source=store.EVALUATION, lease_id="L").iloc[0]
    assert row["T_step"] == 0.2 and row["G_peak"] == 9000.0 * 1024**2  # the sampler's peak
    assert row["gpu_name"].startswith("Tesla V100") and row["sm_count"] == 80
    assert row["torch_version"] == "2.5.1" and row["T"] == 60.0
    assert row["source"] == store.EVALUATION and row["lease_id"] == "L"
    unsampled = gpu_runs.ingest_result({**result(), "sampler": {}}, config(), RESNET, "r", "j",
                                       "dl").iloc[0]
    assert unsampled["G_peak"] == 8e9  # the allocator's reserved peak


def test_an_oom_run_has_no_step_time_and_a_lower_bound_on_memory():
    capped = config(R_gpu=8 * GiB)
    row = gpu_runs.ingest_result(result(oom=True, memory_fraction=0.25), capped, RESNET, "r",
                                 "j", "dl").iloc[0]
    assert row["oom"] and np.isnan(row["T_step"])
    assert row["G_peak"] == 8 * GiB and row["memory_fraction"] == 0.25


def test_stored_runs_fit_like_the_runs_they_came_from(tmp_path):
    truth = {**gpu.DEFAULT_GPU_PARAMS, "theta_0": 0.02, "theta_c": 1.2, "A": 40e6,
             "G0": 1.5 * GiB}
    cfgs = [config(b=b) for b in (16, 32, 64, 128)] + [config(b=32, n_g=n) for n in (2, 4)]
    T = [float(gpu.step_time(c, truth)) for c in cfgs]
    G = [float(gpu.working_set(c, truth["A"], truth["G0"])) for c in cfgs]
    target = store.Store(tmp_path)
    for i, (cfg, t, g) in enumerate(zip(cfgs, T, G, strict=True)):
        target.append("gpu_runs", gpu_runs.ingest_result(
            result(T_step=t, memory_mib=g / 1024**2), cfg, RESNET, f"r{i}", "resnet", "dl"))
    target.append("gpu_runs", gpu_runs.ingest_result(
        result(), config(b=256), RESNET, "held", "resnet", "dl", source=store.EVALUATION))
    target.append("gpu_runs", gpu_runs.ingest_result(result(), config(), GPT2, "g", "gpt2", "dl"))
    loaded = gpu_runs.load_runs(target, "resnet")
    def order(c):
        return c.b, c.n_g

    assert sorted(loaded.cfgs, key=order) == sorted(cfgs, key=order)
    direct = gpu_fit.fit_gpu_modular(gpu_fit.GpuRuns(cfgs, T, G, [False] * len(cfgs)))
    assert gpu_fit.fit_gpu_modular(loaded) == pytest.approx(direct)
    assert len(gpu_runs.load_runs(target, "resnet", training=False).cfgs) == len(cfgs) + 1
    assert set(target.load("gpu_runs")["job_id"]) == {"resnet", "gpt2"}


def test_run_result_describes_a_run_without_cuda():
    pytest.importorskip("torch")
    recorder = gpu_metrics.StepRecorder(warmup=0)
    written = gpu_metrics.run_result(recorder, start_time=1.0, end_time=2.0, oom=True)
    assert written["oom"] and written["steps_measured"] == 0
    assert written["software"]["torch"]
    row = gpu_runs.ingest_result(written, config(), RESNET, "r", "j", "dl")
    assert isinstance(row, pd.DataFrame) and row["oom"].iloc[0]
