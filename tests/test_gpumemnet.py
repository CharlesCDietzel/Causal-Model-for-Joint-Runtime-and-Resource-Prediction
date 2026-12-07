"""GPUMemNet (tcpp.eval.gpumemnet): its loaders, ensemble and features of real models."""

import math
from pathlib import Path

import jax
import numpy as np
import pandas as pd
import pytest

from tcpp.eval import gpumemnet as gm

PUBLIC = Path("results/external")


def write_public(root: Path, n: int = 600, seed: int = 0) -> Path:
    """Small CSVs in the format of GPUMemNet's CNN and transformer datasets.

    Memory grows with activations x batch size, so the bins are learnable.
    """
    rng = np.random.default_rng(seed)
    activations = rng.uniform(1e5, 1e7, n)
    batch = rng.integers(2, 64, n)
    memory = np.clip(activations * batch / 1.5e4 + 500, 0, 48000)
    oom = memory > 40000
    common = {"Depth": rng.integers(4, 40, n), "Total Activations": activations,
              "Total Parameters": rng.uniform(1e5, 1e8, n), "Batch Size": batch,
              "Max GPU Memory (MiB)": np.where(oom, 40369, memory),
              "Status": np.where(oom, "OOM_CRASH", "SUCCESSFUL"), "Dropout Count": 2}
    cnn = pd.DataFrame({**common, "Activation Function": rng.choice(["ReLU", "GELU", None], n),
                        "Conv2d Count": 8, "BatchNorm2d Count": 8,
                        "architecture": rng.choice(["pyramid", "uniform", "residual"], n)})
    transformer = pd.DataFrame({**common, "NonDynamicallyQuantizableLinear Count": 4,
                                "Linear Count": 13, "LayerNorm Count": 8})
    base = root / "itu-rad/GPUMemNet/Datasets"
    for kind, frame in (("cnn", cnn), ("transformer", transformer)):
        path = base / gm.DATA[kind]
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    return root


def test_bins_follow_its_loaders():
    # MLP bins include their right edge; CNN and transformer bins their left edge.
    assert gm.labels("mlp", [1000, 1000.5, 2000, 2000.5, 9000]).tolist()[1:] == [0, 0, 1, 4]
    assert np.isnan(gm.labels("mlp", [1000])[0])
    assert gm.labels("cnn", [0, 7999, 8000, gm.OOM_MIB, 49999]).tolist() == [0, 0, 1, 5, 5]
    assert gm.bin_value("cnn", [0, 5]).tolist() == [4000 * gm.MIB, 45000 * gm.MIB]
    assert gm.bin_value("mlp", 4) == 5000 * gm.MIB  # the open top bin: its lower edge
    assert gm.bin_of("transformer", [9000 * gm.MIB])[0] == 1


def test_activation_functions_lie_on_a_half_circle():
    assert gm.activation_encoding("cnn", "ELU") == (0.0, 1.0)
    sin, cos = gm.activation_encoding("cnn", "SELU")  # 6th of 10
    assert (sin, cos) == pytest.approx((math.sin(0.6 * math.pi), math.cos(0.6 * math.pi)))
    with pytest.raises(ValueError):
        gm.activation_encoding("cnn", "Identity")  # only the MLP family has it


def test_loaders_select_features_and_mark_out_of_memory_runs(tmp_path):
    root = write_public(tmp_path)
    raw = pd.read_csv(root / "itu-rad/GPUMemNet/Datasets" / gm.DATA["cnn"])
    features, y = gm.public_dataset("cnn", root)
    kept = raw.dropna(subset=["Activation Function"])
    kept = kept[kept["architecture"] != "residual"]
    assert list(features.columns) == list(gm.FEATURES["cnn"]) and len(features) == len(kept)
    assert np.array_equal(features["Total_Activations_Batch_Size"],
                          kept["Total Activations"] * kept["Batch Size"])
    assert (y[(kept["Status"] == "OOM_CRASH").to_numpy()] == 5).all()
    features, y = gm.public_dataset("transformer", root)
    assert list(features.columns) == list(gm.FEATURES["transformer"]) and len(y) == len(raw)


def test_the_split_is_its_loaders():
    train, validation, test = gm.split(3000)
    assert (len(train), len(validation), len(test)) == (2100, 594, 306)
    assert len(set(train) | set(validation) | set(test)) == 3000


def test_ensemble_members_narrow_and_average_their_logits():
    params = gm.init_ensemble(jax.random.PRNGKey(0), 5, 6, (1, 4))
    assert [layer["w"].shape for layer in params[1]["hidden"]] == [(5, 8), (8, 4), (4, 4),
                                                                    (4, 4)]
    stats = gm.init_stats(params)
    x = np.random.default_rng(0).normal(size=(10, 5)).astype(np.float32)
    both, _ = gm.forward(params, stats, x, training=False)
    one = [gm.forward([p], [s], x, training=False)[0] for p, s in zip(params, stats,
                                                                       strict=True)]
    assert np.allclose(both, (one[0] + one[1]) / 2, atol=1e-6)
    _, updated = gm.forward(params, stats, x, training=True)
    assert not np.allclose(updated[0][0]["mean"], 0.0)  # running statistics move


def test_the_ensemble_learns_bins_and_keeps_its_best_epoch(tmp_path):
    root = write_public(tmp_path, n=1500)
    estimator, accuracy = gm.fit_public("transformer", root, max_epochs=200, patience=20)
    assert accuracy > 0.8
    assert estimator.best_epoch <= estimator.epochs <= estimator.best_epoch + 20


def test_cnn_features_follow_its_data_cleaner():
    torch = pytest.importorskip("torch")
    with torch.device("meta"):
        model = torch.nn.Sequential(
            torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.BatchNorm2d(8),
                                torch.nn.SELU(), torch.nn.Dropout(0.1)),
            torch.nn.MaxPool2d(2),
            torch.nn.Sequential(torch.nn.Conv2d(8, 16, 3, padding=1), torch.nn.SELU()),
            torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(16, 10),
            torch.nn.Softmax(dim=1))
        x = gm.cnn_features(model, torch.randn(1, 3, 32, 32), 46)
    activations = 8 * 32 * 32 * 4 + 16 * 16 * 16 * 2 + 16 + 10 + 10  # pooling not counted
    parameters = (3 * 9 * 8 + 8) + 2 * 8 + (8 * 9 * 16 + 16) + (16 * 10 + 10)
    assert x[:8].tolist() == [9, activations, activations * 46, parameters, 46, 2, 1, 1]
    assert tuple(x[8:]) == pytest.approx(gm.activation_encoding("cnn", "SELU"))


def test_transformer_features_match_a_row_of_its_dataset():
    torch = pytest.importorskip("torch")

    class Generated(torch.nn.Module):  # its generator's 'standard' transformer
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(915448, 128)
            self.positional_encoding = torch.nn.Parameter(torch.zeros(1, 512, 128))
            layer = torch.nn.TransformerEncoderLayer(128, 4, 287, 0.33, batch_first=True)
            self.model = torch.nn.TransformerEncoder(layer, 8, enable_nested_tensor=False)
            self.fc_out = torch.nn.Linear(128, 735)

    with torch.device("meta"):
        x = gm.transformer_features(Generated(), 512, 64)
    # num_classes:735_embedding_size:128_num_layers:8_num_heads:4_ff_hidden_size:287_
    # seq_length:512_input_size:915448_batch_size:64 in transformer_data.csv
    assert x.tolist() == [66, 77007, 77007 * 64, 117867351, 64, 8, 25, 16, 24]


def test_gpumemnet_trains_on_public_data_and_predicts_bin_midpoints(tmp_path):
    root = write_public(tmp_path, n=1500)
    vectors = {"small": ("cnn", [10, 1e5, 1e5 * 4, 1e6, 4, 8, 8, 2, 0.0, 1.0]),
               "large": ("transformer", [10, 1e7, 1e7 * 63, 1e6, 63, 4, 13, 8, 2])}
    model = gm.GPUMemNet(root=root, settings={"max_epochs": 200, "patience": 20},
                         features=lambda row: (vectors[row["name"]][0],
                                               np.array(vectors[row["name"]][1])))
    model.fit(pd.DataFrame())  # our runs are not used
    assert set(model.accuracy) == {"cnn", "transformer"}
    runs = pd.DataFrame({"name": ["small", "large"]})
    (small_kind, small), (large_kind, large) = model.predict_classes(runs)
    assert (small_kind, large_kind) == ("cnn", "transformer") and small == 0 and large >= 4
    assert model.predict(runs).tolist() == [4000 * gm.MIB, gm.bin_value("transformer", large)]


def test_models_without_an_estimator_are_refused():
    pytest.importorskip("torch")
    row = {"model_name": "generated", "model_source": "synthetic", "model_revision": "1",
           "sample_shape": "[3, 32, 32]", "optimizer": "sgd", "model_config": "{}", "b": 2}
    with pytest.raises(NotImplementedError, match="synthetic"):
        gm.model_features(row)


def test_gpu_baselines_include_gpumemnet(tmp_path):
    from tcpp.eval import harness

    baselines = harness.gpu_baselines(external_root=tmp_path)
    assert isinstance(baselines["gpumemnet"], gm.GPUMemNet)
    assert baselines["gpumemnet"].root == tmp_path


@pytest.mark.slow
@pytest.mark.skipif(not (PUBLIC / "itu-rad/GPUMemNet").is_dir(),
                    reason="needs experiments/external.py fetch")
def test_retraining_reproduces_its_published_accuracy():
    # Its repository reports 0.97-0.98 (MLP), 0.78-0.82 (CNN), 0.84-0.87 (transformer).
    floors = {"mlp": 0.95, "cnn": 0.78, "transformer": 0.80}
    for kind, floor in floors.items():
        _, accuracy = gm.fit_public(kind, PUBLIC)
        assert accuracy >= floor, kind
