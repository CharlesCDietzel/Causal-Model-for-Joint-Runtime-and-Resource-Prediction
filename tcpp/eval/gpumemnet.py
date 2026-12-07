"""GPUMemNet (Yousefzadeh-Asl-Miandoab et al., EuroMLSys 2026): GPU memory as a class of bins.

Ported to JAX from itu-rad/GPUMemNet at 1029288 (Apache-2.0; Copyright 2025 Ehsan
Yousefzadeh-Asl-Miandoab, IT University of Copenhagen), and retrained on its public
datasets (CC-BY-4.0): generated MLPs, CNNs and transformers trained on one A100 (40 GB).
`experiments/external.py` fetches them, pinned by SHA-256.

GPUMemNet classifies a training job's peak GPU memory into bins: 1 GB wide for MLPs, 8 GB
for CNNs and transformers, with runs that ran out of memory put in the top bin. Its
estimator is an ensemble of small MLPs (Ensemble/models/mlp_models.py): member i has
``depth_i`` hidden layers of max(4, 8 / 2^j) units, each a linear layer (Xavier-uniform
weights, zero bias), batch normalization and ReLU, then a linear output; the ensemble
averages the members' logits. It is trained with cross-entropy and Adam (learning rate
0.001, batches of 128) for at most 600 epochs, stopping after 30 without a lower
validation loss and keeping the epoch with the lowest. Features are not scaled. Data are
split as its loaders do: 70% training, then the rest 34% test and 66% validation
(scikit-learn's train_test_split, seed 42).

Features per family (its ``*_data4mlp`` loaders):
- MLP: depth, batch size, parameters, activations, batch-normalization and dropout layers,
  and the activation function as a point on a half circle (sin, cos).
- CNN: depth, activations, activations x batch size, parameters, batch size, Conv2d,
  BatchNorm2d and Dropout counts, and the activation function (sin, cos). Residual and
  dense architectures are left out of training, as its loader does.
- Transformer: depth, activations, activations x batch size, parameters, batch size, and
  the counts of NonDynamicallyQuantizableLinear, Linear, LayerNorm and Dropout layers.

For our runs, `model_features` computes the same features from the run's model, as its
data cleaners (Data_Cleaner_scripts) computed them from model summaries. Its own test
pipeline for real models differs from the cleaners in places (a CNN's depth leaves out
activations); the cleaners define the training data, so they are followed:
- CNNs (`cnn_features`): every call of a Conv2d, BatchNorm2d, Dropout, AdaptiveAvgPool2d,
  Linear, Softmax or activation module is a layer of the depth and adds its output size
  per sample; the parameters are the convolution, batch-norm and linear layers'.
- Transformers (`transformer_features`): the modules in order, an Embedding adding
  sequence length x width, a Linear its output features, a LayerNorm or Dropout the last
  width. The attention's NonDynamicallyQuantizableLinear also counts as a Linear, and
  Hugging Face's Conv1D (GPT-2) as a Linear, as its test pipeline does. The parameters
  leave out nn.MultiheadAttention's and those held by modules with submodules, as its
  summaries did.
On 191 of 200 sampled transformer rows the features match exactly; the other 9 ran out of
memory and record 0 parameters. torchvision and timm models use the CNN estimator, Hugging
Face models the transformer one. The repository also has a transformer-based estimator,
which is not ported.

A predicted bin is reported as its midpoint (the top bin's, 45,000 MiB, means out of
memory on the A100), so it can be scored like the other memory baselines; `bin_of` gives
a measured peak's bin, for accuracy.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

ROOT = Path("results/external")
DATA = {"mlp": "MLP/mlp_data_step2.csv", "cnn": "CNN/cnn_data_step1.csv",
        "transformer": "Transformers/transformer_data.csv"}
MIB = 2.0**20
# Bin edges in MiB, and whether a bin includes its right edge (pandas.cut), per family.
BINS = {"mlp": ([1000, 2000, 3000, 4000, 5000, math.inf], True),
        "cnn": ([0, 8000, 16000, 24000, 32000, 40000, 50000], False),
        "transformer": ([0, 8000, 16000, 24000, 32000, 40000, 50000], False)}
OOM_MIB = 42000  # what its MLP-estimator loaders record for a run that ran out of memory
DEPTHS = {"mlp": (1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6),
          "cnn": (1, 2, 3, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5, 6),
          "transformer": (1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6)}
MAX_NEURONS, MIN_NEURONS = 8, 4
LEARNING_RATE, BATCH_SIZE = 1e-3, 128
MAX_EPOCHS, PATIENCE = 600, 30
BN_MOMENTUM, BN_EPS = 0.1, 1e-5
SPLIT_SEED = 42
FEATURES = {
    "mlp": ("Depth", "Batch Size", "Total Parameters", "Total Activations",
            "Batch Normalization Layers", "Dropout Layers", "activation_sin", "activation_cos"),
    "cnn": ("Depth", "Total Activations", "Total_Activations_Batch_Size", "Total Parameters",
            "Batch Size", "Conv2d Count", "BatchNorm2d Count", "Dropout Count",
            "activation_sin", "activation_cos"),
    "transformer": ("Depth", "Total Activations", "Total_Activations_Batch_Size",
                    "Total Parameters", "Batch Size", "NonDynamicallyQuantizableLinear Count",
                    "Linear Count", "LayerNorm Count", "Dropout Count"),
}
ACTIVATIONS = {
    "mlp": ("ELU", "GELU", "Identity", "LeakyReLU", "Mish", "PReLU", "ReLU", "SELU", "SiLU",
            "Softplus", "Tanh"),
    "cnn": ("ELU", "GELU", "LeakyReLU", "Mish", "PReLU", "ReLU", "SELU", "SiLU", "Softplus",
            "Tanh"),
}


def activation_encoding(kind: str, activation: str) -> tuple[float, float]:
    """The activation function as (sin, cos) of its position on a half circle."""
    names = ACTIVATIONS[kind]
    i = names.index(activation)
    return math.sin(i * math.pi / len(names)), math.cos(i * math.pi / len(names))


def labels(kind: str, memory_mib) -> np.ndarray:
    edges, right = BINS[kind]
    return pd.cut(np.asarray(memory_mib, float), bins=edges, labels=False,
                  right=right).astype(float)


def bin_of(kind: str, G_peak) -> np.ndarray:
    """The bin of a measured peak (bytes); NaN outside the bins."""
    return labels(kind, np.asarray(G_peak, float) / MIB)


def bin_value(kind: str, classes) -> np.ndarray:
    """A bin's midpoint in bytes; the open top bin of the MLP family, its lower edge."""
    edges = np.asarray(BINS[kind][0], float)
    low, high = edges[:-1], edges[1:]
    mid = np.where(np.isfinite(high), (low + high) / 2, low)
    return mid[np.asarray(classes, int)] * MIB


def public_dataset(kind: str, root: str | Path = ROOT) -> tuple[pd.DataFrame, np.ndarray]:
    """Its loader's features and labels for one family (``*_data4mlp``)."""
    df = pd.read_csv(Path(root) / "itu-rad/GPUMemNet/Datasets" / DATA[kind])
    if kind == "mlp":
        df = df.rename(columns={"Activation Function": "activation"})
    else:
        df["Total_Activations_Batch_Size"] = df["Total Activations"] * df["Batch Size"]
        df.loc[df["Status"] == "OOM_CRASH", "Max GPU Memory (MiB)"] = OOM_MIB
    if kind == "cnn":
        df = df.dropna(subset=["Activation Function"])
        df = df[~df["architecture"].isin(["residual", "dense"])]
        df = df.rename(columns={"Activation Function": "activation"})
    if kind in ACTIVATIONS:
        encoded = np.array([activation_encoding(kind, a) for a in df["activation"]])
        df = df.assign(activation_sin=encoded[:, 0], activation_cos=encoded[:, 1])
    return df[list(FEATURES[kind])].astype(float).reset_index(drop=True), labels(
        kind, df["Max GPU Memory (MiB)"])


def split(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Training, validation and test rows, as its loaders split them."""
    from sklearn.model_selection import train_test_split

    rows = np.arange(n)
    train, rest = train_test_split(rows, test_size=0.3, random_state=SPLIT_SEED)
    test, validation = train_test_split(rest, test_size=0.66, random_state=SPLIT_SEED)
    return train, validation, test


# The ensemble


def _xavier(key, fan_in, fan_out):
    bound = math.sqrt(6.0 / (fan_in + fan_out))
    return jax.random.uniform(key, (fan_in, fan_out), jnp.float32, -bound, bound)


def init_member(key, n_features: int, n_classes: int, depth: int) -> dict:
    sizes = [max(MIN_NEURONS, int(MAX_NEURONS * 0.5**i)) for i in range(depth)]
    keys = jax.random.split(key, depth + 1)
    hidden, width = [], n_features
    for k, size in zip(keys, sizes, strict=False):
        hidden.append({"w": _xavier(k, width, size), "b": jnp.zeros(size),
                       "scale": jnp.ones(size), "shift": jnp.zeros(size)})
        width = size
    return {"hidden": hidden, "out": {"w": _xavier(keys[-1], width, n_classes),
                                      "b": jnp.zeros(n_classes)}}


def init_ensemble(key, n_features: int, n_classes: int, depths) -> list[dict]:
    keys = jax.random.split(key, len(depths))
    return [init_member(k, n_features, n_classes, d) for k, d in zip(keys, depths, strict=True)]


def init_stats(params: list[dict]) -> list[list[dict]]:
    return [[{"mean": jnp.zeros_like(layer["b"]), "var": jnp.ones_like(layer["b"])}
             for layer in member["hidden"]] for member in params]


def forward(params, stats, x, training: bool):
    """Averaged logits; in training, batch statistics and the updated running ones."""
    logits, new_stats = [], []
    for member, member_stats in zip(params, stats, strict=True):
        h, updated = x, []
        for layer, running in zip(member["hidden"], member_stats, strict=True):
            h = h @ layer["w"] + layer["b"]
            if training:
                mean, var = h.mean(axis=0), h.var(axis=0)
                n = h.shape[0]
                updated.append({
                    "mean": (1 - BN_MOMENTUM) * running["mean"] + BN_MOMENTUM * mean,
                    "var": (1 - BN_MOMENTUM) * running["var"]
                    + BN_MOMENTUM * var * n / max(n - 1, 1)})
            else:
                mean, var = running["mean"], running["var"]
            h = (h - mean) / jnp.sqrt(var + BN_EPS) * layer["scale"] + layer["shift"]
            h = jnp.maximum(h, 0.0)
        logits.append(h @ member["out"]["w"] + member["out"]["b"])
        new_stats.append(updated)
    return jnp.mean(jnp.stack(logits), axis=0), new_stats


def _cross_entropy(logits, y):
    return -jnp.take_along_axis(jax.nn.log_softmax(logits), y[:, None], axis=1)[:, 0]


@jax.jit
def _step(params, adam, stats, x, y, t):
    def loss(p):
        logits, new_stats = forward(p, stats, x, training=True)
        return _cross_entropy(logits, y).mean(), new_stats

    (value, new_stats), grads = jax.value_and_grad(loss, has_aux=True)(params)
    m = jax.tree_util.tree_map(lambda m, g: 0.9 * m + 0.1 * g, adam["m"], grads)
    v = jax.tree_util.tree_map(lambda v, g: 0.999 * v + 0.001 * g**2, adam["v"], grads)
    params = jax.tree_util.tree_map(
        lambda p, m, v: p - LEARNING_RATE * (m / (1 - 0.9**t))
        / (jnp.sqrt(v / (1 - 0.999**t)) + 1e-8), params, m, v)
    return params, {"m": m, "v": v}, new_stats, value


@jax.jit
def _logits(params, stats, x):
    return forward(params, stats, x, training=False)[0]


@jax.jit
def _mean_loss(params, stats, x, y):
    return _cross_entropy(_logits(params, stats, x), y).mean()


@dataclass
class Estimator:
    """One family's trained ensemble."""

    kind: str
    params: list
    stats: list
    epochs: int  # epochs run, early stopping included
    best_epoch: int

    def predict_classes(self, features) -> np.ndarray:
        x = jnp.asarray(np.asarray(features, float), jnp.float32)
        return np.asarray(jnp.argmax(_logits(self.params, self.stats, x), axis=1))


def train_estimator(kind: str, x_train, y_train, x_val, y_val, seed: int = 0,
                    max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE) -> Estimator:
    n_classes = len(BINS[kind][0]) - 1
    params = init_ensemble(jax.random.PRNGKey(seed), x_train.shape[1], n_classes, DEPTHS[kind])
    stats = init_stats(params)
    adam = {"m": jax.tree_util.tree_map(jnp.zeros_like, params),
            "v": jax.tree_util.tree_map(jnp.zeros_like, params)}
    x_train, x_val = (jnp.asarray(np.asarray(a, float), jnp.float32) for a in (x_train, x_val))
    y_train, y_val = (jnp.asarray(np.asarray(a, int)) for a in (y_train, y_val))
    rng, t = np.random.default_rng(seed), 0
    best = (math.inf, params, stats, 0)
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        order = rng.permutation(len(y_train))
        for start in range(0, len(order), BATCH_SIZE):
            rows = order[start:start + BATCH_SIZE]
            t += 1
            params, adam, stats, _ = _step(params, adam, stats, x_train[rows], y_train[rows], t)
        loss = float(_mean_loss(params, stats, x_val, y_val))
        if loss < best[0]:
            best = (loss, params, stats, epoch)
        elif epoch - best[3] >= patience:
            break
    return Estimator(kind, best[1], best[2], epoch, best[3])


def fit_public(kind: str, root: str | Path = ROOT, seed: int = 0, **settings):
    """Train one family's estimator on its public data; returns it and its test accuracy."""
    features, y = public_dataset(kind, root)
    keep = np.isfinite(y)  # memory below the MLP family's first bin edge has no label
    x, y = features.to_numpy(float)[keep], y[keep].astype(int)
    train, validation, test = split(len(y))
    estimator = train_estimator(kind, x[train], y[train], x[validation], y[validation], seed,
                                **settings)
    accuracy = float(np.mean(estimator.predict_classes(x[test]) == y[test]))
    return estimator, accuracy


# Features of our runs' models


CNN_LAYERS = {"Conv2d": "conv2d", "BatchNorm2d": "batchnorm2d", "Dropout": "dropout",
              "AdaptiveAvgPool2d": "adaptive_avg_pool2d", "Linear": "linear",
              "Softmax": "softmax"}
CNN_ACTIVATIONS = ("ReLU6", "ReLU", "LeakyReLU", "PReLU", "ELU", "SELU", "GELU", "Tanh", "SiLU",
                   "Softplus", "Mish")


def _cnn_layer(name: str) -> tuple[str | None, str | None]:
    """A module class's layer type and activation, as its cleaner's patterns match it.

    The cleaner searches torchsummary lines for "Conv2d-", "BatchNorm2d-" and so on, so a
    class whose name ends with a listed one (FrozenBatchNorm2d) counts as it; of the
    activations, the longest that ends the name.
    """
    for key, kind in CNN_LAYERS.items():
        if name.endswith(key):
            return kind, None
    if name == "ReLU6":  # its test pipeline's reading
        return None, "ReLU"
    matches = [a for a in CNN_ACTIVATIONS if a != "ReLU6" and name.endswith(a)]
    return (None, max(matches, key=len)) if matches else (None, None)


def _summary_parameters(module) -> int:
    """torchsummary's count: the module's weight and bias, buffers or parameters."""
    import torch

    return sum(int(t.numel()) for t in (getattr(module, "weight", None),
                                        getattr(module, "bias", None))
               if isinstance(t, torch.Tensor))


def cnn_features(model, sample, batch_size: int, forward=None) -> np.ndarray:
    """The CNN estimator's features, from one forward pass of ``sample`` (one sample).

    As its data cleaner (Data_Cleaner_scripts/CNN/data_cleaner_cnn_step1.py) reads a
    torchsummary table: each call of a listed layer or activation module is a layer of
    the depth and adds its output size per sample to the activations; the parameters are
    those of the convolution, batch-normalization and linear calls. ``forward`` runs the
    model (default: the model on ``sample``).
    """
    import torch

    counts, activations, depth, total, params = Counter(), [], 0, 0, 0

    def hook(module, inputs, output):
        nonlocal depth, total, params
        kind, activation = _cnn_layer(type(module).__name__)
        if kind is None and activation is None:
            return
        depth += 1
        total += int(np.prod(output.shape[1:]))
        if kind in ("conv2d", "batchnorm2d", "linear"):
            params += _summary_parameters(module)
        if kind is not None:
            counts[kind] += 1
        else:
            activations.append(activation)

    handles = [m.register_forward_hook(hook) for m in model.modules()
               if not list(m.children())]
    try:
        with torch.no_grad():
            model.eval()
            (forward or model)(sample)
    finally:
        for handle in handles:
            handle.remove()
    activation = Counter(activations).most_common(1)[0][0] if activations else "ReLU"
    return np.array([depth, total, total * batch_size, params, batch_size, counts["conv2d"],
                     counts["batchnorm2d"], counts["dropout"],
                     *activation_encoding("cnn", activation)], float)


def _summarized_parameters(model) -> int:
    """Parameters as its model summaries count them, which its datasets record.

    Those count the parameters of modules whose forward runs: not a parameter held by a
    module with submodules (a positional encoding), nor nn.MultiheadAttention's, which
    calls its projections' weights directly.
    """
    import torch

    inside = [name for name, m in model.named_modules()
              if isinstance(m, torch.nn.MultiheadAttention)]
    return int(sum(p.numel() for name, m in model.named_modules() if not list(m.children())
                   and not any(name == a or name.startswith(a + ".") for a in inside)
                   for p in m.parameters()))


def transformer_features(model, sequence_length: int, batch_size: int) -> np.ndarray:
    """The transformer estimator's features, walking the model's modules in order."""
    counts, depth, total, current = Counter(), 0, 0, sequence_length
    for module in model.modules():
        if list(module.children()):
            continue
        name = type(module).__name__
        if name == "Embedding":
            current = sequence_length * module.embedding_dim
        elif name in ("NonDynamicallyQuantizableLinear", "Linear"):
            current = module.out_features
        elif name == "Conv1D":  # Hugging Face's GPT-2 layers, which its pipeline counts as Linear
            name = "Linear"
        elif name not in ("LayerNorm", "Dropout"):
            continue
        counts[name] += 1
        if name == "NonDynamicallyQuantizableLinear":
            counts["Linear"] += 1  # its data cleaner counts these as Linear layers too
        depth += 1
        total += current
    return np.array([depth, total, total * batch_size, _summarized_parameters(model), batch_size,
                     counts["NonDynamicallyQuantizableLinear"], counts["Linear"],
                     counts["LayerNorm"], counts["Dropout"]], float)


FAMILIES = {"torchvision": "cnn", "timm": "cnn", "huggingface": "transformer", "mlperf": "cnn"}


def _detection_forward(model):
    """A torchvision detection model's layers without its data-dependent post-processing.

    The backbone (with its FPN) and the head hold every layer the summary would list;
    anchor matching and box decoding have none, and cannot run on the meta device.
    """
    if hasattr(model, "backbone") and hasattr(model, "head"):
        return lambda images: model.head(list(model.backbone(images).values()))
    return None


def model_features(row: Mapping) -> tuple[str, np.ndarray]:
    """A GPU run's family and features, from its model built on the meta device."""
    import torch

    from tcpp.collect.gpu_runs import model_from_row
    from tcpp.eval.dnnperf_graph import BUILDERS

    spec = model_from_row(row)
    kind = FAMILIES.get(spec.source)
    if kind is None or spec.source not in BUILDERS:
        raise NotImplementedError(f"GPUMemNet has no estimator for {spec.source!r} models")
    b = int(row["b"])
    with torch.device("meta"):
        model, inputs, _ = BUILDERS[spec.source](spec)
        if kind == "cnn":
            return kind, cnn_features(model, inputs(1)[0], b, _detection_forward(model))
    return kind, transformer_features(model, int(spec.sample_shape[0]), b)


@dataclass
class GPUMemNet:
    """GPUMemNet's CNN and transformer estimators, retrained on its public data.

    ``fit`` ignores our runs: GPUMemNet is trained on its own generated models. It predicts
    G_peak (bytes) as the midpoint of the predicted bin; ``features`` maps a run's row to
    its family and feature vector (default `model_features`).
    """

    kinds: tuple[str, ...] = ("cnn", "transformer")
    root: str | Path = ROOT
    seed: int = 0
    features: Callable[[Mapping], tuple[str, np.ndarray]] = model_features
    settings: Mapping = field(default_factory=dict)  # train_estimator's max_epochs, patience
    estimators: dict[str, Estimator] = field(default_factory=dict)
    accuracy: dict[str, float] = field(default_factory=dict)  # on its own test split

    def fit(self, train_runs: pd.DataFrame | None = None):
        for kind in self.kinds:
            self.estimators[kind], self.accuracy[kind] = fit_public(
                kind, self.root, self.seed, **self.settings)
        return self

    def predict_classes(self, test_runs: pd.DataFrame) -> list[tuple[str, int]]:
        out = []
        for row in test_runs.to_dict("records"):
            kind, x = self.features(row)
            out.append((kind, int(self.estimators[kind].predict_classes(x[None, :])[0])))
        return out

    def predict(self, test_runs: pd.DataFrame) -> np.ndarray:
        return np.array([bin_value(kind, c) for kind, c in self.predict_classes(test_runs)],
                        float)
