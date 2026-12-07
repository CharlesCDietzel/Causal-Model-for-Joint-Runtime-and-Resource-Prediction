"""TraPPM (Panner Selvam and Brorsson, MLSys workshop at NeurIPS 2023): semi-supervised GNNs.

Ported to JAX from karthickai/trappm at ef155de (MIT; Copyright 2023 Karthick Panner
Selvam). A model is its inference graph, exported to ONNX at the run's batch size and
profiled by onnx-tool 0.6.4, the version TraPPM vendors (its copy differs only in returning
the profile). Each operator is a node with 113 features (its trappm/features.py): the
operator type one-hot over 98 ONNX types, its first input's and output's shapes (each
padded to 6), and onnx-tool's MACs, parameters and memory. Six graph values (batch size,
node and edge counts, total MACs, parameters and memory) are standardized within the
graph, as its converter does.

- An unsupervised graph autoencoder (4 SAGEConv layers, 113 -> 1024 -> 512 -> 512 -> 512,
  each with batch normalization and ReLU; trained by PyG's GAE reconstruction loss on
  unlabeled model graphs) embeds each node; the embeddings are summed. Its weights
  (trappm/models/autoenc_343.pth) depend on the graphs only, not on any GPU, and its
  unlabeled graphs were not released, so they are loaded, not retrained.
- A supervised regressor, one per outcome: 2 SAGEConv layers (512 units, L2-normalized,
  ReLU, dropout 0.05) summed over nodes, joined with the autoencoder's sum and the graph
  values, then 2 dense layers of 512 (ReLU, dropout 0.05) and an output passed through
  -log(sigmoid), which keeps it positive. It is trained on our runs as TraPPM trains it:
  mean squared error on step time (ms) or memory (MiB), Adam at 0.001, one graph per step,
  100 epochs, keeping the epoch with the lowest training loss. Its released regressors
  were trained on A100 runs and take no hardware feature, so they would predict an A100.

TraPPM exported graphs with PyTorch 2.0's TorchScript exporter (``export_params=False``,
so weights are graph inputs and onnx-tool counts no parameters); the same exporter in
the installed PyTorch is used here. It de-duplicates weights that are identical at
initialization (zero-initialized layers) with Identity nodes, so their number depends on
the model's initialization. Exporting runs the model's forward pass on CPU at the run's
batch size. The graph is of inference, with no optimizer, precision or device feature;
TraPPM predicts one GPU, so a multi-GPU run is predicted as one GPU at its per-GPU batch.

onnx, onnx-tool and torch are imported on first use, so this module loads without them.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

ROOT = Path("results/external")
WEIGHTS = "karthickai/trappm/trappm/models"
CACHE = Path("results/graphs/trappm")
OPS = ("Sub", "Add", "Min", "Max", "Neg", "Div", "Mul", "Abs", "Ceil", "Exp", "Softmax", "Log",
       "ImageScaler", "InstanceNormalization", "Sqrt", "Pow", "Sin", "Cos", "Range", "Sigmoid",
       "Tanh", "HardSigmoid", "Relu", "PRelu", "LeakyRelu", "Sum", "NonMaxSuppression", "LRN",
       "Less", "LessOrEqual", "Not", "And", "Where", "Transpose", "Gemm", "MatMul", "Tile",
       "Gather", "Clip", "Reciprocal", "Relu6", "Constant", "Concat", "OneHot", "Einsum",
       "Unsqueeze", "Squeeze", "Shape", "Resize", "Upsample", "PoolBase", "AveragePool",
       "MaxPool", "Dropout", "GlobalAveragePool", "Expand", "Pad", "Identity", "Erf",
       "BatchNormalization", "Flatten", "ArgMax", "ArrayFeatureExtractor", "ZipMap", "Slice",
       "ReduceMean", "ReduceProd", "ReduceSum", "ReduceMin", "ReduceMax", "TopK", "Scan",
       "Compress", "Hardmax", "CategoryMapper", "LSTM", "Conv", "ReduceL2", "CumSum",
       "NonZero", "Equal", "Floor", "RoiAlign", "ScatterElements", "ScatterND", "Greater",
       "DequantizeLinear", "QuantizeLinear", "MatMulInteger", "QLinearMatMul", "QLinearConv",
       "ConvTranspose", "Reshape", "GRU", "ConstantOfShape", "Cast", "Split", "None")
NODE_DIM = len(OPS) + 6 + 6 + 3  # 113
STATIC_DIM = 6
HIDDEN = 512
DROPOUT = 0.05
EPOCHS = 100
LEARNING_RATE = 1e-3
BN_EPS = 1e-5
SEED = 1337
OPSET = 14  # PyTorch 2.0's default, which TraPPM's graphs were exported with
# Outcome -> scale to TraPPM's units: step time in ms, memory in MiB (NVML's used memory).
UNITS = {"T_step": 1e3, "G_peak": 1.0 / 2**20}


# Graphs


@dataclass
class TraPPMGraph:
    """A model's profiled ONNX graph: node features, directed edges and the graph values."""

    x: np.ndarray  # (nodes, 113)
    edges: np.ndarray  # (edges, 2) source and target node
    static: np.ndarray  # (6,) batch, nodes, edges, MACs, parameters, memory; not standardized

    def __post_init__(self):
        self.x = np.asarray(self.x, float).reshape(-1, NODE_DIM)
        self.edges = np.asarray(self.edges, int).reshape(-1, 2)
        self.static = np.asarray(self.static, float)

    def standardized_static(self) -> np.ndarray:
        """Its converter's standardization: within the graph, with the sample deviation."""
        return (self.static - self.static.mean()) / self.static.std(ddof=1)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part.npz")
        np.savez_compressed(partial, x=self.x, edges=self.edges, static=self.static)
        partial.rename(path)

    @classmethod
    def load(cls, path: str | Path) -> TraPPMGraph:
        with np.load(path) as data:
            return cls(data["x"], data["edges"], data["static"])


def _fill_tensor(tensor, rng: np.random.Generator) -> None:
    """Random values for an initializer exported without data (its fill_a_tensor)."""
    import onnx

    sizes = (len(tensor.float_data), len(tensor.double_data), len(tensor.int32_data),
             len(tensor.int64_data), len(tensor.uint64_data), len(tensor.raw_data) // 4)
    if max(sizes) > 0:
        return
    n = int(np.prod(tensor.dims))
    kind = onnx.TensorProto
    if tensor.data_type == kind.FLOAT:
        tensor.float_data[:] = rng.random(n) - 0.5
    elif tensor.data_type == kind.DOUBLE:
        tensor.double_data[:] = rng.random(n) - 0.5
    elif tensor.data_type == kind.COMPLEX64:
        tensor.float_data[:] = rng.random(2 * n) - 0.5
    elif tensor.data_type == kind.COMPLEX128:
        tensor.double_data[:] = rng.random(2 * n) - 0.5
    elif tensor.data_type == kind.INT64:
        tensor.int64_data[:] = (rng.random(n) * 127).astype(np.int64) - 64
    elif tensor.data_type in (kind.UINT32, kind.UINT64):
        tensor.uint64_data[:] = (rng.random(n) * 127).astype(np.uint64)
    elif tensor.data_type in (kind.UINT8, kind.INT8, kind.UINT16, kind.INT16, kind.INT32,
                              kind.BOOL, kind.FLOAT16, kind.BFLOAT16):
        tensor.int32_data[:] = (rng.random(n) * 127).astype(np.int32) - 64


def _prepare(model, seed: int = SEED) -> None:
    """Its converter's passes: fill weights without data; drop pooling's ceil_mode."""
    import onnx

    rng = np.random.default_rng(seed)
    for tensor in model.graph.initializer:
        _fill_tensor(tensor, rng)
    for node in model.graph.node:
        if node.op_type == "Constant":
            for attribute in node.attribute:
                if attribute.type == onnx.AttributeProto.TENSOR:
                    _fill_tensor(attribute.t, rng)
        if node.op_type.endswith("Pool"):
            for attribute in [a for a in node.attribute if a.name == "ceil_mode"]:
                node.attribute.remove(attribute)


def _padded(shape) -> list[float]:
    values = [float(v) for v in np.array(shape).flatten().tolist()]
    if len(values) > 6:
        raise ValueError(f"a shape of more than 6 values ({shape}) has no TraPPM feature")
    return values + [0.0] * (6 - len(values))


def onnx_graph(model, batch: int | None = None) -> TraPPMGraph:
    """Profile an ONNX model with onnx-tool and build TraPPM's graph (its onnx_to_nx).

    Its converter takes the batch size from the first node with a nonzero first input
    dimension: the input convolution in its vision graphs, but a mask or shape operation
    (giving 1) in Hugging Face transformers. Given ``batch``, the graph value is that.
    """
    from onnx_tool.graph import Graph

    _prepare(model)
    graph = Graph(model.graph)
    graph.graph_reorder()
    graph.shape_infer(None)
    graph.profile()
    if not graph.valid_profile:
        raise ValueError("onnx-tool could not profile the model")
    order, edges, rows, first = {}, set(), {}, None
    for node in graph.nodemap.values():
        if not first:  # its converter skips nodes whose first dimension is 0
            first = node.inshape[0]
        for other in node.nextnodes:
            edges.add((node.name, other.name))
            order.setdefault(node.name, len(order))
            order.setdefault(other.name, len(order))
        for other in node.prevnodes:
            edges.add((other.name, node.name))
            order.setdefault(other.name, len(order))
            order.setdefault(node.name, len(order))
        order.setdefault(node.name, len(order))
        op = node.op_type if node.op_type in OPS else "None"
        one_hot = [0.0] * len(OPS)
        one_hot[OPS.index(op)] = 1.0
        rows[node.name] = (one_hot + _padded(node.inshape) + _padded(node.outshape)
                           + [float(node.macs), float(node.params), float(node.memory)])
    names = sorted(order, key=order.get)
    x = np.array([rows[name] for name in names], float)
    index = {name: i for i, name in enumerate(names)}
    edge_array = np.array(sorted((index[a], index[b]) for a, b in edges), int).reshape(-1, 2)
    static = [first if batch is None else batch, len(names), len(edges), graph.macs,
              graph.params, graph.memory]
    return TraPPMGraph(x, edge_array, np.array(static, float))


def export_onnx(model, inputs: tuple):
    """The model's inference graph, as TraPPM exported it (TorchScript, without weights)."""
    import onnx
    import torch

    buffer = io.BytesIO()
    with torch.no_grad(), warnings.catch_warnings():
        # The TorchScript exporter is deprecated; it is the one TraPPM's graphs came from.
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(model.eval(), inputs, buffer, export_params=False, dynamo=False,
                          opset_version=OPSET)
    return onnx.load_from_string(buffer.getvalue())


def _Logits(model):  # noqa: N802 - builds a module
    """The model returning its output tensors alone, as TraPPM's timm models did.

    A detection model's detections (boxes, scores and labels per image) are returned as a
    tuple of tensors. Their non-maximum suppression is scripted when traced, so it exports
    as an ONNX If holding both branches, which onnx-tool profiles as one node; the graph
    therefore does not depend on how many boxes the (untrained) model detects.

    Hugging Face models return an output object, with a key-value cache for GPT-2 that the
    exporter cannot trace; the cache is turned off and the logits kept. They are given an
    attention mask of ones, as for inference: without one, transformers checks the
    positions for packed sequences with torch.diff, which opset 14 cannot export. Their
    attention is transformers' eager one, explicit matrix products as in the timm vision
    transformers TraPPM was trained on: onnx-tool 0.6.4 infers a wrong shape for the Where
    that scaled-dot-product attention exports to.
    """
    import torch

    hugging_face = hasattr(model, "config")
    if getattr(getattr(model, "config", None), "use_cache", None) is not None:
        model.config.use_cache = False
    if hugging_face and hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation("eager")

    class Logits(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, x):
            if hugging_face:
                out = self.model(input_ids=x, attention_mask=torch.ones_like(x))
            else:
                out = self.model(x)
            if isinstance(out, torch.Tensor):
                return out
            if isinstance(out, list) and out and isinstance(out[0], dict):
                # Detections, one dict per image: their tensors, in order.
                return tuple(t for image in out for t in image.values())
            return out.logits if hasattr(out, "logits") else out[0]

    return Logits()


def model_graph(spec, b: int) -> TraPPMGraph:
    """A ModelSpec's graph at batch size ``b``: built on CPU, exported and profiled."""
    import torch

    from tcpp.eval.dnnperf_graph import BUILDERS

    if spec.source not in BUILDERS:
        raise NotImplementedError(f"no model builder for {spec.source!r} models: add one to "
                                  "dnnperf_graph.BUILDERS")
    with torch.device("cpu"):
        model, inputs, _ = BUILDERS[spec.source](spec)
        return onnx_graph(export_onnx(_Logits(model), inputs(int(b))[:1]), batch=int(b))


def row_graph(row: Mapping, cache: str | Path | None = CACHE) -> TraPPMGraph:
    """A GPU run's graph, at its per-GPU batch size, cached by model, batch and torch."""
    import torch

    from tcpp.collect.gpu_runs import model_from_row

    spec = model_from_row(row)
    if cache is None:
        return model_graph(spec, int(row["b"]))
    described = json.dumps([asdict(spec), int(row["b"]), torch.__version__], sort_keys=True,
                           default=list)
    path = Path(cache) / f"{hashlib.sha256(described.encode()).hexdigest()[:20]}.npz"
    if path.is_file():
        return TraPPMGraph.load(path)
    graph = model_graph(spec, int(row["b"]))
    graph.save(path)
    return graph


# The networks


def _sage(layer, x, src, dst, n, normalize: bool):
    """PyG's SAGEConv: the mean of in-neighbors through lin_l, plus the node through lin_r."""
    total = jax.ops.segment_sum(x[src], dst, num_segments=n)
    count = jax.ops.segment_sum(jnp.ones_like(src, x.dtype), dst, num_segments=n)
    mean = total / jnp.maximum(count, 1.0)[:, None]
    out = mean @ layer["lin_l"]["w"].T + layer["lin_l"]["b"] + x @ layer["lin_r"]["w"].T
    if normalize:
        out = out / jnp.maximum(jnp.linalg.norm(out, axis=-1, keepdims=True), 1e-12)
    return out


def encode(gae: dict, x, src, dst, node_mask):
    """The autoencoder's node embeddings (inference: running statistics, no dropout), summed."""
    n = x.shape[0]
    h = x
    for i in range(1, 5):
        h = _sage(gae[f"conv{i}"], h, src, dst, n, normalize=False)
        bn = gae[f"bn{i}"]
        h = (h - bn["mean"]) / jnp.sqrt(bn["var"] + BN_EPS) * bn["scale"] + bn["shift"]
        h = jax.nn.relu(h)
    return jnp.sum(h * node_mask[:, None], axis=0)


def _dropout(key, x, p):
    keep = jax.random.bernoulli(key, 1.0 - p, x.shape)
    return jnp.where(keep, x / (1.0 - p), 0.0)


def regress(params: dict, x, src, dst, node_mask, z, key=None):
    """The downstream regressor; ``key`` turns dropout on (training)."""
    keys = list(jax.random.split(key, 4)) if key is not None else [None] * 4

    def drop(h, k):
        return h if k is None else _dropout(k, h, DROPOUT)

    n = x.shape[0]
    h = drop(jax.nn.relu(_sage(params["conv1"], x, src, dst, n, normalize=True)), keys[0])
    h = drop(jax.nn.relu(_sage(params["conv2"], h, src, dst, n, normalize=True)), keys[1])
    h = jnp.concatenate([jnp.sum(h * node_mask[:, None], axis=0), z])
    h = drop(jax.nn.relu(h @ params["fc1"]["w"].T + params["fc1"]["b"]), keys[2])
    h = drop(jax.nn.relu(h @ params["fc2"]["w"].T + params["fc2"]["b"]), keys[3])
    out = h @ params["predictor"]["w"].T + params["predictor"]["b"]
    return -jax.nn.log_sigmoid(out)[0]


def _linear(key, fan_in, fan_out, bias=True):
    bound = 1.0 / math.sqrt(fan_in)  # PyTorch's and PyG's default initialization
    k1, k2 = jax.random.split(key)
    layer = {"w": jax.random.uniform(k1, (fan_out, fan_in), jnp.float32, -bound, bound)}
    if bias:
        layer["b"] = jax.random.uniform(k2, (fan_out,), jnp.float32, -bound, bound)
    return layer


def init_regressor(key) -> dict:
    k = jax.random.split(key, 7)
    return {
        "conv1": {"lin_l": _linear(k[0], NODE_DIM, HIDDEN), "lin_r": _linear(k[1], NODE_DIM,
                                                                             HIDDEN, False)},
        "conv2": {"lin_l": _linear(k[2], HIDDEN, HIDDEN), "lin_r": _linear(k[3], HIDDEN, HIDDEN,
                                                                           False)},
        "fc1": _linear(k[4], 2 * HIDDEN + STATIC_DIM, HIDDEN),
        "fc2": _linear(k[5], HIDDEN, HIDDEN),
        "predictor": _linear(k[6], HIDDEN, 1),
    }


def _sage_weights(state, prefix):
    lin = {"lin_l": {"w": state[f"{prefix}.lin_l.weight"], "b": state[f"{prefix}.lin_l.bias"]},
           "lin_r": {"w": state[f"{prefix}.lin_r.weight"]}}
    return jax.tree_util.tree_map(jnp.asarray, lin)


def _state(path: str | Path) -> dict:
    import torch

    # The weights are pickles: load tensors only.
    state = torch.load(path, map_location="cpu", weights_only=True)
    return {k: v.numpy().astype(np.float32) for k, v in state.items()
            if not k.endswith("num_batches_tracked")}


def load_autoencoder(path: str | Path) -> dict:
    state = _state(path)
    gae = {}
    for i in range(1, 5):
        gae[f"conv{i}"] = _sage_weights(state, f"encoder.conv{i}")
        gae[f"bn{i}"] = {k: jnp.asarray(state[f"encoder.bn{i}.{name}"]) for k, name in
                         (("scale", "weight"), ("shift", "bias"), ("mean", "running_mean"),
                          ("var", "running_var"))}
    return gae


def load_regressor(path: str | Path) -> dict:
    """One of its released (A100) regressors, for checking the port."""
    state = _state(path)
    dense = {name: {"w": jnp.asarray(state[f"{key}.weight"]),
                    "b": jnp.asarray(state[f"{key}.bias"])}
             for name, key in (("fc1", "fc_1"), ("fc2", "fc_2"), ("predictor", "predictor"))}
    return {"conv1": _sage_weights(state, "graph_conv_1"),
            "conv2": _sage_weights(state, "graph_conv_2"), **dense}


# Batching: graphs padded to powers of two, so a few shapes are compiled.


@dataclass
class _Padded:
    x: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    node_mask: np.ndarray

    def arrays(self):
        return self.x, self.src, self.dst, self.node_mask


def _bucket(n: int) -> int:
    return max(16, 1 << math.ceil(math.log2(max(n, 1))))


def pad(graph: TraPPMGraph) -> _Padded:
    """Pad to powers of two, keeping a padding node: padding edges join it to itself."""
    n, m = _bucket(len(graph.x) + 1), _bucket(len(graph.edges))
    x = np.zeros((n, NODE_DIM), np.float32)
    x[:len(graph.x)] = graph.x
    src = np.full(m, n - 1, np.int32)
    dst = np.full(m, n - 1, np.int32)
    src[:len(graph.edges)], dst[:len(graph.edges)] = graph.edges[:, 0], graph.edges[:, 1]
    mask = np.zeros(n, np.float32)
    mask[:len(graph.x)] = 1.0
    return _Padded(x, src, dst, mask)


_encode = jax.jit(encode)
_regress = jax.jit(regress)


def embedding(gae: dict, graph: TraPPMGraph) -> np.ndarray:
    """z: the autoencoder's summed embedding and the standardized graph values."""
    summed = np.asarray(_encode(gae, *pad(graph).arrays()))
    return np.concatenate([summed, graph.standardized_static()]).astype(np.float32)


def predict_graph(params: dict, gae: dict, graph: TraPPMGraph) -> float:
    return float(_regress(params, *pad(graph).arrays(), jnp.asarray(embedding(gae, graph))))


@jax.jit
def _step(params, adam, x, src, dst, mask, z, y, key, t):
    def loss(p):
        return (regress(p, x, src, dst, mask, z, key) - y) ** 2

    value, grads = jax.value_and_grad(loss)(params)
    m = jax.tree_util.tree_map(lambda m, g: 0.9 * m + 0.1 * g, adam["m"], grads)
    v = jax.tree_util.tree_map(lambda v, g: 0.999 * v + 0.001 * g**2, adam["v"], grads)
    params = jax.tree_util.tree_map(
        lambda p, m, v: p - LEARNING_RATE * (m / (1 - 0.9**t))
        / (jnp.sqrt(v / (1 - 0.999**t)) + 1e-8), params, m, v)
    return params, {"m": m, "v": v}, value


def train_regressor(gae: dict, graphs: Sequence[TraPPMGraph], y: np.ndarray,
                    epochs: int = EPOCHS, seed: int = SEED) -> dict:
    """TraPPM's training: one graph per step, keeping the epoch of lowest training loss."""
    padded = [pad(g) for g in graphs]
    zs = [jnp.asarray(embedding(gae, g)) for g in graphs]
    params = init_regressor(jax.random.PRNGKey(seed))
    adam = {"m": jax.tree_util.tree_map(jnp.zeros_like, params),
            "v": jax.tree_util.tree_map(jnp.zeros_like, params)}
    key, rng, t = jax.random.PRNGKey(seed + 1), np.random.default_rng(seed), 0
    best, best_loss = params, math.inf
    for _ in range(epochs):
        total = 0.0
        for i in rng.permutation(len(graphs)):
            t += 1
            key, sub = jax.random.split(key)
            params, adam, value = _step(params, adam, *padded[i].arrays(), zs[i],
                                        jnp.float32(y[i]), sub, t)
            total += float(value)
        if total / len(graphs) < best_loss:
            best, best_loss = params, total / len(graphs)
    return best


# The baseline


def _graph_key(row: Mapping) -> tuple:
    return (row["model_name"], row["model_source"], row["model_revision"], row["model_config"],
            row["sample_shape"], int(row["b"]))


@dataclass
class TraPPM:
    """TraPPM for one outcome of the GPU runs table: ``T_step`` (s) or ``G_peak`` (bytes).

    The autoencoder is TraPPM's released one (``root``/karthickai/trappm, fetched by
    `experiments/external.py`); the regressor is trained on the runs given to ``fit``,
    the single-GPU runs that finished by default. ``graphs`` maps a run's row to its graph
    (default `row_graph`).
    """

    target: str = "T_step"
    root: str | Path = ROOT
    graphs: Callable[[Mapping], TraPPMGraph] = row_graph
    single_gpu: bool = True
    epochs: int = EPOCHS
    seed: int = SEED
    gae: dict | None = None
    params: dict | None = None
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.target not in UNITS:
            raise ValueError(f"TraPPM predicts {tuple(UNITS)}, not {self.target!r}")

    def _graph(self, row: Mapping) -> TraPPMGraph:
        key = _graph_key(row)
        if key not in self._cache:
            self._cache[key] = self.graphs(row)
        return self._cache[key]

    def training_rows(self, runs: pd.DataFrame) -> pd.DataFrame:
        keep = ~runs["oom"].astype(bool) & np.isfinite(runs[self.target].to_numpy(float))
        if self.single_gpu:
            keep &= (runs["m"] * runs["n_g"]) == 1
        return runs[keep]

    def fit(self, train_runs: pd.DataFrame):
        rows = self.training_rows(train_runs).to_dict("records")
        if not rows:
            raise ValueError(f"no runs to train TraPPM on for {self.target}")
        if self.gae is None:
            self.gae = load_autoencoder(Path(self.root) / WEIGHTS / "autoenc_343.pth")
        y = np.array([row[self.target] for row in rows], float) * UNITS[self.target]
        self.params = train_regressor(self.gae, [self._graph(row) for row in rows], y,
                                      self.epochs, self.seed)
        return self

    def predict(self, test_runs: pd.DataFrame) -> np.ndarray:
        rows = test_runs.to_dict("records")
        out = [predict_graph(self.params, self.gae, self._graph(row)) for row in rows]
        return np.array(out, float) / UNITS[self.target]
