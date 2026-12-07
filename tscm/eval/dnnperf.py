"""DNNPerf (Gao et al., ICSE-SEIP 2023): a GNN over the training graph predicts step time or memory.

Reimplemented in JAX from the paper; no code or data was released. A run is its training
step's operator graph (`dnnperf_graph`) plus its device. One model is trained per outcome:
time per training step, or peak GPU memory.

- Node features (its Table I): operator type, one-hot; hyperparameters, one slot per
  operator and argument seen in training; input, output, weight and weight-gradient bytes;
  FLOPs; and the device's peak FLOPS and memory capacity. Edge features (Table II): edge
  type (forward or backward), one-hot; the delivered tensor's bytes; and the device's
  memory bandwidth. Every feature is min-max scaled over the training graphs' nodes and
  edges.
- The Attention-based Node-Edge Encoder (ANEE), with its matrices shared across rounds:
  ``h' = LeakyReLU(W_u h)``; ``e = sigmoid(a^T [h'_s || h'_d] * W_e e)``;
  ``h = LeakyReLU(sum over in-edges of softmax(W_m e) * h'_s)``. A node's new vector is
  the sum of its in-edges' messages, as the paper writes it, so a node without in-edges
  (an input, an in-place update of a parameter) passes nothing on after the first round.
- The graph's vector is the sum of its nodes', which a multilayer perceptron (512, 128 and
  16 hidden units) maps to the outcome. For PyTorch graphs the paper adds batch
  normalization before the perceptron, uses 2 rounds and a learning rate of 0.001, and
  trains 200 epochs; those are the settings here. Adam, batches of 64 graphs and mean
  squared error, on step time in milliseconds and memory in gigabytes (its units).

The paper leaves the perceptron's activation unstated; LeakyReLU (as in ANEE) is used. Its
temporary-tensor feature (operator workspaces) is not visible in a PyTorch trace and is
left out. DNNPerf predicts one GPU: by default it trains on single-GPU runs, and a run on
N GPUs is predicted as one GPU at the same per-GPU batch (``ErnestGpu`` is the multi-GPU
baseline). Runs that ran out of memory are left out of training, since their G_peak is a
lower bound.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from tscm.eval import dnnperf_graph
from tscm.eval.dnnperf_graph import TENSOR_FEATURES, OpGraph

HIDDEN = (512, 128, 16)
ROUNDS = 2  # message-passing rounds, the paper's PyTorch setting
EPOCHS = 200
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
LEAKY_SLOPE = 0.01
BN_MOMENTUM, BN_EPS = 0.1, 1e-5  # PyTorch's BatchNorm1d defaults
UNKNOWN = "<unknown>"
# Outcome -> scale to the paper's units: step time in ms, memory in GB.
UNITS = {"T_step": 1e3, "G_peak": 1e-9}
NODE_DEVICE = ("F_gpu", "R_gpu")  # peak FLOPS, memory capacity
EDGE_DEVICE = ("B_mem",)  # memory bandwidth


def _device(row: Mapping, columns: Sequence[str]) -> np.ndarray:
    values = [row.get(c, np.nan) for c in columns]
    return np.array([0.0 if v is None or pd.isna(v) else float(v) for v in values])


@dataclass
class Encoded:
    """One graph's scaled features: nodes (n, N1), edges (E, N2), and each edge's ends."""

    nodes: np.ndarray
    edges: np.ndarray
    src: np.ndarray
    dst: np.ndarray


@dataclass
class Features:
    """DNNPerf's node and edge features, with vocabularies and ranges from training graphs."""

    ops: list[str] = field(default_factory=list)
    hyper: list[str] = field(default_factory=list)
    node_range: tuple[np.ndarray, np.ndarray] | None = None
    edge_range: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def node_dim(self) -> int:
        return len(self.ops) + len(self.hyper) + len(TENSOR_FEATURES) + 1 + len(NODE_DEVICE)

    @property
    def edge_dim(self) -> int:
        return 2 + 1 + len(EDGE_DEVICE)

    def raw_nodes(self, graph: OpGraph, row: Mapping) -> np.ndarray:
        n = graph.n_nodes
        op_index = {op: i for i, op in enumerate(self.ops)}
        ops = np.zeros((n, len(self.ops)))
        ops[np.arange(n), [op_index.get(op, op_index[UNKNOWN]) for op in graph.ops]] = 1.0
        hyper_index = {name: i for i, name in enumerate(self.hyper)}
        hyper = np.zeros((n, len(self.hyper)))
        for node, values in enumerate(graph.hyper):
            for name, value in values.items():
                if name in hyper_index:
                    hyper[node, hyper_index[name]] = value
        device = np.broadcast_to(_device(row, NODE_DEVICE), (n, len(NODE_DEVICE)))
        return np.hstack([ops, hyper, graph.tensors, graph.flops[:, None], device])

    def raw_edges(self, graph: OpGraph, row: Mapping) -> np.ndarray:
        kind = np.column_stack([~graph.edge_backward, graph.edge_backward]).astype(float)
        device = np.broadcast_to(_device(row, EDGE_DEVICE), (len(graph.edges), len(EDGE_DEVICE)))
        return np.hstack([kind, graph.edge_bytes[:, None], device])

    def fit(self, pairs: Sequence[tuple[OpGraph, Mapping]]) -> Features:
        self.ops = sorted({op for graph, _ in pairs for op in graph.ops}) + [UNKNOWN]
        self.hyper = sorted({name for graph, _ in pairs for h in graph.hyper for name in h})
        nodes = np.vstack([self.raw_nodes(g, row) for g, row in pairs])
        edges = np.vstack([self.raw_edges(g, row) for g, row in pairs])
        self.node_range = nodes.min(axis=0), nodes.max(axis=0)
        self.edge_range = edges.min(axis=0), edges.max(axis=0)
        return self

    @staticmethod
    def _scale(values: np.ndarray, value_range) -> np.ndarray:
        low, high = value_range
        span = np.where(high > low, high - low, 1.0)  # scikit-learn's MinMaxScaler
        return (values - low) / span

    def transform(self, graph: OpGraph, row: Mapping) -> Encoded:
        return Encoded(self._scale(self.raw_nodes(graph, row), self.node_range).astype(np.float32),
                       self._scale(self.raw_edges(graph, row), self.edge_range).astype(np.float32),
                       graph.edges[:, 0].astype(np.int32), graph.edges[:, 1].astype(np.int32))


# The network


def _leaky(x):
    return jnp.where(x >= 0, x, LEAKY_SLOPE * x)


def _uniform(key, shape, fan_in):
    bound = 1.0 / math.sqrt(fan_in)  # PyTorch's nn.Linear initialization
    return jax.random.uniform(key, shape, jnp.float32, -bound, bound)


def init_params(key, node_dim: int, edge_dim: int, hidden=HIDDEN) -> dict:
    keys = jax.random.split(key, 4 + 2 * (len(hidden) + 1))
    params = {
        "W_u": _uniform(keys[0], (node_dim, node_dim), node_dim),
        "W_e": _uniform(keys[1], (edge_dim, edge_dim), edge_dim),
        "W_m": _uniform(keys[2], (edge_dim, node_dim), edge_dim),
        "a": _uniform(keys[3], (2 * node_dim,), 2 * node_dim),
        "bn": {"scale": jnp.ones(node_dim), "shift": jnp.zeros(node_dim)},
        "mlp": [],
    }
    sizes = (node_dim, *hidden, 1)
    for i, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
        params["mlp"].append({"w": _uniform(keys[4 + 2 * i], (fan_in, fan_out), fan_in),
                              "b": _uniform(keys[5 + 2 * i], (fan_out,), fan_in)})
    return params


def anee(params, nodes, edges, src, dst, node_mask, edge_mask, rounds: int = ROUNDS):
    """The node-edge encoder on one (padded) graph; returns the sum of its node vectors."""
    n, half = nodes.shape[0], nodes.shape[1]
    h, e = nodes, edges
    for _ in range(rounds):
        local = _leaky(h @ params["W_u"])
        attention = local[src] @ params["a"][:half] + local[dst] @ params["a"][half:]
        e = jax.nn.sigmoid(attention[:, None] * (e @ params["W_e"]))
        message = jax.nn.softmax(e @ params["W_m"], axis=-1) * local[src]
        h = _leaky(jax.ops.segment_sum(message * edge_mask[:, None], dst, num_segments=n))
    return jnp.sum(h * node_mask[:, None], axis=0)


def _readouts(params, batch, rounds):
    encode = jax.checkpoint(lambda graph: anee(params, *graph, rounds=rounds))
    return jax.lax.map(encode, batch)


def head(params, readout, stats, mask=None):
    """Batch normalization and the perceptron. With ``mask`` (training), batch statistics."""
    if mask is None:
        mean, var = stats["mean"], stats["var"]
    else:
        weights = mask / mask.sum()
        mean = weights @ readout
        var = weights @ (readout - mean) ** 2
    x = (readout - mean) / jnp.sqrt(var + BN_EPS) * params["bn"]["scale"] + params["bn"]["shift"]
    for i, layer in enumerate(params["mlp"]):
        x = x @ layer["w"] + layer["b"]
        if i < len(params["mlp"]) - 1:
            x = _leaky(x)
    return x[:, 0], mean, var


def _loss(params, batch, target, mask, rounds):
    readout = _readouts(params, batch, rounds)
    predicted, mean, var = head(params, readout, None, mask)
    loss = jnp.sum(mask * (predicted - target) ** 2) / mask.sum()
    return loss, (mean, var)


def _make_step(rounds: int, lr: float):
    @jax.jit
    def step(params, adam, stats, batch, target, mask, t):
        (loss, (mean, var)), grads = jax.value_and_grad(_loss, has_aux=True)(
            params, batch, target, mask, rounds)
        m = jax.tree_util.tree_map(lambda m, g: 0.9 * m + 0.1 * g, adam["m"], grads)
        v = jax.tree_util.tree_map(lambda v, g: 0.999 * v + 0.001 * g**2, adam["v"], grads)
        params = jax.tree_util.tree_map(
            lambda p, m, v: p - lr * (m / (1 - 0.9**t)) / (jnp.sqrt(v / (1 - 0.999**t)) + 1e-8),
            params, m, v)
        # Running statistics as PyTorch keeps them: the variance unbiased.
        count = mask.sum()
        stats = {"mean": (1 - BN_MOMENTUM) * stats["mean"] + BN_MOMENTUM * mean,
                 "var": (1 - BN_MOMENTUM) * stats["var"]
                 + BN_MOMENTUM * var * count / jnp.maximum(count - 1, 1)}
        return params, {"m": m, "v": v}, stats, loss
    return step


@partial(jax.jit, static_argnames="rounds")
def _predict_batch(params, stats, batch, rounds):
    return head(params, _readouts(params, batch, rounds), stats)[0]


def _bucket(n: int, floor: int = 64) -> int:
    return max(floor, 1 << max(0, math.ceil(math.log2(max(n, 1)))))


def _pad(graphs: Sequence[Encoded], slots: int):
    """Graphs padded to one node and edge count (powers of two) and stacked, with masks."""
    n = _bucket(max(g.nodes.shape[0] for g in graphs))
    m = _bucket(max(len(g.src) for g in graphs))
    node_dim, edge_dim = graphs[0].nodes.shape[1], graphs[0].edges.shape[1]
    nodes = np.zeros((slots, n, node_dim), np.float32)
    edges = np.zeros((slots, m, edge_dim), np.float32)
    src = np.zeros((slots, m), np.int32)
    dst = np.zeros((slots, m), np.int32)
    node_mask = np.zeros((slots, n), np.float32)
    edge_mask = np.zeros((slots, m), np.float32)
    for i, g in enumerate(graphs):
        k, j = g.nodes.shape[0], len(g.src)
        nodes[i, :k], edges[i, :j], src[i, :j], dst[i, :j] = g.nodes, g.edges, g.src, g.dst
        node_mask[i, :k], edge_mask[i, :j] = 1.0, 1.0
    return nodes, edges, src, dst, node_mask, edge_mask


def _batches(n: int, rng: np.random.Generator | None):
    """Batches of at most 64 graphs, as even as possible, so none has a single graph."""
    order = rng.permutation(n) if rng is not None else np.arange(n)
    return np.array_split(order, math.ceil(n / BATCH_SIZE)) if n else []


def train(graphs: Sequence[Encoded], target: np.ndarray, node_dim: int, edge_dim: int,
          epochs: int = EPOCHS, lr: float = LEARNING_RATE, rounds: int = ROUNDS,
          seed: int = 0):
    """Train DNNPerf on encoded graphs; returns parameters and batch-norm statistics."""
    params = init_params(jax.random.PRNGKey(seed), node_dim, edge_dim)
    adam = {"m": jax.tree_util.tree_map(jnp.zeros_like, params),
            "v": jax.tree_util.tree_map(jnp.zeros_like, params)}
    stats = {"mean": jnp.zeros(node_dim), "var": jnp.ones(node_dim)}
    step, rng, t = _make_step(rounds, lr), np.random.default_rng(seed), 0
    target = np.asarray(target, np.float32)
    slots = min(BATCH_SIZE, len(graphs))
    for _ in range(epochs):
        for rows in _batches(len(graphs), rng):
            t += 1
            batch = _pad([graphs[i] for i in rows], slots)
            y = np.zeros(slots, np.float32)
            y[:len(rows)] = target[rows]
            mask = np.zeros(slots, np.float32)
            mask[:len(rows)] = 1.0
            params, adam, stats, _ = step(params, adam, stats, batch, y, mask, t)
    return params, stats


def predict(params, stats, graphs: Sequence[Encoded], rounds: int = ROUNDS) -> np.ndarray:
    out = []
    for rows in _batches(len(graphs), None):
        batch = _pad([graphs[i] for i in rows], len(rows))
        out.append(np.asarray(_predict_batch(params, stats, batch, rounds)))
    return np.concatenate(out) if out else np.zeros(0)


# The baseline


def _graph_key(row: Mapping) -> tuple:
    return (row["model_name"], row["model_source"], row["model_revision"], row["model_config"],
            row["sample_shape"], row["optimizer"], int(row["b"]), str(row["precision"]),
            bool(row["ckpt"]))


@dataclass
class DNNPerf:
    """DNNPerf for one outcome of the GPU runs table: ``T_step`` (s) or ``G_peak`` (bytes).

    ``graphs`` maps a run's row to its training graph; by default `dnnperf_graph.row_graph`
    builds it from the row's model on CPU fake tensors, cached on disk.
    """

    target: str = "T_step"
    graphs: Callable[[Mapping], OpGraph] = dnnperf_graph.row_graph
    single_gpu: bool = True
    epochs: int = EPOCHS
    lr: float = LEARNING_RATE
    rounds: int = ROUNDS
    seed: int = 0
    features: Features | None = None
    params: dict | None = None
    stats: dict | None = None
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.target not in UNITS:
            raise ValueError(f"DNNPerf predicts {tuple(UNITS)}, not {self.target!r}")

    def _graph(self, row: Mapping) -> OpGraph:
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
            raise ValueError(f"no runs to train DNNPerf on for {self.target}")
        pairs = [(self._graph(row), row) for row in rows]
        self.features = Features().fit(pairs)
        encoded = [self.features.transform(g, row) for g, row in pairs]
        y = np.array([row[self.target] for row in rows], float) * UNITS[self.target]
        self.params, self.stats = train(encoded, y, self.features.node_dim,
                                        self.features.edge_dim, self.epochs, self.lr,
                                        self.rounds, self.seed)
        return self

    def predict(self, test_runs: pd.DataFrame) -> np.ndarray:
        rows = test_runs.to_dict("records")
        encoded = [self.features.transform(self._graph(row), row) for row in rows]
        return predict(self.params, self.stats, encoded, self.rounds) / UNITS[self.target]
