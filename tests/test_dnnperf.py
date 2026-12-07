"""DNNPerf (tcpp.eval.dnnperf) and its training graphs (tcpp.eval.dnnperf_graph)."""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from tcpp.collect.gpu_runs import ModelSpec
from tcpp.eval import dnnperf
from tcpp.eval import dnnperf_graph as dg
from tcpp.eval.dnnperf_graph import OpGraph

MM, RELU = "aten.mm.default", "aten.relu.default"


def chain(layers: int, b: int, width: int = 512) -> OpGraph:
    """input -> (mm -> relu) x layers, with FLOPs and tensor bytes of a b x width batch."""
    ops = ["input"] + [MM, RELU] * layers
    n = len(ops)
    flops = np.array([0.0] + [2.0 * b * width**2 if op == MM else b * width for op in ops[1:]])
    tensors = np.zeros((n, 4))
    tensors[:, 1] = 4.0 * b * width
    tensors[[i for i, op in enumerate(ops) if op == MM], 2] = 4.0 * width**2
    return OpGraph(ops, [{f"{MM}:k": float(width)} if op == MM else {} for op in ops], tensors,
                   flops, ["forward"] * n, [[i, i + 1] for i in range(n - 1)],
                   4.0 * b * width * np.ones(n - 1), np.zeros(n - 1, bool))


def run_rows(T, layers=(2, 4, 8, 16), batches=(8, 16, 32, 64, 128)) -> pd.DataFrame:
    rows = [{"layers": n, "b": b, "T_step": T(n, b), "G_peak": 1e9 * (1 + n * b / 64),
             "oom": False, "m": 1, "n_g": 1, "F_gpu": 1.4e13, "R_gpu": 3.2e10, "B_mem": 9e11,
             "precision": "fp32", "ckpt": False, "model_name": f"chain{n}",
             "model_source": "synthetic", "model_revision": "1", "model_config": "{}",
             "sample_shape": "[512]", "optimizer": "sgd"} for n in layers for b in batches]
    return pd.DataFrame(rows)


def chain_graph(row):
    return chain(int(row["layers"]), int(row["b"]))


# The training graph


@pytest.fixture
def small_cnn():
    torch = pytest.importorskip("torch")

    def build(spec):
        model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, 3, padding=1), torch.nn.BatchNorm2d(16), torch.nn.ReLU(),
            torch.nn.MaxPool2d(2), torch.nn.Flatten(), torch.nn.Linear(16 * 16 * 16, 10))
        return model, dg._classification_inputs(spec.sample_shape, 10), dg._classification_loss

    return build


def test_a_training_step_traces_to_forward_backward_and_optimizer_operators(
        small_cnn, monkeypatch):
    monkeypatch.setitem(dg.BUILDERS, "synthetic", small_cnn)
    spec = ModelSpec("cnn", "synthetic", "1", (3, 32, 32), "adam")
    graph = dg.model_graph(spec, b=8)
    assert set(graph.phase) == {"forward", "backward", "optimizer"}
    assert graph.ops.count("input") == 2  # images and labels
    assert {"aten.convolution.default", "aten.convolution_backward.default"} <= set(graph.ops)
    conv = graph.ops.index("aten.convolution.default")
    assert graph.flops[conv] == 2 * 8 * 16 * 32 * 32 * 3 * 9  # PyTorch's formula, no bias
    assert graph.hyper[conv]["aten.convolution.default:padding[0]"] == 1.0
    assert graph.tensors[conv, 2] == 4 * (16 * 3 * 9 + 16)  # weight and bias
    assert graph.tensors[conv, 0] == 4 * 8 * 3 * 32 * 32  # the images
    # Every parameter's gradient is credited to the operator that produced it.
    parameters = 4 * (16 * 3 * 9 + 16 + 2 * 16 + 16 * 16 * 16 * 10 + 10)
    assert graph.tensors[:, 3].sum() == parameters
    # An edge is backward exactly when it feeds the backward pass or the optimizer.
    targets = np.array(graph.phase)[graph.edges[:, 1]]
    assert (graph.edge_backward == (targets != "forward")).all()
    images = graph.ops.index("input")
    assert [images, conv] in graph.edges.tolist()
    doubled = dg.model_graph(spec, b=16)
    assert doubled.flops[conv] == 2 * graph.flops[conv] and doubled.n_nodes == graph.n_nodes


def test_models_that_copy_their_layers_trace_and_graphs_are_cached(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")

    def build(spec):  # nn.TransformerEncoder deep-copies its layer
        layer = torch.nn.TransformerEncoderLayer(32, 2, 64, batch_first=True)
        model = torch.nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        return (model, lambda b: (torch.randn(b, *spec.sample_shape),),
                lambda model, x: model(x).pow(2).mean())

    monkeypatch.setitem(dg.BUILDERS, "synthetic", build)
    spec = ModelSpec("encoder", "synthetic", "1", (16, 32), "adamw")
    graph = dg.cached_graph(spec, 4, cache=tmp_path)
    assert graph.n_nodes > 100 and graph.ops.count("input") == 1
    files = list(tmp_path.iterdir())
    assert len(files) == 1
    again = OpGraph.load(files[0])
    assert again.ops == graph.ops and np.array_equal(again.edges, graph.edges)
    assert np.array_equal(again.tensors, graph.tensors) and again.hyper == graph.hyper


def test_unknown_model_sources_need_a_builder():
    pytest.importorskip("torch")
    with pytest.raises(NotImplementedError, match="BUILDERS"):
        dg.model_graph(ModelSpec("generated", "synthetic", "1", (3, 32, 32)), 2)


# Features and the encoder


def test_features_scale_over_training_graphs_and_map_unseen_operators_to_unknown():
    row = run_rows(lambda n, b: 1.0).iloc[0].to_dict()
    features = dnnperf.Features().fit([(chain(2, 8), row), (chain(4, 64), row)])
    assert features.ops == [MM, RELU, "input", dnnperf.UNKNOWN] and features.hyper == [f"{MM}:k"]
    assert features.node_dim == 4 + 1 + 4 + 1 + 2 and features.edge_dim == 4
    encoded = features.transform(chain(4, 64), row)
    assert encoded.nodes.min() >= 0.0 and encoded.nodes.max() == pytest.approx(1.0)
    assert encoded.nodes[:, -2:].max() == 0.0  # one device: its features are constant
    odd = chain(1, 8)
    odd.ops[1] = "aten.convolution.default"
    odd.hyper[1] = {"aten.convolution.default:stride[0]": 2.0}
    nodes = features.transform(odd, row).nodes
    assert nodes[1, 3] == 1.0 and nodes[1, :3].sum() == 0.0 and nodes[1, 4] == 0.0


def test_anee_follows_the_papers_equations():
    rng = np.random.default_rng(0)
    nodes, edges = rng.random((3, 4)).astype(np.float32), rng.random((2, 2)).astype(np.float32)
    src, dst = np.array([0, 1]), np.array([1, 2])
    params = dnnperf.init_params(jax.random.PRNGKey(0), 4, 2)
    W_u, W_e, W_m, a = (np.asarray(params[k]) for k in ("W_u", "W_e", "W_m", "a"))
    leaky = lambda x: np.where(x >= 0, x, 0.01 * x)  # noqa: E731
    local = leaky(nodes @ W_u)
    h = np.zeros_like(nodes)
    for l, (s, d) in enumerate(zip(src, dst, strict=True)):
        e = 1 / (1 + np.exp(-(a @ np.concatenate([local[s], local[d]])) * (edges[l] @ W_e)))
        weights = np.exp(e @ W_m) / np.exp(e @ W_m).sum()
        h[d] += weights * local[s]
    expected = leaky(h).sum(axis=0)  # node 0 has no in-edges: zero after the round
    got = dnnperf.anee(params, jnp.asarray(nodes), jnp.asarray(edges), src, dst,
                       jnp.ones(3), jnp.ones(2), rounds=1)
    assert np.allclose(got, expected, atol=1e-6)


def test_anee_ignores_node_order_and_padding():
    row = run_rows(lambda n, b: 1.0).iloc[0].to_dict()
    features = dnnperf.Features().fit([(chain(3, 8), row)])
    encoded = features.transform(chain(3, 8), row)
    params = dnnperf.init_params(jax.random.PRNGKey(1), features.node_dim, features.edge_dim)
    one = dnnperf._pad([encoded], 1)
    base = dnnperf.anee(params, *(x[0] for x in one))
    order = np.random.default_rng(0).permutation(len(encoded.nodes))
    where = np.argsort(order)
    shuffled = dnnperf.Encoded(encoded.nodes[order], encoded.edges, where[encoded.src],
                               where[encoded.dst])
    permuted = dnnperf.anee(params, *(x[0] for x in dnnperf._pad([shuffled], 1)))
    padded = dnnperf._pad([encoded, features.transform(chain(40, 8), row)], 2)
    assert np.allclose(base, permuted, rtol=1e-5)
    assert np.allclose(base, dnnperf.anee(params, *(x[0] for x in padded)), rtol=1e-5)


# The baseline


def test_dnnperf_learns_step_time_from_the_graph():
    runs = run_rows(lambda n, b: 5e-4 + n * 2.0 * b * 512**2 / 1e11)
    test = runs.sample(frac=0.25, random_state=1)
    model = dnnperf.DNNPerf(graphs=chain_graph).fit(runs.drop(test.index))
    predicted = model.predict(test)
    assert np.mean(np.abs(predicted - test["T_step"]) / test["T_step"]) < 0.1
    assert len(model._cache) == len(runs)  # one graph per model and batch size


def test_dnnperf_trains_on_single_gpu_runs_that_finished():
    runs = run_rows(lambda n, b: 0.01)
    runs.loc[0, "oom"] = True
    runs.loc[1, "n_g"] = 4
    runs.loc[2, "T_step"] = np.nan
    model = dnnperf.DNNPerf(graphs=chain_graph)
    assert list(model.training_rows(runs).index) == list(range(3, len(runs)))
    assert len(dnnperf.DNNPerf(graphs=chain_graph, single_gpu=False).training_rows(runs)) == (
        len(runs) - 2)
    with pytest.raises(ValueError, match="predicts"):
        dnnperf.DNNPerf(target="T")


def test_gpu_baselines_are_dnnperf_per_outcome():
    from tcpp.eval import harness

    baselines = harness.gpu_baselines(graphs=chain_graph)
    assert {name: b.target for name, b in baselines.items() if name.startswith("dnnperf")} == {
        "dnnperf_step": "T_step", "dnnperf_memory": "G_peak"}
    assert baselines["dnnperf_memory"].graphs is chain_graph
    assert harness.gpu_baselines()["dnnperf_step"].graphs is dg.row_graph
