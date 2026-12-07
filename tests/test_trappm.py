"""TraPPM (tcpp.eval.trappm): its graphs, its networks and the port against its own report."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from tcpp.eval import trappm as tp

EXTERNAL = Path("results/external/karthickai/trappm")


def silent_autoencoder() -> dict:
    """An autoencoder whose embeddings are zero: the regressor's own layers must learn."""
    return jax.tree_util.tree_map(jnp.zeros_like, random_autoencoder())


def random_autoencoder(seed: int = 0) -> dict:
    keys = jax.random.split(jax.random.PRNGKey(seed), 8)
    sizes = [(tp.NODE_DIM, 1024), (1024, 512), (512, 512), (512, 512)]
    gae = {}
    for i, (fan_in, fan_out) in enumerate(sizes, start=1):
        gae[f"conv{i}"] = {"lin_l": tp._linear(keys[2 * i - 2], fan_in, fan_out),
                           "lin_r": tp._linear(keys[2 * i - 1], fan_in, fan_out, bias=False)}
        gae[f"bn{i}"] = {"scale": jnp.ones(fan_out), "shift": jnp.zeros(fan_out),
                         "mean": jnp.zeros(fan_out), "var": jnp.ones(fan_out)}
    return gae


def chain(layers: int, b: int) -> tp.TraPPMGraph:
    """input -> (Gemm -> Relu) x layers, with TraPPM's features for a b x 512 batch."""
    rows = []
    for i in range(2 * layers):
        op = "Gemm" if i % 2 == 0 else "Relu"
        one_hot = [0.0] * len(tp.OPS)
        one_hot[tp.OPS.index(op)] = 1.0
        macs = b * 512 * 512 if op == "Gemm" else 0.0
        rows.append(one_hot + [b, 512, 0, 0, 0, 0] * 2 + [macs, 0.0, 4.0 * b * 512])
    n = len(rows)
    static = [b, n, n - 1, sum(r[-3] for r in rows), 0.0, sum(r[-1] for r in rows)]
    return tp.TraPPMGraph(np.array(rows), [[i, i + 1] for i in range(n - 1)], static)


def runs_of(T) -> pd.DataFrame:
    rows = [{"layers": n, "b": b, "T_step": T(n, b), "G_peak": 1e9 + 1e6 * n * b, "oom": False,
             "m": 1, "n_g": 1, "model_name": f"chain{n}", "model_source": "synthetic",
             "model_revision": "1", "model_config": "{}", "sample_shape": "[512]"}
            for n in (1, 2, 4, 8) for b in (8, 16, 32, 64)]
    return pd.DataFrame(rows)


def chain_graph(row):
    return chain(int(row["layers"]), int(row["b"]))


@pytest.mark.skipif(not (EXTERNAL / "examples/resnet101_32.onnx").is_file(),
                    reason="needs experiments/external.py fetch")
def test_the_port_reproduces_trappms_own_report():
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnx_tool")
    pytest.importorskip("torch")
    gae = tp.load_autoencoder(EXTERNAL / "trappm/models/autoenc_343.pth")
    graph = tp.onnx_graph(onnx.load(EXTERNAL / "examples/resnet101_32.onnx"))
    assert graph.x.shape == (368, 113) and graph.edges.shape == (400, 2)
    # examples/resnet101_32.svg, its predictor's report for this graph on an A100.
    for name, expected in (("Train_Gpu_Memory_Mb", 6633.54), ("Train_Step_Time", 58.52)):
        head = tp.load_regressor(EXTERNAL / f"trappm/models/fold_1_{name}.pth")
        assert round(tp.predict_graph(head, gae, graph), 2) == expected


def test_an_exported_model_becomes_trappms_node_features():
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx_tool")
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 16, 3, padding=1), torch.nn.ReLU(),
                                torch.nn.MaxPool2d(2, ceil_mode=True), torch.nn.Flatten(),
                                torch.nn.Linear(16 * 16 * 16, 10))
    graph = tp.onnx_graph(tp.export_onnx(model, (torch.randn(8, 3, 32, 32),)))
    ops = [tp.OPS[int(np.argmax(row[:len(tp.OPS)]))] for row in graph.x]
    assert ops == ["Conv", "Relu", "MaxPool", "Flatten", "Gemm"]
    conv = graph.x[0, len(tp.OPS):]
    assert conv[:6].tolist() == [8, 3, 32, 32, 0, 0]
    assert conv[6:12].tolist() == [8, 16, 32, 32, 0, 0]
    assert conv[12] == 8 * 16 * 32 * 32 * 3 * 9 + 8 * 16 * 32 * 32  # onnx-tool counts the bias
    assert conv[13] == 0  # weights are graph inputs, as TraPPM exported them
    assert conv[14] == 4 * 8 * 16 * 32 * 32  # the output's bytes
    assert graph.edges.tolist() == [[0, 1], [1, 2], [2, 3], [3, 4]]
    assert graph.static.tolist()[:3] == [8, 5, 4]
    standardized = graph.standardized_static()
    assert standardized.mean() == pytest.approx(0) and standardized.std(ddof=1) == pytest.approx(1)


def test_weights_exported_without_data_are_filled_and_ceil_mode_dropped():
    onnx = pytest.importorskip("onnx")
    weight = onnx.helper.make_tensor_value_info("w", onnx.TensorProto.FLOAT, [4])
    pool = onnx.helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2], ceil_mode=1)
    graph = onnx.helper.make_graph([pool], "g", [weight], [])
    empty = onnx.TensorProto(name="w", data_type=onnx.TensorProto.FLOAT, dims=[4])
    graph.initializer.append(empty)  # exported without its data
    model = onnx.helper.make_model(graph)
    tp._prepare(model)
    assert len(model.graph.initializer[0].float_data) == 4
    assert [a.name for a in model.graph.node[0].attribute] == ["kernel_shape"]


def test_sage_averages_in_neighbors():
    layer = {"lin_l": tp._linear(jax.random.PRNGKey(0), 3, 2),
             "lin_r": tp._linear(jax.random.PRNGKey(1), 3, 2, bias=False)}
    x = np.arange(12, dtype=np.float32).reshape(4, 3)
    src, dst = np.array([0, 1, 2]), np.array([2, 2, 3])  # node 2 has two in-neighbors
    out = np.asarray(tp._sage(layer, x, src, dst, 4, normalize=False))
    wl, bl, wr = (np.asarray(v) for v in (layer["lin_l"]["w"], layer["lin_l"]["b"],
                                          layer["lin_r"]["w"]))
    assert np.allclose(out[2], (x[0] + x[1]) / 2 @ wl.T + bl + x[2] @ wr.T, atol=1e-5)
    assert np.allclose(out[0], bl + x[0] @ wr.T, atol=1e-5)  # no in-neighbors: zero mean
    unit = np.asarray(tp._sage(layer, x, src, dst, 4, normalize=True))
    assert np.allclose(np.linalg.norm(unit, axis=1), 1.0, atol=1e-5)


def test_padding_leaves_the_networks_unchanged():
    gae = random_autoencoder()
    params = tp.init_regressor(jax.random.PRNGKey(3))
    small = chain(2, 8)
    padded = tp.pad(small)
    assert len(padded.x) == 16 and padded.node_mask.sum() == len(small.x)
    exact = (jnp.asarray(small.x, jnp.float32), small.edges[:, 0], small.edges[:, 1],
             jnp.ones(len(small.x)))
    assert np.allclose(tp.encode(gae, *exact), tp.encode(gae, *padded.arrays()), rtol=1e-5)
    z = jnp.asarray(tp.embedding(gae, small))
    assert float(tp.regress(params, *exact, z)) == pytest.approx(
        float(tp.regress(params, *padded.arrays(), z)), rel=1e-5)
    assert float(tp.regress(params, *padded.arrays(), z)) > 0  # -log(sigmoid) is positive


def test_graphs_save_and_load(tmp_path):
    graph = chain(3, 16)
    graph.save(tmp_path / "g.npz")
    again = tp.TraPPMGraph.load(tmp_path / "g.npz")
    assert np.array_equal(again.x, graph.x) and np.array_equal(again.edges, graph.edges)
    assert np.array_equal(again.static, graph.static)


def test_trappm_retrains_its_regressor_on_our_runs():
    runs = runs_of(lambda n, b: 2e-3 + n * b * 512**2 * 6 / 1.4e11)  # 2-8 ms
    test = runs.sample(frac=0.25, random_state=0)
    model = tp.TraPPM(graphs=chain_graph, gae=silent_autoencoder(), epochs=100)
    model.fit(runs.drop(test.index))
    predicted = model.predict(test)
    assert np.mean(np.abs(predicted - test["T_step"]) / test["T_step"]) < 0.3


def test_trappm_trains_on_single_gpu_runs_that_finished():
    runs = runs_of(lambda n, b: 0.01)
    runs.loc[0, "oom"] = True
    runs.loc[1, "n_g"] = 2
    model = tp.TraPPM(graphs=chain_graph)
    assert list(model.training_rows(runs).index) == list(range(2, len(runs)))
    with pytest.raises(ValueError, match="predicts"):
        tp.TraPPM(target="T")


def test_gpu_baselines_include_trappm(tmp_path):
    from tcpp.eval import harness

    baselines = harness.gpu_baselines(external_root=tmp_path, trappm_graphs=chain_graph)
    assert baselines["trappm_step"].target == "T_step"
    assert baselines["trappm_memory"].target == "G_peak"
    assert baselines["trappm_memory"].root == tmp_path
    assert baselines["trappm_step"].graphs is chain_graph
