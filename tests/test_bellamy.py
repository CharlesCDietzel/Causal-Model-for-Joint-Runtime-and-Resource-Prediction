"""Bellamy (tscm.eval.bellamy), checked against the behavior of its published code."""

import jax
import numpy as np
import pandas as pd
import pytest

from tscm.eval import bellamy
from tscm.model import GiB


def our_runs(T=None, job="sort", m=(1, 2, 4, 8), sizes=(1.0, 2.0)):
    rows = [{"run_id": f"{job}-{s}-{n}", "job_id": job, "s": s * GiB, "m": n,
             "machine_type": "compute_cascadelake_r", "R_h": 2e11, "c_h": 96, "M_e": 32 * GiB,
             "f_spark": 0.6, "dataset": "rg8", "d_columns": 32.0,
             "T": (T(n, s) if T else 30.0)} for s in sizes for n in m]
    return pd.DataFrame(rows)


def test_properties_encode_as_bits_or_hashed_text():
    bits = bellamy.encode_property("data_size_MB", 5.9)
    assert bits[0] == 1.0 and bits[-3:].tolist() == [1.0, 0.0, 1.0] and bits[:-3].sum() == 1.0
    text = bellamy.encode_property("environment", "Public Cloud AWS EMR")
    hasher = bellamy._hasher()
    # Bellamy keeps lower-case letters, digits and .:,;_-+#@ before hashing.
    expected = hasher.transform(["ublicloud"]).toarray().ravel()
    assert text[0] == 0.0 and np.allclose(text[1:], expected)
    assert text.shape == (bellamy.ENCODING_DIM,)


def test_c3o_runs_get_bellamys_context_and_ours_their_settings():
    c3o = pd.DataFrame([{"job_id": "c3o_kmeans", "dataset": "c3o/kmeans", "s": 8e9, "m": 2,
                         "machine_type": "m4.2xlarge", "R_h": 32e9, "c_h": 8.0, "T": 1126.0,
                         "p_features": 5.0, "p_observations": 150000000.0, "p_k": 3.0}])
    row = bellamy.contexts(c3o).iloc[0]
    assert (row["algorithm"], row["job_args"], row["data_characteristics"]) == (
        "kmeans", "3 0.001", "5 150000000")
    assert row["environment"] == "public cloud aws emr" and row["job_type"] == "kmeans-spark"
    assert row["memory"] == 64000.0 and row["slots"] == 16.0  # cluster totals, as C3O's
    ours = bellamy.contexts(our_runs().assign(job_id="kmeans_disk", p_k=8.0)).iloc[0]
    assert ours["algorithm"] == "kmeans" and ours["job_args"] == "kmeans_disk 8"
    assert ours["data_characteristics"] == "rg8 32" and "memory-fraction 0.6" in ours["environment"]


def test_fine_tuning_learning_rate_follows_ignites_schedule():
    rates = [bellamy._learning_rate(e) for e in range(60)]
    assert rates[0] == pytest.approx(0.001) and rates[9] == pytest.approx(0.0091)
    assert rates[10] == pytest.approx(0.01) and rates[30] == pytest.approx(0.0055)
    assert rates[49] == pytest.approx(0.001, abs=2e-5) and rates[50] == pytest.approx(0.01)


def test_alpha_dropout_keeps_selus_mean_and_variance():
    x = jax.random.normal(jax.random.PRNGKey(0), (200_000,))
    dropped = bellamy._alpha_dropout(jax.random.PRNGKey(1), x, 0.2)
    assert float(dropped.mean()) == pytest.approx(0.0, abs=0.01)
    assert float(dropped.var()) == pytest.approx(1.0, abs=0.02)


def test_the_network_combines_scale_out_and_property_codes():
    params = bellamy.init_params(jax.random.PRNGKey(0))
    # 8 from the scale-out layer, 4 per essential property (5) and 4 for the optional mean.
    assert params["c_layer"][0]["w"].shape == (8 + 6 * 4, 8)
    runs = our_runs()
    data = bellamy.Encoder().fit(bellamy.contexts(runs)).transform(bellamy.contexts(runs))
    assert data.emb.shape == (8, 5, 40) and data.opt.shape == (8, 3, 40)
    assert data.scale_out.min() == 0.0 and data.scale_out.max() == 1.0
    runtime, emb_back, opt_back = bellamy.forward(params, data.scale_out, data.emb, data.opt)
    assert runtime.shape == (8,) and emb_back.shape == data.emb.shape


def test_fine_tuning_trains_only_the_final_layer():
    runs = our_runs(T=lambda m, s: 40.0 + 80.0 / m, sizes=(1.0,), m=(1, 2, 4, 8, 16, 32, 64, 128,
                                                                    256, 512))
    data = bellamy.Encoder().fit(bellamy.contexts(runs)).transform(bellamy.contexts(runs))
    params = bellamy.init_params(jax.random.PRNGKey(0))
    tuned = bellamy.fine_tune(params, data, epochs=50)
    same = jax.tree_util.tree_map(lambda a, b: bool(np.array_equal(a, b)), params, tuned)
    assert all(jax.tree_util.tree_leaves(same["encoder"]))
    assert all(jax.tree_util.tree_leaves(same["scale_out"]))  # 10 runs: joins at 7680
    assert not all(jax.tree_util.tree_leaves(same["c_layer"]))


def test_bellamy_pretrains_per_algorithm_and_tunes_per_context():
    runtime = lambda m, s: 20.0 + 60.0 * s / m  # noqa: E731
    train = pd.concat([our_runs(runtime), our_runs(runtime, job="join")], ignore_index=True)
    corpus = our_runs(runtime, job="pagerank")  # no training runs of its algorithm
    model = bellamy.Bellamy(corpus=corpus, epochs=(300, 300), trials=2, rungs=(150,)).fit(train)
    assert set(model.models) == {"sort", "join"}
    seen = model.predict(train)
    assert np.mean(np.abs(seen - train["T"]) / train["T"]) < 0.25
    unknown = our_runs(job="pagerank")
    assert np.isnan(model.predict(unknown)).all()  # nothing of its algorithm to pretrain on
    assert len(model._tuned) == 4  # one fine-tuning per context (two sizes x two jobs)


def test_the_full_baseline_set_adds_bellamy_with_its_corpus():
    from tscm.eval import harness

    corpus = our_runs(job="kmeans")
    baselines = harness.all_baselines(corpus)
    assert set(harness.default_baselines()) < set(baselines)
    assert baselines["bellamy"].corpus is corpus and baselines["bellamy"].trials == 12
