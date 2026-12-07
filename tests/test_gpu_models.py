"""The GPU baselines' features of real models: torchvision's ResNet-50, BERT and GPT-2.

Hugging Face models are built offline from small configurations of the same classes, so
no download is needed; a run's ModelSpec names the hub model and revision instead.
"""

import json

import numpy as np
import pytest

from tcpp.collect.gpu_runs import ModelSpec

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("transformers")
pytest.importorskip("onnx_tool")

from tcpp.eval import dnnperf_graph as dg  # noqa: E402
from tcpp.eval import gpumemnet as gm  # noqa: E402
from tcpp.eval import trappm as tp  # noqa: E402

RESNET = ModelSpec("resnet50", "torchvision", "0.29.1", (3, 224, 224), "sgd")
SMALL = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
         "intermediate_size": 128, "vocab_size": 1000, "max_position_embeddings": 128}
BERT = ModelSpec("bert-small", "huggingface", "offline", (32,), "adamw",
                 {"model_type": "bert", "architectures": ["BertForMaskedLM"], **SMALL})
GPT2 = ModelSpec("gpt2-small", "huggingface", "offline", (32,), "adamw",
                 {"model_type": "gpt2", "architectures": ["GPT2LMHeadModel"], "n_embd": 64,
                  "n_layer": 2, "n_head": 2, "vocab_size": 1000, "n_positions": 128})


def row(spec: ModelSpec, b: int) -> dict:
    return {"model_name": spec.name, "model_source": spec.source,
            "model_revision": spec.revision, "model_config": json.dumps(dict(spec.config)),
            "sample_shape": json.dumps(list(spec.sample_shape)), "optimizer": spec.optimizer,
            "b": b, "precision": "fp32", "ckpt": False}


def unique_parameters(spec: ModelSpec) -> int:
    with torch.device("meta"):
        model, _, _ = dg.BUILDERS[spec.source](spec)
    return sum(p.numel() for p in model.parameters())  # shared weights once


def test_hugging_face_models_tie_their_output_layer_to_the_embedding():
    with torch.device("meta"):
        bert, _, _ = dg.BUILDERS["huggingface"](BERT)
        gpt2, _, _ = dg.BUILDERS["huggingface"](GPT2)
    assert bert.cls.predictions.decoder.weight is bert.bert.embeddings.word_embeddings.weight
    assert gpt2.lm_head.weight is gpt2.transformer.wte.weight


@pytest.mark.parametrize("spec", [RESNET, BERT, GPT2], ids=["resnet50", "bert", "gpt2"])
def test_dnnperf_credits_each_parameter_one_gradient(spec):
    graph = dg.model_graph(spec, 2)
    assert graph.tensors[:, 3].sum() == 4 * unique_parameters(spec)
    assert {"forward", "backward", "optimizer"} == set(graph.phase)


def test_gpumemnet_features_of_resnet50_bert_and_gpt2():
    kind, x = gm.model_features(row(RESNET, 32))
    assert kind == "cnn" and x[3] == 25_557_032 and x[4] == 32
    assert x[5:8].tolist() == [53, 53, 0]  # Conv2d, BatchNorm2d and Dropout layers
    kind, x = gm.model_features(row(BERT, 8))
    # Per layer: 6 Linear, 2 LayerNorm, 3 Dropout; plus the masked-language head's 2 Linear
    # and 1 LayerNorm, and the embeddings' 3 Embedding, 1 LayerNorm and 1 Dropout.
    assert kind == "transformer" and x[5:].tolist() == [0, 2 * 6 + 2, 2 * 2 + 2, 2 * 3 + 1]
    assert x[0] == (2 * 6 + 2) + (2 * 2 + 2) + (2 * 3 + 1) + 3
    kind, x = gm.model_features(row(GPT2, 8))
    # GPT-2's Conv1D layers (4 per layer) count as Linear, with its output head.
    assert kind == "transformer" and x[5:].tolist() == [0, 2 * 4 + 1, 2 * 2 + 1, 2 * 3 + 1]


@pytest.mark.parametrize("spec", [RESNET, BERT, GPT2], ids=["resnet50", "bert", "gpt2"])
def test_trappm_exports_and_profiles_each_model(spec):
    graph = tp.model_graph(spec, 2)
    assert graph.static[0] == 2  # the batch it was exported at
    assert len(graph.x) > 20 and graph.static[3] > 0  # operators and MACs
    ops = {tp.OPS[i] for i in np.argmax(graph.x[:, :len(tp.OPS)], axis=1)}
    assert ("Conv" in ops) == (spec is RESNET) and ops & {"MatMul", "Gemm"}
