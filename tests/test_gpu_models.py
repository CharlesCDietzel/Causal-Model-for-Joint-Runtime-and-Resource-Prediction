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


RETINANET = ModelSpec("retinanet", "mlperf", "e309244", (3, 800, 800), "adam")
SMALL_RETINANET = ModelSpec("retinanet", "mlperf", "e309244", (3, 128, 128), "adam")


def test_retinanet_is_mlperfs_reference_model():
    with torch.device("meta"):
        model, inputs, _ = dg.BUILDERS["mlperf"](RETINANET)
    parameters = list(model.parameters())
    assert sum(p.numel() for p in parameters) == 37_060_652
    # The stem and layer1 are frozen: 3 trainable backbone layers.
    assert sum(p.numel() for p in parameters if p.requires_grad) == 36_849_004
    assert not any(p.requires_grad for p in model.backbone.body.layer1.parameters())
    assert sum(type(m).__name__ == "FrozenBatchNorm2d" for m in model.modules()) == 53
    assert model.head.classification_head.cls_logits.out_channels == 9 * 264
    images, boxes, labels = inputs(2)
    assert images.shape == (2, 3, 800, 800) and boxes.shape == (2, 8, 4)
    assert labels.shape == (2, 8)


def test_retinanet_resizes_to_a_fixed_size_and_stacks_without_padding():
    model, _, _ = dg.BUILDERS["mlperf"](ModelSpec("retinanet", "mlperf", "1", (3, 100, 100)))
    batch, _ = model.transform([torch.rand(3, 120, 90), torch.rand(3, 100, 100)])
    assert batch.tensors.shape == (2, 3, 100, 100)  # torchvision would pad to 128
    with pytest.raises(NotImplementedError, match="MLPerf model 'ssd'"):
        dg.BUILDERS["mlperf"](ModelSpec("ssd", "mlperf", "1", (3, 300, 300)))


def test_dnnperf_traces_retinanet_with_real_tensors():
    with pytest.raises(NotImplementedError, match="fake=False"):
        dg.model_graph(SMALL_RETINANET, 1)
    graph = dg.model_graph(SMALL_RETINANET, 1, fake=False)
    # Each trainable parameter's gradient is credited once, through autograd's detached
    # alias of the gradient, and frozen layers get none.
    assert graph.tensors[:, 3].sum() == 4 * 36_849_004
    assert {"aten.convolution_backward.default"} <= set(graph.ops)


def test_gpumemnet_reads_retinanet_as_a_cnn():
    kind, x = gm.model_features(row(RETINANET, 32))
    assert kind == "cnn" and x[4] == 32
    assert x[5:8].tolist() == [111, 53, 0]  # Conv2d, (Frozen)BatchNorm2d, Dropout
    # Parameters per call, as torchsummary lists them: the shared head runs on 5 levels,
    # and a frozen batch norm's weight and bias (buffers) count too.
    with torch.device("meta"):
        model, _, _ = dg.BUILDERS["mlperf"](RETINANET)
    head = sum(p.numel() for p in model.head.parameters())
    frozen = sum(m.weight.numel() + m.bias.numel() for m in model.modules()
                 if type(m).__name__ == "FrozenBatchNorm2d")
    assert x[3] == 37_060_652 + frozen + 4 * head


def test_trappm_exports_retinanets_detections():
    graph = tp.model_graph(SMALL_RETINANET, 1)
    ops = {tp.OPS[i] for i in np.argmax(graph.x[:, :len(tp.OPS)], axis=1)}
    # Post-processing keeps the top candidates per level; non-maximum suppression is in an
    # ONNX If, one node outside TraPPM's types.
    assert {"Conv", "TopK", "NonZero", "None"} <= ops and graph.static[0] == 1
