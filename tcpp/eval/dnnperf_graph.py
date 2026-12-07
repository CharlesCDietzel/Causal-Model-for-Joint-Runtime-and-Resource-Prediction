"""Training graphs for DNNPerf: one training step's operators, as DNNPerf's paper describes.

DNNPerf (Gao et al., ICSE-SEIP 2023) reads a model's training computation graph: forward
operators, the backward operators the framework generates, and the optimizer's updates.
Each node is an operator with its type, hyperparameters, tensor sizes and FLOPs; each edge
delivers a tensor from one operator to another, in the forward or backward pass.

Its parser read TensorFlow 1.13 graphs (and, for its PyTorch variant, PyTorch 1.5.1 models).
Here a step is traced at PyTorch's aten level, the counterpart of TensorFlow's graph
operators: `trace_step` records every aten operator of one training step (forward,
`backward()`, `optimizer.step()`) under a dispatch mode. On fake tensors (the default), no
memory is allocated and no GPU is needed, so a graph can be built offline at any batch size
from a run's `ModelSpec`. The first step runs untraced, so the traced one is a steady-state
step with the optimizer's state in place.

Per node:
- operator type (``aten.convolution.default``);
- hyperparameters: the operator's non-tensor arguments, named by operator and argument
  (``aten.convolution.default:stride[0]``);
- tensor bytes: inputs, outputs, weights (inputs that are parameters) and weight gradients
  (outputs that become a parameter's ``.grad``). Output gradients are the inputs of the
  backward operators. Temporary tensors (cuDNN workspaces) are not visible above the
  backend, so that feature is left out;
- FLOPs: PyTorch's flop counter formulas where it has one (matrix products, convolutions,
  attention), otherwise one per output element; views count none.

Model inputs (data, labels) are nodes of type ``input``. An edge is backward when the
tensor goes to an operator of the backward pass or the optimizer step, which consume
gradients; DNNPerf has the two edge types.

Graphs depend on the device and PyTorch version: operator choice (attention kernels,
multi-tensor optimizer updates on CUDA) and autocast's casts differ between CPU and CUDA.
A graph for a run is best traced where the run ran (``device="cuda"``); offline, on CPU,
it is an approximation. Models with data-dependent operators (detection losses) cannot be
traced on fake tensors; trace them with ``fake=False`` on a GPU node.

torch is imported on first use, so this module loads without the ``gpu`` extra.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from tcpp.collect.gpu_runs import ModelSpec, model_from_row

CACHE = Path("results/graphs")
TENSOR_FEATURES = ("input", "output", "weight", "weight_gradient")  # bytes
MAX_LIST = 8  # longer argument lists (per-parameter scalars of multi-tensor ops) are skipped
# Bookkeeping the dispatcher sees that is not a graph operator: autograd's detach, reading a
# scalar to the host (Adam's step count), and the profiler's markers.
SKIPPED = frozenset({"aten.detach.default", "aten._local_scalar_dense.default"})
FORWARD, BACKWARD, OPTIMIZER = "forward", "backward", "optimizer"


@dataclass
class OpGraph:
    """One training step's operator graph, in plain arrays (no torch)."""

    ops: list[str]
    hyper: list[dict[str, float]]
    tensors: np.ndarray  # (nodes, 4) bytes, TENSOR_FEATURES
    flops: np.ndarray  # (nodes,)
    phase: list[str]  # per node: forward, backward, optimizer (or forward for inputs)
    edges: np.ndarray  # (edges, 2) source and target node
    edge_bytes: np.ndarray  # (edges,)
    edge_backward: np.ndarray  # (edges,) bool

    def __post_init__(self):
        self.tensors = np.asarray(self.tensors, float).reshape(-1, len(TENSOR_FEATURES))
        self.flops = np.asarray(self.flops, float)
        self.edges = np.asarray(self.edges, int).reshape(-1, 2)
        self.edge_bytes = np.asarray(self.edge_bytes, float)
        self.edge_backward = np.asarray(self.edge_backward, bool)

    @property
    def n_nodes(self) -> int:
        return len(self.ops)

    def to_json(self) -> dict:
        return {key: (value.tolist() if isinstance(value, np.ndarray) else value)
                for key, value in asdict(self).items()}

    @classmethod
    def from_json(cls, data: Mapping) -> OpGraph:
        return cls(**data)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".part")
        with gzip.open(partial, "wt") as out:
            json.dump(self.to_json(), out)
        partial.rename(path)

    @classmethod
    def load(cls, path: str | Path) -> OpGraph:
        with gzip.open(path, "rt") as handle:
            return cls.from_json(json.load(handle))


def _hyperparameters(func, args, kwargs) -> dict[str, float]:
    """The operator's numeric non-tensor arguments, named ``op:argument`` or ``op:argument[i]``."""
    import torch

    name, values = str(func), {}
    arguments = func._schema.arguments
    given = {a.name: v for a, v in zip(arguments, args, strict=False)} | dict(kwargs)
    for argument in arguments:
        value = given.get(argument.name)
        if isinstance(value, bool | int | float):
            values[f"{name}:{argument.name}"] = float(value)
        elif (isinstance(value, list | tuple) and 0 < len(value) <= MAX_LIST
              and all(isinstance(v, bool | int | float) and not isinstance(v, torch.Tensor)
                      for v in value)):
            for i, v in enumerate(value):
                values[f"{name}:{argument.name}[{i}]"] = float(v)
    return values


def _tensors(value) -> list:
    import torch

    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, list | tuple):
        return [t for v in value for t in _tensors(v)]
    if isinstance(value, Mapping):
        return [t for v in value.values() for t in _tensors(v)]
    return []


def _bytes(tensor) -> float:
    return float(tensor.numel() * tensor.element_size())


def _flops(func, args, kwargs, out) -> float:
    from torch.utils.flop_counter import flop_registry

    formula = flop_registry.get(func._overloadpacket)
    if formula is not None:
        try:
            return float(formula(*args, **kwargs, out_val=out))
        except (TypeError, ValueError, RuntimeError, IndexError):
            pass
    if func.is_view:
        return 0.0
    return float(sum(t.numel() for t in _tensors(out)))


class _Recorder:
    """A dispatch mode that records operators and the tensors they pass to each other."""

    def __init__(self, parameters, keep_alive: bool):
        from torch.utils._python_dispatch import TorchDispatchMode

        recorder = self

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                out = func(*args, **kwargs)
                recorder.record(func, args, kwargs, out)
                return out

        self.mode = Mode()
        self.parameters = {p._cdata for p in parameters}
        self.phase = FORWARD
        self.ops, self.hyper, self.tensors, self.flops, self.phases = [], [], [], [], []
        self.edges: dict[tuple[int, int], list] = {}
        self.producer: dict[int, int] = {}  # TensorImpl address -> node
        self.outputs: dict[int, list[int]] = {}  # TensorImpl address -> nodes that made it
        # Fake tensors cost nothing; keeping them alive keeps their addresses unique.
        self.alive = [] if keep_alive else None

    def add_input(self, tensor) -> None:
        node = self._node("input", {}, [0.0, _bytes(tensor), 0.0, 0.0], 0.0, FORWARD)
        self._produced(tensor, node)

    def _node(self, op, hyper, tensors, flops, phase) -> int:
        self.ops.append(op)
        self.hyper.append(hyper)
        self.tensors.append(tensors)
        self.flops.append(flops)
        self.phases.append(phase)
        return len(self.ops) - 1

    def _produced(self, tensor, node) -> None:
        self.producer[tensor._cdata] = node
        self.outputs.setdefault(tensor._cdata, []).append(node)
        if self.alive is not None:
            self.alive.append(tensor)

    def record(self, func, args, kwargs, out) -> None:
        name = str(func)
        if not name.startswith("aten.") or name in SKIPPED:
            return
        produced = _tensors(out)
        if not produced:
            return
        inputs = _tensors(args) + _tensors(kwargs)
        weights = [t for t in inputs if t._cdata in self.parameters]
        others = [t for t in inputs if t._cdata not in self.parameters]
        node = self._node(name, _hyperparameters(func, args, kwargs),
                          [sum(map(_bytes, others)), sum(map(_bytes, produced)),
                           sum(map(_bytes, weights)), 0.0],
                          _flops(func, args, kwargs, out), self.phase)
        for tensor in inputs:
            source = self.producer.get(tensor._cdata)
            if source is not None and source != node:
                edge = self.edges.setdefault((source, node), [0.0, self.phase != FORWARD])
                edge[0] += _bytes(tensor)
        for tensor in produced:
            self._produced(tensor, node)

    def mark_gradients(self, parameters) -> None:
        """Credit each parameter's gradient to the operator that last produced it."""
        for p in parameters:
            if p.grad is not None and p.grad._cdata in self.producer:
                self.tensors[self.producer[p.grad._cdata]][3] += _bytes(p.grad)

    def graph(self) -> OpGraph:
        keys = list(self.edges)
        return OpGraph(
            ops=self.ops, hyper=self.hyper, tensors=np.array(self.tensors, float),
            flops=np.array(self.flops, float), phase=self.phases,
            edges=np.array(keys, int).reshape(-1, 2),
            edge_bytes=np.array([self.edges[k][0] for k in keys], float),
            edge_backward=np.array([self.edges[k][1] for k in keys], bool))


def _autocast(device: str, precision: str):
    import torch

    dtypes = {"fp32": None, "mixed": torch.float16, "fp16": torch.float16,
              "bf16": torch.bfloat16}
    if precision not in dtypes:
        raise ValueError(f"precision must be one of {tuple(dtypes)}, got {precision!r}")
    dtype = dtypes[precision]
    return nullcontext() if dtype is None else torch.autocast(device, dtype=dtype)


def trace_step(model, inputs: tuple, loss_fn: Callable, optimizer, precision: str = "fp32",
               device: str = "cpu", keep_alive: bool = True) -> OpGraph:
    """Record one steady-state training step of ``model`` on ``inputs``.

    ``loss_fn(model, *inputs)`` returns the loss. One step runs untraced first, so the
    optimizer's state exists. The tensors must already be on their device (fake or real).
    """
    parameters = [p for p in model.parameters() if p.requires_grad]

    def step(recorder=None):
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, precision):
            loss = loss_fn(model, *inputs)
        if recorder is not None:
            recorder.phase = BACKWARD
        loss.backward()
        if recorder is not None:
            recorder.mark_gradients(parameters)
            recorder.phase = OPTIMIZER
        optimizer.step()

    step()
    recorder = _Recorder(parameters, keep_alive)
    for tensor in inputs:
        recorder.add_input(tensor)
    with recorder.mode:
        step(recorder)
    return recorder.graph()


# Building a run's model from its ModelSpec.

def _optimizer(name: str, parameters):
    import torch

    if name == "sgd":
        return torch.optim.SGD(parameters, lr=0.1, momentum=0.9)
    if name == "adam":
        return torch.optim.Adam(parameters, lr=1e-3)
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=1e-3)
    raise ValueError(f"no optimizer {name!r}: use sgd, adam or adamw")


def _classification_loss(model, x, y):
    import torch

    return torch.nn.functional.cross_entropy(model(x), y)


def _classification_inputs(sample_shape, classes):
    import torch

    def inputs(b):
        return torch.randn(b, *sample_shape), torch.randint(0, classes, (b,))
    return inputs


def _torchvision(spec: ModelSpec):
    import torchvision

    model = torchvision.models.get_model(spec.name, weights=None, **dict(spec.config))
    classes = int(dict(spec.config).get("num_classes", 1000))
    return model, _classification_inputs(spec.sample_shape, classes), _classification_loss


def _timm(spec: ModelSpec):
    import timm

    model = timm.create_model(spec.name, pretrained=False, **dict(spec.config))
    return (model, _classification_inputs(spec.sample_shape, model.num_classes),
            _classification_loss)


def _huggingface(spec: ModelSpec):
    import torch
    import transformers

    settings = dict(spec.config)
    if "model_type" in settings:  # a whole configuration, built offline
        config = transformers.AutoConfig.for_model(settings.pop("model_type"), **settings)
    else:  # the hub's config.json at the pinned revision, with overrides
        config = transformers.AutoConfig.from_pretrained(spec.name, revision=spec.revision,
                                                         **settings)
    architecture = (config.architectures or ["AutoModelForCausalLM"])[0]
    cls = getattr(transformers, architecture)
    # Auto classes build from a configuration; a model class takes it directly.
    model = cls.from_config(config) if architecture.startswith("Auto") else cls(config)
    model.tie_weights()  # the output layer shares the input embedding, as in training
    classify = "SequenceClassification" in architecture

    def inputs(b):
        tokens = torch.randint(0, config.vocab_size, (b, *spec.sample_shape))
        labels = torch.randint(0, config.num_labels, (b,)) if classify else tokens
        return tokens, labels

    def loss_fn(model, tokens, labels):
        return model(input_ids=tokens, labels=labels).loss

    return model, inputs, loss_fn


# source -> spec -> (model, inputs(b) -> tuple of tensors, loss_fn(model, *inputs)). Models
# are built on the meta device, so a builder allocates nothing. The MLPerf references and
# generated models need their own builders: register one here.
BUILDERS: dict[str, Callable] = {"torchvision": _torchvision, "timm": _timm,
                                 "huggingface": _huggingface}


def model_graph(spec: ModelSpec, b: int, precision: str = "fp32", ckpt: bool = False,
                device: str = "cpu", fake: bool = True) -> OpGraph:
    """The training-step graph of ``spec`` at per-GPU batch size ``b``.

    The model is built on the meta device and materialized as fake tensors (``fake``) or
    real, uninitialized ones on ``device``, since copying fake tensors (as
    nn.TransformerEncoder does with its layers) mixes fake modes.
    """
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    if spec.source not in BUILDERS:
        raise NotImplementedError(f"no graph builder for {spec.source!r} models: add one to "
                                  "dnnperf_graph.BUILDERS, or trace the run with trace_step")
    with torch.device("meta"):
        model, make_inputs, loss_fn = BUILDERS[spec.source](spec)
    if ckpt:
        if not hasattr(model, "gradient_checkpointing_enable"):
            raise NotImplementedError(f"no activation checkpointing for {spec.name}")
        model.gradient_checkpointing_enable()
    # The meta parameters are converted to fake ones by to_empty, so the mode accepts them.
    with (FakeTensorMode(allow_non_fake_inputs=True) if fake else nullcontext(),
          torch.device(device)):
        model = model.to_empty(device=device).train()
        if hasattr(model, "tie_weights"):  # to_empty gives shared weights a copy each
            model.tie_weights()
        optimizer = _optimizer(spec.optimizer, model.parameters())
        return trace_step(model, make_inputs(int(b)), loss_fn, optimizer, precision, device,
                          keep_alive=fake)


def graph_key(spec: ModelSpec, b: int, precision: str, ckpt: bool, device: str) -> str:
    import torch

    described = json.dumps([asdict(spec), int(b), precision, bool(ckpt), device,
                            torch.__version__], sort_keys=True, default=list)
    return hashlib.sha256(described.encode()).hexdigest()[:20]


def cached_graph(spec: ModelSpec, b: int, precision: str = "fp32", ckpt: bool = False,
                 device: str = "cpu", cache: str | Path | None = CACHE) -> OpGraph:
    """`model_graph`, kept in ``cache`` by model, batch size, precision, device and torch."""
    if cache is None:
        return model_graph(spec, b, precision, ckpt, device)
    path = Path(cache) / f"{graph_key(spec, b, precision, ckpt, device)}.json.gz"
    if path.is_file():
        return OpGraph.load(path)
    graph = model_graph(spec, b, precision, ckpt, device)
    graph.save(path)
    return graph


def row_graph(row: Mapping, device: str = "cpu", cache: str | Path | None = CACHE) -> OpGraph:
    """A GPU runs-table row's graph: its model at its per-GPU batch, precision and checkpointing."""
    return cached_graph(model_from_row(row), int(row["b"]), str(row["precision"]),
                        bool(row["ckpt"]), device, cache)
