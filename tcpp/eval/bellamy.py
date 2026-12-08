"""Bellamy (Scheinert et al., CLUSTER 2021): runtime models reused across contexts.

Reimplemented in JAX from the paper and dos-group/bellamy-runtime-prediction at 08272a2
(GPL-3.0, PyTorch 1.8 and PyTorch Geometric 1.7; no code is copied). A run's context is
a set of properties, each encoded as a 40-value vector: text by character n-gram hashing,
numbers in binary. A shared autoencoder compresses each property to a code. The runtime
is a small network over the scale-out features, the essential properties' codes and the
mean of the optional ones'.

- Pretraining, per algorithm, on every run of it (other contexts included): the runtime
  loss plus the autoencoder's reconstruction loss, with a search over dropout, learning
  rate and weight decay, keeping the trial and epoch with the lowest validation loss.
- Prediction for a context: fine-tune the final layer on the training runs with exactly
  that context, which differ only in scale-out; with none, the pretrained model answers.

Two parts of the original are approximated. Its search (Optuna's TPE sampler under Ray
Tune's asynchronous successive halving, 4 trials at a time) is 12 configurations drawn at
random from its grid under synchronous successive halving at the same rungs; TPE draws
its first 10 at random anyway. Its validation split is stratified by context, which
scikit-learn refuses when a context has one run; then the split is not stratified.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

ENCODING_DIM = 40  # a property's vector: a type flag and 39 values
HIDDEN_DIM = 8
EMB_COLUMNS = ("machine_type", "job_args", "data_size_MB", "data_characteristics", "environment")
OPT_COLUMNS = ("job_type", "memory", "slots")
NUMERIC = frozenset({"data_size_MB", "memory", "slots"})  # binary-encoded; the rest hashed
VOCABULARY = frozenset("abcdefghijklmnopqrstuvwxyz0123456789.:,;_-+#@")
TOLERANCE = 1e-6
BATCH_SIZE = 64
EPOCHS = (2500, 2500)  # pretraining, fine-tuning
TRIALS = 12
GRID = {"dropout": (0.05, 0.1, 0.2), "lr": (0.1, 0.01, 0.001),
        "weight_decay": (0.01, 0.001, 0.0001)}
RUNGS = (1000, 2000)  # successive halving, reduction factor 2
FINE_TUNE_LR, FINE_TUNE_DECAY = 0.001, 0.001
PATIENCE = 1000
STOP_BELOW = 5.0  # fine-tuning stops once its mean absolute error is under 5 s
TARGET_NOISE = 0.25  # each step trains on |y + N(0, 0.25)|
SEED = 0  # pretraining's trial draw and validation split, and every network's init
SELU_ALPHA, SELU_SCALE = 1.6732632423543772, 1.0507009873554805
ALPHA_PRIME = -SELU_SCALE * SELU_ALPHA

# Our jobs and C3O's, by algorithm: Bellamy pretrains one model per algorithm. C3O's SGD
# (gradient-descent regression) is the closest of its jobs to our logistic regression.
ALGORITHMS = {"kmeans": "kmeans", "kmeans_disk": "kmeans", "sort": "sort",
              "pagerank": "pagerank", "logreg": "sgd", "aggregate": "aggregate",
              "aggregate_zipf": "aggregate", "join": "join", "tpcds_q25": "tpcds_q25",
              "c3o_kmeans": "kmeans", "c3o_sort": "sort", "c3o_pagerank": "pagerank",
              "c3o_sgd": "sgd", "c3o_grep": "grep"}
# C3O's job_args and data_characteristics per job (Bellamy's transform_c3o_df).
C3O_ARGS = {"grep": (lambda r: "computer", ("line_length", "lines", "p_occurrence")),
            "kmeans": (lambda r: f"{_text(r['k'])} 0.001", ("features", "observations")),
            "pagerank": (lambda r: _text(r["convergence_criterion"]), ("pages", "links")),
            "sgd": (lambda r: _text(r["iterations"]), ("features", "observations")),
            "sort": (lambda r: "", ("line_length", "lines"))}


def _text(value) -> str:
    value = float(value)
    return str(int(value)) if value.is_integer() else str(value)


# Contexts.


def contexts(runs: pd.DataFrame) -> pd.DataFrame:
    """Bellamy's columns for runs in the runs table's form (ours, or `external.c3o_runs`).

    C3O's runs get the job arguments, data characteristics and environment Bellamy gave
    them. Ours get the job id and parameters as arguments, the dataset and its d_*
    settings as characteristics, and Spark's memory settings in the environment. memory
    and slots are cluster totals, as in C3O's files.
    """
    rows = []
    for row in runs.to_dict("records"):
        algorithm = ALGORITHMS.get(row["job_id"], row["job_id"])
        if str(row.get("dataset", "")).startswith("c3o/"):
            arguments, characteristics = C3O_ARGS[algorithm]
            values = {k[2:]: v for k, v in row.items() if k.startswith("p_")}
            job_args = arguments(values)
            data = " ".join(_text(values[c]) for c in characteristics)
            environment = "public cloud aws emr"
        else:
            params = sorted((k, v) for k, v in row.items()
                            if k.startswith("p_") and pd.notna(v))
            job_args = " ".join([row["job_id"]] + [_text(v) for _, v in params])
            settings = sorted((k, v) for k, v in row.items()
                              if k.startswith("d_") and pd.notna(v))
            data = " ".join([str(row.get("dataset", ""))] + [_text(v) for _, v in settings])
            environment = (f"chameleon spark-3.5.1 standalone executor-memory "
                           f"{_text(round(row['M_e'] / 2**20))} memory-fraction "
                           f"{_text(row['f_spark'])}")
        m = int(row["m"])
        rows.append({
            "algorithm": algorithm, "instance_count": m, "machine_type": row["machine_type"],
            "job_type": f"{algorithm}-spark", "job_args": job_args,
            "data_size_MB": float(row["s"]) / 1e6, "data_characteristics": data,
            "environment": environment, "memory": float(row["R_h"]) * m / 1e6,
            "slots": float(row["c_h"]) * m, "gross_runtime": float(row.get("T", np.nan)),
        })
    return pd.DataFrame(rows, index=runs.index)


def _hasher():
    from sklearn.feature_extraction.text import HashingVectorizer

    return HashingVectorizer(n_features=ENCODING_DIM - 1, lowercase=True, analyzer="char_wb",
                             ngram_range=(1, 3), norm="l2", alternate_sign=True)


def encode_property(column: str, value, hasher=None) -> np.ndarray:
    """One property as Bellamy's 40 values: [1, 39 bits] for numbers, [0, hash] for text.

    Text keeps only Bellamy's vocabulary (lower-case letters, digits and .:,;_-+#@), so
    spaces and capitals are dropped before hashing.
    """
    if column in NUMERIC:
        number = 0 if isinstance(value, str) and not value else int(value)
        bits = format(number, "b").zfill(ENCODING_DIM - 1)[-(ENCODING_DIM - 1):]
        return np.array([1.0] + [float(b) for b in bits])
    kept = "".join(c for c in str(value) if c in VOCABULARY)
    hashed = (hasher or _hasher()).transform([kept]).toarray().ravel()
    return np.concatenate([[0.0], hashed])


@dataclass
class Encoded:
    scale_out: np.ndarray  # (n, 3): 1/m, log m, m, min-max scaled
    emb: np.ndarray  # (n, 5, 40)
    opt: np.ndarray  # (n, 3, 40)
    y: np.ndarray  # (n,)


@dataclass
class Encoder:
    """The min-max scaling of the scale-out features, fitted on the pretraining corpus."""

    low: np.ndarray | None = None
    high: np.ndarray | None = None

    @staticmethod
    def _scale_out(frame: pd.DataFrame) -> np.ndarray:
        m = frame["instance_count"].to_numpy(float)
        return np.column_stack([m, 1.0 / (m + TOLERANCE), np.log(m)])

    def fit(self, frame: pd.DataFrame) -> Encoder:
        raw = self._scale_out(frame)
        self.low, self.high = raw.min(axis=0), raw.max(axis=0)
        return self

    def transform(self, frame: pd.DataFrame) -> Encoded:
        raw = self._scale_out(frame)
        span = np.where(self.high > self.low, self.high - self.low, 1.0)
        count, div, log = ((raw - self.low) / span).T
        hasher = _hasher()
        cache: dict = {}

        def vectors(columns):
            out = np.empty((len(frame), len(columns), ENCODING_DIM))
            for j, column in enumerate(columns):
                for i, value in enumerate(frame[column]):
                    key = (column, value)
                    if key not in cache:
                        cache[key] = encode_property(column, value, hasher)
                    out[i, j] = cache[key]
            return out

        return Encoded(np.column_stack([div, log, count]), vectors(EMB_COLUMNS),
                       vectors(OPT_COLUMNS), frame["gross_runtime"].to_numpy(float))


# The network.


def _selu(x):
    return SELU_SCALE * jnp.where(x > 0, x, SELU_ALPHA * jnp.expm1(x))


def _dense(key, fan_in, fan_out, bias=True):
    # kaiming_normal_(mode="fan_in", nonlinearity="selu"): std = (3/4) / sqrt(fan_in)
    layer = {"w": jax.random.normal(key, (fan_in, fan_out)) * 0.75 / math.sqrt(fan_in)}
    if bias:
        layer["b"] = jnp.zeros(fan_out)
    return layer


def init_params(key) -> dict:
    h, down, up = HIDDEN_DIM, HIDDEN_DIM // 2, HIDDEN_DIM * 2
    keys = jax.random.split(key, 8)
    combined = h + (len(EMB_COLUMNS) + 1) * down
    return {
        "scale_out": [_dense(keys[0], 3, up), _dense(keys[1], up, h)],
        "encoder": [_dense(keys[2], ENCODING_DIM, h, False), _dense(keys[3], h, down, False)],
        "decoder": [_dense(keys[4], down, h, False), _dense(keys[5], h, ENCODING_DIM, False)],
        "c_layer": [_dense(keys[6], combined, h), _dense(keys[7], h, 1)],
    }


def _apply(layer, x):
    return x @ layer["w"] + layer.get("b", 0.0)


def _alpha_dropout(key, x, p):
    """PyTorch's AlphaDropout: dropped units take SELU's negative saturation, rescaled."""
    if key is None or p == 0.0:
        return x
    keep = 1.0 - p
    a = (keep + ALPHA_PRIME**2 * keep * p) ** -0.5
    b = -a * ALPHA_PRIME * p
    mask = jax.random.bernoulli(key, keep, x.shape)
    return a * jnp.where(mask, x, ALPHA_PRIME) + b


def forward(params, scale_out, emb, opt, key=None, dropout=0.0):
    """(runtime, reconstructed emb, reconstructed opt) for a batch."""
    s = _selu(_apply(params["scale_out"][1], _selu(_apply(params["scale_out"][0], scale_out))))
    keys = (None, None) if key is None else tuple(jax.random.split(key))

    def encode(x, k):
        hidden = _alpha_dropout(k, _selu(_apply(params["encoder"][0], x)), dropout)
        return _selu(_apply(params["encoder"][1], hidden))

    def decode(code, k):
        hidden = _alpha_dropout(k, _selu(_apply(params["decoder"][0], code)), dropout)
        return jnp.tanh(_apply(params["decoder"][1], hidden))

    n = emb.shape[0]
    emb_codes = encode(emb, keys[0])
    opt_codes = encode(opt, keys[1])
    combined = jnp.concatenate([s, emb_codes.reshape(n, -1), opt_codes.mean(axis=1)], axis=-1)
    hidden = _selu(_apply(params["c_layer"][0], combined))
    runtime = _selu(_apply(params["c_layer"][1], hidden))[:, 0]
    return runtime, decode(emb_codes, keys[0]), decode(opt_codes, keys[1])


def _smooth_l1(predicted, target):
    error = jnp.abs(predicted - target)
    return jnp.mean(jnp.where(error < 1.0, 0.5 * error**2, error - 0.5))


def pretraining_loss(params, batch, key, dropout):
    scale_out, emb, opt, y = batch
    runtime, emb_back, opt_back = forward(params, scale_out, emb, opt, key, dropout)
    return (_smooth_l1(runtime, y) + jnp.mean((emb_back - emb) ** 2)
            + jnp.mean((opt_back - opt) ** 2))


def fine_tuning_loss(params, batch, key, dropout):
    scale_out, emb, opt, y = batch
    runtime, _, _ = forward(params, scale_out, emb, opt)
    return _smooth_l1(runtime, y)


# Training: PyTorch's Adam (weight decay added to the gradient), on trainable parts only.


def _adam_init(params):
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    return {"m": zeros, "v": zeros, "t": 0}


def _make_step(loss, dropout):
    @jax.jit
    def step(params, state, batch, key, lr, decay, mask, t):
        noisy = batch[:3] + (jnp.abs(batch[3] + TARGET_NOISE
                                     * jax.random.normal(key, batch[3].shape)),)
        dropout_key = jax.random.fold_in(key, 1)
        runtime, _, _ = forward(params, *batch[:3])
        value, grads = jax.value_and_grad(loss)(params, noisy, dropout_key, dropout)
        grads = jax.tree_util.tree_map(lambda g, p, k: (g + decay * p) * k, grads, params, mask)
        m = jax.tree_util.tree_map(lambda m, g, k: k * (0.9 * m + 0.1 * g) + (1 - k) * m,
                                   state["m"], grads, mask)
        v = jax.tree_util.tree_map(lambda v, g, k: k * (0.999 * v + 0.001 * g**2) + (1 - k) * v,
                                   state["v"], grads, mask)
        params = jax.tree_util.tree_map(
            lambda p, m, v, k: p - k * lr * (m / (1 - 0.9**t))
            / (jnp.sqrt(v / (1 - 0.999**t)) + 1e-8), params, m, v, mask)
        # Ignite's training metric: the pre-step prediction against the noisy target.
        observed = jnp.sum(jnp.abs(runtime - noisy[3]))
        return params, {"m": m, "v": v}, value, observed
    return step


def _mask(params, trainable: tuple[str, ...]):
    return {name: jax.tree_util.tree_map(lambda p, on=name in trainable: jnp.full_like(p, on),
                                         part)
            for name, part in params.items()}


def _batches(data: Encoded, indices: np.ndarray):
    for start in range(0, len(indices), BATCH_SIZE):
        rows = indices[start:start + BATCH_SIZE]
        yield (jnp.asarray(data.scale_out[rows]), jnp.asarray(data.emb[rows]),
               jnp.asarray(data.opt[rows]), jnp.asarray(data.y[rows]))


_evaluate = jax.jit(lambda params, batch: pretraining_loss(params, batch, None, 0.0))


def _validation_loss(params, data: Encoded) -> float:
    """Ignite's Loss metric: the batch losses weighted by batch size."""
    total, count = 0.0, 0
    for batch in _batches(data, np.arange(len(data.y))):
        total += float(_evaluate(params, batch)) * len(batch[3])
        count += len(batch[3])
    return total / count


@dataclass
class _Trial:
    config: dict
    params: dict
    state: dict
    best: float = math.inf
    best_params: dict | None = None
    epoch: int = 0


def _subset(data: Encoded, rows: np.ndarray) -> Encoded:
    return Encoded(data.scale_out[rows], data.emb[rows], data.opt[rows], data.y[rows])


def _split(frame: pd.DataFrame, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """80/20, stratified by context and scale-out when every group has two runs."""
    from sklearn.model_selection import train_test_split

    keys = ["machine_type", "job_args", "data_size_MB", "data_characteristics", "environment",
            "instance_count"]
    groups = frame[keys].astype(str).agg("_".join, axis=1).to_numpy()
    _, counts = np.unique(groups, return_counts=True)
    stratify = groups if counts.min() >= 2 and len(counts) <= 0.2 * len(groups) else None
    seed = int(rng.integers(2**31))
    return train_test_split(np.arange(len(frame)), test_size=0.2, shuffle=True,
                            stratify=stratify, random_state=seed)


def pretrain(frame: pd.DataFrame, data: Encoded, epochs: int = EPOCHS[0],
             trials: int = TRIALS, rungs=RUNGS, seed: int = 0) -> tuple[dict, dict]:
    """(params, config): the best checkpoint of the best trial, by validation loss."""
    rng = np.random.default_rng(seed)
    train_rows, val_rows = _split(frame, rng)
    train, validation = _subset(data, train_rows), _subset(data, val_rows)
    grid = [dict(zip(GRID, values, strict=True))
            for values in np.array(np.meshgrid(*GRID.values(), indexing="ij")).reshape(3, -1).T]
    chosen = rng.choice(len(grid), size=min(trials, len(grid)), replace=False)
    key = jax.random.PRNGKey(seed)
    live = []
    for i in chosen:
        key, sub = jax.random.split(key)
        params = init_params(sub)
        live.append(_Trial(grid[i], params, _adam_init(params)))
    everyone = list(live)
    mask = _mask(live[0].params, tuple(live[0].params))
    steps = {}
    for stop in [*[r for r in rungs if r < epochs], epochs]:
        for trial in live:
            dropout = float(trial.config["dropout"])
            step = steps.setdefault(dropout, _make_step(pretraining_loss, dropout))
            while trial.epoch < stop:
                order = rng.permutation(len(train.y))
                for batch in _batches(train, order):
                    key, sub = jax.random.split(key)
                    trial.state["t"] += 1
                    trial.params, moments, _, _ = step(
                        trial.params, trial.state, batch, sub, trial.config["lr"],
                        trial.config["weight_decay"], mask, trial.state["t"])
                    trial.state.update(moments)
                trial.epoch += 1
                loss = _validation_loss(trial.params, validation)
                if loss < trial.best:
                    trial.best, trial.best_params = loss, trial.params
        if stop < epochs:
            live = sorted(live, key=lambda t: t.best)[:max(1, len(live) // 2)]
    winner = min(everyone, key=lambda t: t.best)
    return winner.best_params, winner.config


def _learning_rate(epoch: int) -> float:
    """Ignite's linear cycle from 0.001 to 0.01 for 10 epochs, then cosine cycles of 40
    epochs from 0.01 to 0.001."""
    if epoch < 10:
        return 0.01 + (0.001 - 0.01) * abs(epoch / 20 - 0.5) * 2
    progress = ((epoch - 10) % 40) / 40
    return 0.01 + (0.001 - 0.01) / 2 * (1 - math.cos(math.pi * progress))


def fine_tune(params: dict, data: Encoded, epochs: int = EPOCHS[1], seed: int = 0) -> dict:
    """Train the final layer on one context's runs; the scale-out layer joins late."""
    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed)
    trainable = ("c_layer",)
    state = _adam_init(params)
    step = _make_step(fine_tuning_loss, 0.0)
    best_score, best_params, waited = -math.inf, params, 0
    unfreeze_at = int(7.5 * 2 ** len(data.y)) if len(data.y) > 1 else None
    for epoch in range(epochs):
        mask = _mask(params, trainable)
        lr = _learning_rate(epoch)
        total = 0.0
        for batch in _batches(data, rng.permutation(len(data.y))):
            key, sub = jax.random.split(key)
            state["t"] += 1
            params, moments, _, observed = step(params, state, batch, sub, lr,
                                                FINE_TUNE_DECAY, mask, state["t"])
            state.update(moments)
            total += float(observed)
        score = min(-STOP_BELOW, -total / len(data.y))
        if score > best_score:
            best_score, best_params, waited = score, params, 0
        else:
            waited += 1
        if score == -STOP_BELOW or waited >= PATIENCE:
            break
        if unfreeze_at is not None and epoch + 1 == unfreeze_at:
            trainable = ("c_layer", "scale_out")
    return best_params


def predict(params: dict, data: Encoded) -> np.ndarray:
    runtime, _, _ = forward(params, jnp.asarray(data.scale_out), jnp.asarray(data.emb),
                            jnp.asarray(data.opt))
    return np.asarray(runtime)


# The baseline.

_CONTEXT = ("machine_type", "data_size_MB", "job_args", "data_characteristics", "environment")


@dataclass
class Bellamy:
    """Bellamy as a harness baseline: ``fit(train)``, ``predict(test)`` on runs tables.

    ``corpus`` adds runs of other contexts to pretraining, such as C3O's
    (`experiments/external.py`, `c3o_runs`); they are matched to our jobs by algorithm
    (ALGORITHMS), and only algorithms with training runs are pretrained. Test runs of any
    other algorithm get NaN.
    """

    corpus: pd.DataFrame | None = None
    epochs: tuple[int, int] = EPOCHS
    trials: int = TRIALS
    rungs: tuple[int, ...] = RUNGS
    seed: int = SEED
    models: dict = field(default_factory=dict)  # algorithm -> (encoder, params, config)
    history: pd.DataFrame | None = None
    _tuned: dict = field(default_factory=dict)

    def fit(self, train):
        frames = [contexts(train)]
        if self.corpus is not None and len(self.corpus):
            frames.append(contexts(self.corpus))
        self.history = pd.concat(frames, ignore_index=True)
        self.models, self._tuned = {}, {}
        # Only algorithms with training runs: the corpus adds contexts to those, and
        # pretraining the rest (C3O's Grep, for one) would cost minutes for nothing.
        wanted = set(frames[0]["algorithm"])
        for algorithm, rows in self.history.groupby("algorithm", sort=False):
            if algorithm not in wanted:
                continue
            rows = rows.reset_index(drop=True)
            encoder = Encoder().fit(rows)
            params, config = pretrain(rows, encoder.transform(rows), self.epochs[0],
                                      self.trials, self.rungs, self.seed)
            self.models[algorithm] = encoder, params, config
        return self

    def _params_for(self, algorithm, context) -> dict:
        encoder, params, _ = self.models[algorithm]
        key = (algorithm, context)
        if key not in self._tuned:
            history = self.history[self.history["algorithm"] == algorithm]
            same = history[(history[list(_CONTEXT)] == pd.Series(context, index=_CONTEXT))
                           .all(axis=1)]
            self._tuned[key] = (fine_tune(params, encoder.transform(same), self.epochs[1],
                                          self.seed) if len(same) else params)
        return self._tuned[key]

    def predict(self, test):
        frame = contexts(test).reset_index(drop=True)
        predicted = np.full(len(frame), np.nan)
        for (algorithm, *context), rows in frame.groupby(["algorithm", *_CONTEXT],
                                                         sort=False):
            if algorithm not in self.models:
                continue
            encoder = self.models[algorithm][0]
            params = self._params_for(algorithm, tuple(context))
            predicted[rows.index] = predict(params, encoder.transform(rows))
        return predicted
