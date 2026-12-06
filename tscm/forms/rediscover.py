"""The rediscovery check: a test of the discovery method, not a fitting step.

Two reports. Library selection: how often each node kept its reference form across the
bootstrap. Blind symbolic regression on Tier 3: does a search that is not seeded with the
published terms find Ernest's log m and m terms, or the 2(N - 1)/N all-reduce term?
Either answer is a result: rediscovery supports the procedure, and a different form that
extrapolates better than the published one is a finding.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import sympy

from tscm.fit.data import FitData
from tscm.fit.gpu import GpuRuns
from tscm.forms.catalog import Forms, reference_terms
from tscm.forms.symbolic import template_search
from tscm.mechanisms import gpu, tier3


def library_report(forms: Forms) -> pd.DataFrame:
    """Per unit: reference-form selection frequency, and whether it was retained or on top."""
    rows = []
    for unit in forms.units:
        if unit.top.expression is not None:
            reference = "seed"
            retained = any(f.expression.origin == "seed" for f in unit.forms)
            top = unit.top.expression.origin == "seed"
        else:
            reference = "power_law+z" if unit.node == "V" else reference_terms(unit.node)
            retained = any(f.terms == reference for f in unit.forms) if unit.node != "V" \
                else any("saturation" not in f.terms for f in unit.forms)
            top = unit.top.terms == reference if unit.node != "V" \
                else "saturation" not in unit.top.terms
        rows.append({
            "node": unit.node, "op_type": unit.op_type, "fallback": unit.fallback,
            "reference_frequency": unit.reference_frequency,
            "reference_retained": retained, "reference_on_top": top,
            "top_form": unit.top.label, "forms": len(unit.forms),
        })
    return pd.DataFrame(rows)


def contains_terms(text: str, terms: Mapping[str, str], inputs: Sequence[str]) -> dict:
    """Which target terms appear in ``text`` up to one constant factor.

    Both sides are expanded into summands. A term is present when every one of its summands
    matches a summand of the expression with the same input-free ratio, so c2*log(m)
    contains log(m), c*g - c*g/N contains (N - 1) g / N, and log(m)**2 contains neither.
    """
    names = {name: sympy.Symbol(name) for name in inputs}
    names |= {f"c{i}": sympy.Symbol(f"c{i}") for i in range(10)}
    symbols = {names[name] for name in inputs}
    parse = lambda s: sympy.expand(sympy.sympify(s, locals=names))  # noqa: E731
    summands = sympy.Add.make_args(parse(text))
    found = {}
    for label, term in terms.items():
        ratios = []
        for part in sympy.Add.make_args(parse(term)):
            matches = [sympy.simplify(s / part) for s in summands]
            matches = [r for r in matches if not (r.free_symbols & symbols)]
            if not matches:
                break
            ratios.append(matches)
        else:
            first = ratios[0]
            found[label] = any(all(any(sympy.simplify(r - c) == 0 for r in rest) for rest in
                                   ratios[1:]) for c in first)
            continue
        found[label] = False
    return found


ERNEST_TERMS = {"log_m": "log(m)", "m": "m"}
ALLREDUCE_TERMS = {"allreduce": "(N - 1)*g/N"}


def blind_stage_runtime(datasets: Sequence[FitData], seed: int = 0, **pysr_options) -> list[dict]:
    """Unseeded PySR on stage runtime, inputs v = w V_in / (n B_disk), m and N.

    Constants are per job and stage. Returns each Pareto-front equation with the Ernest
    terms it contains.
    """
    X, y, category = [], [], []
    offset = 0
    for data in datasets:
        x, r = data.x, data.r
        v = tier3.waves(data.n, x["N"][r]) * data.V_in / (data.n * x["B_disk"][r])
        X.append(np.column_stack([v, x["m"][r], x["N"][r]]))
        y.append(data.T_k)
        category.append(offset + data.k)
        offset += len(data.job.stages)
    names = ("v", "m", "N")
    texts = template_search(np.vstack(X), np.concatenate(y), names, np.concatenate(category),
                            seed=seed, **pysr_options)
    return [{"equation": t, **contains_terms(t, ERNEST_TERMS, names)} for t in texts]


def blind_step_time(runs_by_model: Mapping[str, GpuRuns], seed: int = 0,
                    **pysr_options) -> list[dict]:
    """Unseeded PySR on step time, inputs c = b Phi / F_gpu, g = P beta_g / B_ic and N."""
    X, y, category = [], [], []
    for index, runs in enumerate(runs_by_model.values()):
        for cfg, T in zip(runs.cfgs, runs.T_step, strict=True):
            if not (np.isfinite(T) and T > 0):
                continue
            beta_g = gpu.BYTES_PER_PARAMETER[cfg.precision][1]
            bandwidth = cfg.B_ic if np.isfinite(cfg.B_ic) else 1e30
            X.append([cfg.b * cfg.phi / cfg.F_gpu, cfg.P * beta_g / bandwidth, float(cfg.N)])
            y.append(T)
            category.append(index)
    names = ("c", "g", "N")
    texts = template_search(np.array(X), np.array(y), names, np.array(category), seed=seed,
                            **pysr_options)
    return [{"equation": t, **contains_terms(t, ALLREDUCE_TERMS, names)} for t in texts]
