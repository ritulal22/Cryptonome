"""Explainability: per-feature contributions to each wallet's anomaly score + human-readable reasons.

Attribution method (reported in every result so analysts know what they are looking at):
  * 'shap'    - `shap.TreeExplainer` on the Isolation Forest (if the optional `shap` package is installed)
  * 'shapley' - built-in, dependency-free *sampled Shapley values* (antithetic permutations, baseline =
                population median). Additive: contributions sum to (score - baseline score), and
                correlated features share credit instead of masking each other.
The autoencoder component is always attributed with sampled Shapley values.
Contributions are expressed in "standard deviations of model score", weighted by the ensemble weights.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import AnomalyEnsemble
from .schema import FEATURE_BY_NAME


def _try_shap():
    try:
        import shap
        return shap
    except Exception:
        return None


def _shapley(f, Xs: np.ndarray, n_perm: int, seed: int) -> np.ndarray:
    """Sampled Shapley values of f(X)->(n,) for each row of Xs against an all-zero (median) baseline."""
    n, d = Xs.shape
    rng = np.random.default_rng(seed)
    f0 = float(f(np.zeros((1, d)))[0])
    perms = []
    for _ in range(max(n_perm // 2, 1)):
        p = rng.permutation(d)
        perms += [p, p[::-1]]                          # antithetic pair -> lower variance
    C = np.zeros((n, d))
    for p in perms:
        cur = np.zeros_like(Xs)
        prev = np.full(n, f0)
        for j in p:
            cur[:, j] = Xs[:, j]
            val = f(cur)
            C[:, j] += val - prev
            prev = val
    return C / len(perms)


def contributions(ens: AnomalyEnsemble, F: pd.DataFrame, method: str = "auto", n_perm: int = 12, seed: int = 0) -> tuple[pd.DataFrame, str]:
    method = {"occlusion": "shapley"}.get(method, method)
    Xs = ens.transform(F)
    w_if, w_ae = ens.weights()
    shap = _try_shap() if method in ("auto", "shap") else None
    used = "shapley"
    C_if = None
    if shap is not None:
        try:
            sv = shap.TreeExplainer(ens.iforest).shap_values(Xs)
            C_if = -np.asarray(sv) / ens.if_scale      # shap explains score_samples (lower = more anomalous)
            used = "shap"
        except Exception:
            C_if = None
    if C_if is None:
        if method == "shap":
            raise RuntimeError("explain_method='shap' requested but `shap` is not installed/working.")
        C_if = _shapley(lambda X: ens.if_raw(X) / ens.if_scale, Xs, n_perm, seed)
    C = w_if * C_if
    if ens.ae is not None:
        C = C + w_ae * _shapley(lambda X: ens.ae_raw(X) / ens.ae_scale, Xs, n_perm, seed + 1)
    return pd.DataFrame(C, index=F.index, columns=ens.features), used


def percentile(ens: AnomalyEnsemble, name: str, value: float) -> float:
    ref = ens.ref_features[name]
    return 100.0 * np.searchsorted(ref, value, side="right") / max(len(ref), 1)


def _fmt(spec, v: float) -> str:
    try:
        return spec.fmt.format(v)
    except Exception:
        return f"{v:.2f}"


def reasons_for(ens: AnomalyEnsemble, row: pd.Series, contrib: pd.Series, k: int = 4, min_contrib: float = 0.03) -> list[dict]:
    """Top-k signals that *raised* this wallet's score. Every feature is 'high = suspicious', so a
    signal is only reported when the wallet is actually above the population median for it."""
    out = []
    for name in contrib.sort_values(ascending=False).index:
        if len(out) >= k:
            break
        c = float(contrib[name])
        if c < min_contrib:
            break
        spec = FEATURE_BY_NAME[name]
        v, m = float(row[name]), ens.ref_median[name]
        pct = percentile(ens, name, v)
        if v <= m or pct < 75:
            continue
        text = spec.phrase.format(v=_fmt(spec, v), m=_fmt(spec, m))
        if pct >= 90:
            text += f" - top {max(1, round(100 - pct))}% of wallets"
        out.append({"feature": name, "label": spec.label, "group": spec.group, "value": v,
                    "median": m, "percentile": round(pct, 1), "contribution": round(c, 3), "text": text})
    return out
