"""Risk scoring, rule-based fallback, and severity policy."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .models import AnomalyEnsemble
from .schema import FEATURE_BY_NAME, FEATURE_NAMES, GROUPS

SEVERITIES = ["critical", "high", "medium", "low"]
RULE_THRESHOLDS = {
    "fan_out": ("blockchain", 5.0),
    "fan_in": ("blockchain", 5.0),
    "amount_cv": ("blockchain", 2.0),
    "max_amount_btc": ("blockchain", 10.0),
    "tx_per_day": ("temporal", 10.0),
    "burst_1h": ("temporal", 5.0),
    "fast_gap_ratio": ("temporal", 0.5),
    "drift_rate": ("temporal", 1.0),
    "drift_amount": ("temporal", 1.0),
    "passthrough": ("behavioral", 0.9),
    "round_amount_ratio": ("behavioral", 0.8),
    "reciprocity": ("behavioral", 0.75),
    "pagerank_rel": ("behavioral", 3.0),
    "n_ips": ("network", 3.0),
    "n_asns": ("network", 2.0),
    "n_countries": ("network", 2.0),
    "geo_hops": ("network", 1.0),
    "shared_ip_wallets": ("network", 2.0),
    "odd_port_ratio": ("network", 0.5),
}


def score_features(F: pd.DataFrame, ens: AnomalyEnsemble, cfg: Config,
                   groups: list[list[str]] | None = None) -> pd.DataFrame:
    """Ensemble anomaly score + multi-signal fusion (+ cluster corroboration) -> risk, confidence, severity."""
    S = ens.score(F)
    Xs = ens.transform(F)
    z = np.clip(Xs, 0, 10)
    gw = cfg.group_weights
    fusion = np.zeros(len(F))
    hot = np.zeros(len(F))
    for g in GROUPS:
        idx = [i for i, n in enumerate(ens.features) if FEATURE_BY_NAME[n].group == g]
        top2 = np.sort(z[:, idx], axis=1)[:, -2:].mean(axis=1)
        gs = 1.0 - np.exp(-top2 / 3.0)
        S[f"g_{g}"] = gs
        fusion += gw.get(g, 0.25) * gs
        hot += (gs >= 0.63)
    fusion /= sum(gw.get(g, 0.25) for g in GROUPS)
    S["fusion"] = fusion
    S["risk"] = (1 - cfg.fusion_weight) * S["anomaly"] + cfg.fusion_weight * fusion
    S["cluster_boost"] = 0.0
    if groups and cfg.cluster_boost > 0:
        base = S["risk"].to_dict()
        for wallets in groups:
            members = [wallet for wallet in wallets if wallet in base]
            if len(members) < 3:
                continue
            top3 = float(np.mean(sorted((base[wallet] for wallet in members), reverse=True)[:3]))
            for wallet in members:
                if top3 > base[wallet]:
                    S.loc[wallet, "cluster_boost"] = max(
                        S.loc[wallet, "cluster_boost"],
                        cfg.cluster_boost * (top3 - base[wallet]),
                    )
        S["risk"] = S["risk"] + S["cluster_boost"]
    agreement = 1.0 - (S["if_score"] - S["ae_score"]).abs()
    S["confidence"] = 0.5 * agreement + 0.5 * np.minimum(hot / 2.0, 1.0)
    S["hot_groups"] = hot.astype(int)
    S["severity"] = [severity(risk, cfg) for risk in S["risk"]]
    return S


def score_rules(F: pd.DataFrame, cfg: Config, network_available: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Conservative, explicit threshold rules for datasets too small to train a model."""
    groups = ["blockchain", "temporal", "behavioral"]
    if network_available:
        groups.append("network")
    C = pd.DataFrame(0.0, index=F.index, columns=FEATURE_NAMES)
    for name, (group, threshold) in RULE_THRESHOLDS.items():
        if group in groups:
            C[name] = (F[name].astype(float) >= threshold).astype(float)

    S = pd.DataFrame(index=F.index)
    active = np.zeros(len(F), dtype=int)
    for group in GROUPS:
        names = [name for name, (feature_group, _) in RULE_THRESHOLDS.items() if feature_group == group]
        group_score = C[names].max(axis=1) if group in groups else pd.Series(0.0, index=F.index)
        S[f"g_{group}"] = group_score
        active += group_score.to_numpy(dtype=int)
    risk = active / len(groups)
    S["if_raw"] = np.nan
    S["if_score"] = np.nan
    S["ae_raw"] = np.nan
    S["ae_score"] = np.nan
    S["anomaly"] = risk
    S["fusion"] = risk
    S["cluster_boost"] = 0.0
    S["risk"] = risk
    S["confidence"] = np.minimum(0.55, 0.2 + active * 0.1)
    S["hot_groups"] = active
    S["severity"] = [severity(value, cfg) for value in risk]
    return S, C


def severity(risk: float, cfg: Config) -> str:
    thresholds = cfg.severity_thresholds
    for name in ("critical", "high", "medium"):
        if risk >= thresholds[name]:
            return name
    return "low"


def _empty_scores() -> pd.DataFrame:
    columns = ["if_raw", "if_score", "ae_raw", "ae_score", "anomaly",
               *(f"g_{group}" for group in GROUPS), "fusion", "cluster_boost",
               "risk", "confidence", "hot_groups", "severity", "rank"]
    return pd.DataFrame(columns=columns)
