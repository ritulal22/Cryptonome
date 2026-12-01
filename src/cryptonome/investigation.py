"""Alert explanations and time-window investigation helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import graph as cg
from .config import Config
from .explain import contributions, reasons_for
from .features import compute_features, origin_groups
from .models import AnomalyEnsemble, MIN_TRAINING_WALLETS
from .schema import FEATURE_BY_NAME, FEATURE_NAMES
from .scoring import RULE_THRESHOLDS, _empty_scores, score_features, score_rules


def _rule_reasons(row: pd.Series, contrib: pd.Series) -> list[dict]:
    reasons = []
    for name in contrib[contrib > 0].index:
        spec = FEATURE_BY_NAME[name]
        value = float(row[name])
        threshold = RULE_THRESHOLDS[name][1]
        reasons.append({
            "feature": name,
            "label": spec.label,
            "group": spec.group,
            "value": value,
            "median": threshold,
            "percentile": None,
            "contribution": float(contrib[name]),
            "text": (f"{spec.label}: observed {value:g} met the heuristic threshold of {threshold:g}; "
                     "this is a rule-based indicator, not a finding of wrongdoing."),
        })
    return reasons[:4]


def _with_cluster_reason(reasons: list[dict], wallet: str, group_of: dict,
                         scores: pd.DataFrame, row: pd.Series) -> list[dict]:
    peers = [peer for peer in group_of.get(wallet, []) if peer != wallet]
    if peers and row["cluster_boost"] > 0.005:
        hot = [peer for peer in peers if peer in scores.index and scores.loc[peer, "severity"] != "low"]
        reasons = reasons + [{
            "feature": "cluster",
            "label": "Shared-infrastructure cluster",
            "group": "network",
            "value": float(len(peers) + 1),
            "median": 0.0,
            "percentile": 100.0,
            "contribution": round(float(row["cluster_boost"]), 3),
            "text": (f"Member of a {len(peers) + 1}-wallet cluster that broadcasts from the same IP; "
                     f"{len(hot)} other member(s) are independently flagged - corroborates single-operator activity"),
        }]
    return reasons


def _make_alert(wallet, row, features, contributions_row, ensemble, edges, net, group_of, scores) -> dict:
    reasons = reasons_for(ensemble, features, contributions_row) if ensemble is not None \
        else _rule_reasons(features, contributions_row)
    return {
        "rank": int(row["rank"]), "wallet": wallet, "severity": row["severity"], "risk": round(float(row["risk"]), 3),
        "anomaly": round(float(row["anomaly"]), 3), "fusion": round(float(row["fusion"]), 3),
        "cluster_boost": round(float(row["cluster_boost"]), 3),
        "confidence": round(float(row["confidence"]), 2),
        "if_score": round(float(row["if_score"]), 3) if pd.notna(row["if_score"]) else None,
        "ae_score": round(float(row["ae_score"]), 3) if pd.notna(row["ae_score"]) else None,
        "groups": {group: round(float(row[f"g_{group}"]), 2) for group in ("blockchain", "network", "temporal", "behavioral")},
        "n_tx": int(features["n_tx"]), "first_seen": float(features["first_seen"]),
        "last_seen": float(features["last_seen"]),
        "scoring_method": "isolation_forest_autoencoder" if ensemble is not None else "rule_based",
        "reasons": _with_cluster_reason(reasons, wallet, group_of, scores, row) if ensemble is not None else reasons,
        "contributions": {key: round(float(value), 3)
                          for key, value in contributions_row.sort_values(ascending=False).head(8).items()},
        "evidence": cg.build_evidence(wallet, edges, net),
    }


def explain_wallet(result: "AnalysisResult", wallet: str) -> dict | None:
    """Alert-style explanation for ANY scored wallet (used by the dashboard's free lookup)."""
    if wallet not in result.scores.index:
        return None
    groups = origin_groups(result.edges, result.net)
    group_of = {member: group for group in groups for member in group}
    if result.ensemble is None:
        contributions_frame = result.contrib.loc[[wallet]]
    else:
        contributions_frame, _ = contributions(
            result.ensemble, result.features.loc[[wallet]], result.cfg.explain_method, seed=result.cfg.seed
        )
    return _make_alert(
        wallet, result.scores.loc[wallet], result.features.loc[wallet], contributions_frame.loc[wallet],
        result.ensemble, result.edges, result.net, group_of, result.scores,
    )


def risk_timeline(edges: pd.DataFrame, net: pd.DataFrame, ensemble: AnomalyEnsemble | None,
                  cfg: Config, wallets: list[str]) -> dict:
    """Re-score the same wallets on growing time windows (model fixed) -> how risk develops."""
    t0, t1 = float(edges["ts"].min()), float(edges["ts"].max())
    if t1 <= t0:
        ends = [t0]
    else:
        n_windows = max(cfg.timeline_windows, 2)
        ends = [t0 + (t1 - t0) * (i + 1) / n_windows for i in range(n_windows)]
    series = {wallet: [] for wallet in wallets}
    growth = []
    for end in ends:
        edge_window = edges[edges["ts"] <= end]
        net_window = net[net["ts"] <= end] if len(net) else net
        growth.append({
            "t": end,
            "tx": int(edge_window["txid"].nunique()),
            "wallets": int(pd.unique(pd.concat([edge_window["src"], edge_window["dst"]])).size),
        })
        if not wallets:
            continue
        features = compute_features(edge_window, net_window, cfg, as_of=end)
        scorable = features[features["n_tx"] >= cfg.min_tx_for_scoring]
        if len(scorable):
            network_available = bool(len(net_window) and net_window["txid"].isin(edge_window["txid"]).any())
            scores = score_features(scorable, ensemble, cfg, origin_groups(edge_window, net_window)) \
                if ensemble is not None else score_rules(scorable, cfg, network_available)[0]
        else:
            scores = _empty_scores()
        for wallet in wallets:
            if wallet in scores.index:
                series[wallet].append({
                    "t": end,
                    "risk": round(float(scores.loc[wallet, "risk"]), 3),
                    "n_tx": int(features.loc[wallet, "n_tx"]),
                })
            else:
                series[wallet].append({
                    "t": end,
                    "risk": None,
                    "n_tx": int(features.loc[wallet, "n_tx"]) if wallet in features.index else 0,
                })
    return {"windows": ends, "wallets": series, "graph_growth": growth}
