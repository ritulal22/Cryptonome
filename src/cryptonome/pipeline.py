"""End-to-end analysis pipeline: ingest -> enrich -> graph -> features -> ML -> explain -> alerts."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from . import graph as cg
from .config import Config
from .enrich import GeoIPResolver, enrich_network
from .explain import contributions, reasons_for
from .features import compute_features, origin_groups
from .ingest import IngestReport, load_many, load_network, load_transactions
from .models import AnomalyEnsemble, MIN_TRAINING_WALLETS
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


@dataclass
class AnalysisResult:
    cfg: Config
    edges: pd.DataFrame
    net: pd.DataFrame
    graph: nx.DiGraph
    features: pd.DataFrame            # all wallets
    scores: pd.DataFrame              # scored wallets, sorted by risk desc
    contrib: pd.DataFrame
    alerts: list[dict]
    timeline: dict
    ensemble: AnomalyEnsemble | None
    meta: dict
    reports: list[IngestReport] = field(default_factory=list)

    def ego_payload(self, wallet: str) -> dict:
        sub = cg.ego_subgraph(self.graph, wallet, self.cfg.ego_radius, self.cfg.ego_max_nodes)
        return cg.graph_payload(self.graph, sub, wallet)

    def alerts_frame(self) -> pd.DataFrame:
        rows = [{"rank": a["rank"], "wallet": a["wallet"], "severity": a["severity"], "risk": a["risk"],
                 "confidence": a["confidence"], "n_tx": a["n_tx"], "top_signal": a["reasons"][0]["label"] if a["reasons"] else "",
                 "scoring_method": a["scoring_method"],
                 "explanation": " | ".join(r["text"] for r in a["reasons"][:3])} for a in self.alerts]
        return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- scoring
def score_features(F: pd.DataFrame, ens: AnomalyEnsemble, cfg: Config, groups: list[list[str]] | None = None) -> pd.DataFrame:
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
        # wallets that share an origin IP with >=2 other wallets are corroborated by their cluster's
        # strongest members: risk moves part-way toward the mean of the cluster's top-3 risks.
        base = S["risk"].to_dict()
        for ws in groups:
            members = [w for w in ws if w in base]
            if len(members) < 3:
                continue
            top3 = float(np.mean(sorted((base[w] for w in members), reverse=True)[:3]))
            for w in members:
                if top3 > base[w]:
                    S.loc[w, "cluster_boost"] = max(S.loc[w, "cluster_boost"], cfg.cluster_boost * (top3 - base[w]))
        S["risk"] = S["risk"] + S["cluster_boost"]
    agreement = 1.0 - (S["if_score"] - S["ae_score"]).abs()
    S["confidence"] = 0.5 * agreement + 0.5 * np.minimum(hot / 2.0, 1.0)
    S["hot_groups"] = hot.astype(int)
    S["severity"] = [severity(r, cfg) for r in S["risk"]]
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


def _empty_scores() -> pd.DataFrame:
    columns = ["if_raw", "if_score", "ae_raw", "ae_score", "anomaly",
               *(f"g_{group}" for group in GROUPS), "fusion", "cluster_boost",
               "risk", "confidence", "hot_groups", "severity", "rank"]
    return pd.DataFrame(columns=columns)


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


def severity(risk: float, cfg: Config) -> str:
    t = cfg.severity_thresholds
    for name in ("critical", "high", "medium"):
        if risk >= t[name]:
            return name
    return "low"


def _with_cluster_reason(reasons: list[dict], wallet: str, group_of: dict, S: pd.DataFrame, r) -> list[dict]:
    peers = [p for p in group_of.get(wallet, []) if p != wallet]
    if peers and r["cluster_boost"] > 0.005:
        hot = [p for p in peers if p in S.index and S.loc[p, "severity"] != "low"]
        reasons = reasons + [{"feature": "cluster", "label": "Shared-infrastructure cluster", "group": "network",
                              "value": float(len(peers) + 1), "median": 0.0, "percentile": 100.0, "contribution": round(float(r["cluster_boost"]), 3),
                              "text": f"Member of a {len(peers) + 1}-wallet cluster that broadcasts from the same IP; "
                                      f"{len(hot)} other member(s) are independently flagged - corroborates single-operator activity"}]
    return reasons


def _make_alert(w, r, row, c_row, ens, edges, net_e, group_of, S) -> dict:
    reasons = reasons_for(ens, row, c_row) if ens is not None else _rule_reasons(row, c_row)
    return {
        "rank": int(r["rank"]), "wallet": w, "severity": r["severity"], "risk": round(float(r["risk"]), 3),
        "anomaly": round(float(r["anomaly"]), 3), "fusion": round(float(r["fusion"]), 3),
        "cluster_boost": round(float(r["cluster_boost"]), 3),
        "confidence": round(float(r["confidence"]), 2),
        "if_score": round(float(r["if_score"]), 3) if pd.notna(r["if_score"]) else None,
        "ae_score": round(float(r["ae_score"]), 3) if pd.notna(r["ae_score"]) else None,
        "groups": {g: round(float(r[f"g_{g}"]), 2) for g in GROUPS},
        "n_tx": int(row["n_tx"]), "first_seen": float(row["first_seen"]), "last_seen": float(row["last_seen"]),
        "scoring_method": "isolation_forest_autoencoder" if ens is not None else "rule_based",
        "reasons": _with_cluster_reason(reasons, w, group_of, S, r) if ens is not None else reasons,
        "contributions": {k: round(float(v), 3) for k, v in c_row.sort_values(ascending=False).head(8).items()},
        "evidence": cg.build_evidence(w, edges, net_e),
    }


def explain_wallet(res: "AnalysisResult", wallet: str) -> dict | None:
    """Alert-style explanation for ANY scored wallet (used by the dashboard's free lookup)."""
    if wallet not in res.scores.index:
        return None
    groups = origin_groups(res.edges, res.net)
    group_of = {w: ws for ws in groups for w in ws}
    if res.ensemble is None:
        C = res.contrib.loc[[wallet]]
    else:
        C, _ = contributions(res.ensemble, res.features.loc[[wallet]], res.cfg.explain_method, seed=res.cfg.seed)
    return _make_alert(wallet, res.scores.loc[wallet], res.features.loc[wallet], C.loc[wallet],
                       res.ensemble, res.edges, res.net, group_of, res.scores)


# ----------------------------------------------------------------------------- timeline
def risk_timeline(edges, net, ens, cfg, wallets: list[str]) -> dict:
    """Re-score the same wallets on growing time windows (model fixed) -> how risk develops."""
    t0, t1 = float(edges["ts"].min()), float(edges["ts"].max())
    if t1 <= t0:
        ends = [t0]
    else:
        nW = max(cfg.timeline_windows, 2)
        ends = [t0 + (t1 - t0) * (i + 1) / nW for i in range(nW)]
    series = {w: [] for w in wallets}
    growth = []
    for T in ends:
        e, n = edges[edges["ts"] <= T], net[net["ts"] <= T] if len(net) else net
        growth.append({"t": T, "tx": int(e["txid"].nunique()), "wallets": int(pd.unique(pd.concat([e["src"], e["dst"]])).size)})
        if not wallets:
            continue
        F = compute_features(e, n, cfg, as_of=T)
        ok = F[F["n_tx"] >= cfg.min_tx_for_scoring]
        if len(ok):
            network_available = bool(len(n) and n["txid"].isin(e["txid"]).any())
            S = score_features(ok, ens, cfg, origin_groups(e, n)) if ens is not None \
                else score_rules(ok, cfg, network_available)[0]
        else:
            S = _empty_scores()
        for w in wallets:
            if w in S.index:
                series[w].append({"t": T, "risk": round(float(S.loc[w, "risk"]), 3), "n_tx": int(F.loc[w, "n_tx"])})
            else:
                series[w].append({"t": T, "risk": None, "n_tx": int(F.loc[w, "n_tx"]) if w in F.index else 0})
    return {"windows": ends, "wallets": series, "graph_growth": growth}


# ----------------------------------------------------------------------------- main
def analyze_frames(edges: pd.DataFrame, net: pd.DataFrame, cfg: Config | None = None,
                   ensemble: AnomalyEnsemble | None = None, resolver: GeoIPResolver | None = None,
                   reports: list[IngestReport] | None = None, with_timeline: bool = True) -> AnalysisResult:
    cfg = cfg or Config()
    if edges.empty:
        raise ValueError("No transactions to analyse - check the input files and column names.")
    resolver = resolver or GeoIPResolver(cfg.geoip_db, cfg.geoip_asn_db)
    net_e = enrich_network(net, resolver)
    G = cg.build_graph(edges, net_e)
    F = compute_features(edges, net_e, cfg)
    scorable = F[F["n_tx"] >= cfg.min_tx_for_scoring]
    ens = ensemble
    model_error = None
    if ens is None and len(scorable) >= MIN_TRAINING_WALLETS:
        try:
            ens = AnomalyEnsemble(cfg).fit(scorable)
        except (ImportError, RuntimeError, ValueError) as exc:
            model_error = str(exc)

    txids = set(edges["txid"].dropna().astype(str))
    network_txids = set(net_e["txid"].dropna().astype(str)) if len(net_e) else set()
    matched_network = net_e[net_e["txid"].astype(str).isin(txids)] if len(net_e) else net_e
    network_available = bool(len(matched_network))

    if not len(scorable):
        S = _empty_scores()
        C = pd.DataFrame(index=scorable.index, columns=FEATURE_NAMES, dtype=float)
        method = "none"
        model_status = {
            "status": "unavailable",
            "training": "skipped",
            "available_wallets": 0,
            "required_wallets": MIN_TRAINING_WALLETS,
            "method": "none",
            "fallback": None,
            "reason": f"No wallets meet min_tx_for_scoring={cfg.min_tx_for_scoring}; no risk scores were generated.",
        }
    elif ens is not None:
        S = score_features(scorable, ens, cfg, origin_groups(edges, net_e))
        top_idx = S.nlargest(cfg.max_alerts, "risk").index
        top_contrib, method = contributions(ens, scorable.loc[top_idx], cfg.explain_method, seed=cfg.seed)
        C = pd.DataFrame(0.0, index=scorable.index, columns=FEATURE_NAMES)
        C.loc[top_contrib.index] = top_contrib
        model_status = {
            "status": "trained",
            "training": "completed",
            "available_wallets": len(scorable),
            "required_wallets": MIN_TRAINING_WALLETS,
            "method": f"isolation_forest + {ens.ae_backend}",
            "fallback": None,
            "reason": None,
        }
    else:
        S, C = score_rules(scorable, cfg, network_available)
        method = "rule-based"
        if model_error:
            training = "failed"
            reason = f"Model training failed; transparent rule-based fallback is active: {model_error}"
        else:
            training = "skipped"
            reason = (f"Insufficient training wallets: {len(scorable)} available; "
                      f"{MIN_TRAINING_WALLETS} required. Rule-based fallback is active.")
        model_status = {
            "status": "fallback",
            "training": training,
            "available_wallets": len(scorable),
            "required_wallets": MIN_TRAINING_WALLETS,
            "method": "rule-based",
            "fallback": "explicit behavioral thresholds",
            "reason": reason,
        }
    S = S.sort_values("risk", ascending=False)
    S["rank"] = np.arange(1, len(S) + 1)
    cg.attach_scores(G, S)
    groups = origin_groups(edges, net_e)
    group_of = {w: ws for ws in groups for w in ws}

    alerts = []
    for w, r in S.iterrows():
        if len(alerts) >= cfg.max_alerts:
            break
        if r["severity"] == "low":
            continue
        alerts.append(_make_alert(w, r, F.loc[w], C.loc[w], ens, edges, net_e, group_of, S))
    top = [a["wallet"] for a in alerts[:cfg.report_graphs]]
    timeline = risk_timeline(edges, net_e, ens, cfg, top) if with_timeline else {"windows": [], "wallets": {}, "graph_growth": []}
    meta = {
        "wallets_total": int(len(F)), "wallets_scored": int(len(S)), "transactions": int(edges["txid"].nunique()),
        "model": model_status,
        "network_observations": int(len(net_e)), "network_observations_matched": int(len(matched_network)),
        "network_txids": len(network_txids), "network_txids_matched": len(network_txids.intersection(txids)),
        "ip_addresses": int(matched_network["src_ip"].nunique()) if len(matched_network) else 0,
        "time_range": [float(edges["ts"].min()), float(edges["ts"].max())],
        "time_points": int(edges["ts"].nunique()),
        "alerts": len(alerts), "severity_counts": {s: int((S["severity"] == s).sum()) for s in SEVERITIES},
        "ae_backend": ens.ae_backend if ens is not None else "not trained", "explain_method": method,
        "geoip_source": resolver.source, "geoip_synthetic": resolver.synthetic,
        "graph": {"nodes": G.number_of_nodes(), "edges": G.number_of_edges()},
        "shared_infrastructure": cg.shared_infrastructure(G)[:10],
    }
    return AnalysisResult(cfg, edges, net_e, G, F, S, C, alerts, timeline, ens, meta, reports or [])


def analyze_files(tx_paths, net_paths=None, cfg: Config | None = None, model_path: str | Path | None = None,
                  with_timeline: bool = True, resolver: GeoIPResolver | None = None) -> AnalysisResult:
    cfg = cfg or Config()
    edges, r1 = load_many(tx_paths, load_transactions)
    net, r2 = (load_many(net_paths, load_network) if net_paths else (pd.DataFrame(columns=["txid", "ts", "src_ip", "dst_ip", "src_port", "dst_port"]), []))
    ens = AnomalyEnsemble.load(model_path) if model_path else None
    res = analyze_frames(edges, net, cfg, ensemble=ens, resolver=resolver,
                         reports=r1 + r2, with_timeline=with_timeline)
    warnings = []
    model_status = res.meta["model"]
    if model_status["status"] in ("fallback", "unavailable"):
        warnings.append(model_status["reason"])
    if not len(net):
        warnings.append("No network data supplied - network-layer signals are disabled.")
    else:
        matched = res.meta["network_txids_matched"]
        total = res.meta["network_txids"]
        if matched == 0:
            warnings.append(
                "Network observations do not match any transaction TXIDs. "
                "Network-to-wallet links and shared-infrastructure findings are unavailable; "
                "use observations captured for these exact transactions."
            )
        elif matched < total:
            warnings.append(
                f"Network coverage is partial: {matched:,} of {total:,} unique network TXIDs "
                "match the transaction data; unmatched observations cannot be linked."
            )
        if res.meta["geoip_source"] == "none":
            warnings.append("No GeoIP database supplied - country and ASN enrichment is disabled.")
    if res.meta["time_points"] == 1:
        warnings.append("All transactions share one timestamp; graph and behavioral trend analysis is unavailable.")
    if warnings:
        res.meta["warnings"] = warnings
    return res


# ----------------------------------------------------------------------------- evaluation
def evaluate(result: AnalysisResult, truth: pd.DataFrame, ks=(10, 20, 30, 50)) -> dict:
    """Compare ranking with planted ground truth (only for synthetic data)."""
    pos = set(truth.loc[(truth["label"] == 1), "wallet"])
    core = set(truth.loc[(truth["core"] == 1), "wallet"])
    ranked = list(result.scores.index)
    out = {"positives": len(pos), "core_positives": len(core), "scored": len(ranked)}
    for k in ks:
        topk = ranked[:k]
        out[f"precision@{k}"] = round(sum(w in pos for w in topk) / k, 3)
        out[f"core_recall@{k}"] = round(sum(w in core for w in topk) / max(len(core), 1), 3)
    ranks = {w: i + 1 for i, w in enumerate(ranked)}
    miss = [(w, ranks.get(w)) for w in core]
    out["core_median_rank"] = float(np.median([r for _, r in miss if r])) if any(r for _, r in miss) else None
    pat = truth.set_index("wallet")["pattern"].to_dict()
    out["per_pattern_best_rank"] = {}
    for p in sorted(truth.loc[truth["core"] == 1, "pattern"].unique()):
        rs = [ranks[w] for w in truth.loc[truth["pattern"] == p, "wallet"] if w in ranks]
        out["per_pattern_best_rank"][p] = {"n": len(rs), "best_rank": min(rs) if rs else None,
                                           "median_rank": float(np.median(rs)) if rs else None}
    return out
