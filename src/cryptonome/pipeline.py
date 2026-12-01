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
from .explain import contributions
from .features import compute_features, origin_groups
from .ingest import IngestReport, load_many, load_network, load_transactions
from .investigation import _make_alert, explain_wallet, risk_timeline
from .models import AnomalyEnsemble, MIN_TRAINING_WALLETS
from .schema import FEATURE_NAMES
from .scoring import RULE_THRESHOLDS, SEVERITIES, _empty_scores, score_features, score_rules, severity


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
