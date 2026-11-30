"""Behavioural feature engineering per wallet.

Layers fused: blockchain (amounts / counterparties) + temporal (cadence, bursts) +
network (IP / ASN / country / ports, attributed to the *sending* wallet of each transaction,
using the earliest sighting of the TXID as its origin) + behavioural / graph (drift,
pass-through, circular flows, centrality).
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from .config import Config
from .schema import FEATURE_NAMES

AUX_COLUMNS = ["n_out_tx", "n_in_tx", "first_seen", "last_seen"]


def empty_features() -> pd.DataFrame:
    return pd.DataFrame(columns=FEATURE_NAMES + AUX_COLUMNS, dtype=float)


def compute_features(edges: pd.DataFrame, net: pd.DataFrame, cfg: Config, as_of: float | None = None) -> pd.DataFrame:
    """Return one row per wallet (index = address). `as_of` truncates the data to ts <= as_of."""
    if as_of is not None:
        edges = edges[edges["ts"] <= as_of]
        if len(net):
            net = net[net["ts"] <= as_of]
    if edges.empty:
        return empty_features()

    t0 = float(edges["ts"].min())
    t1 = float(as_of) if as_of is not None else float(edges["ts"].max())

    # ---- tx-level events per wallet
    o = (edges.groupby(["src", "txid"], as_index=False)
         .agg(ts=("ts", "min"), amt=("amount_btc", "sum")).rename(columns={"src": "wallet"}))
    i = (edges.groupby(["dst", "txid"], as_index=False)
         .agg(ts=("ts", "min"), amt=("amount_btc", "sum")).rename(columns={"dst": "wallet"}))
    ev = pd.concat([o, i], ignore_index=True)

    F = pd.DataFrame(index=pd.Index(ev["wallet"].unique(), name="wallet"))
    F["n_tx"] = ev.groupby("wallet")["txid"].nunique()
    F["n_out_tx"] = o.groupby("wallet")["txid"].nunique()
    F["n_in_tx"] = i.groupby("wallet")["txid"].nunique()
    F["fan_out"] = edges.groupby("src")["dst"].nunique()
    F["fan_in"] = edges.groupby("dst")["src"].nunique()
    F["total_sent_btc"] = o.groupby("wallet")["amt"].sum()
    F["total_recv_btc"] = i.groupby("wallet")["amt"].sum()
    F["max_amount_btc"] = ev.groupby("wallet")["amt"].max()
    st = ev.groupby("wallet")["amt"].agg(["mean", "std"])
    F["amount_cv"] = (st["std"] / st["mean"]).replace([np.inf, -np.inf], 0.0)
    ev["is_round"] = np.isclose(ev["amt"] * 100, np.round(ev["amt"] * 100), atol=1e-6)
    F["round_amount_ratio"] = ev.groupby("wallet")["is_round"].mean()
    F = F.fillna(0.0)
    mx = np.maximum(F["total_sent_btc"], F["total_recv_btc"])
    F["passthrough"] = np.where(mx > 0, np.minimum(F["total_sent_btc"], F["total_recv_btc"]) / np.where(mx > 0, mx, 1), 0.0)

    # ---- temporal + drift (per-wallet loop over sorted timestamps)
    W = float(cfg.burst_window_s)
    split = t0 + cfg.drift_split * (t1 - t0)
    d_base = max((split - t0) / 86400.0, 1 / 24)
    d_rec = max((t1 - split) / 86400.0, 1 / 24)
    cols = {k: {} for k in ("tx_per_day", "burst_1h", "gap_cv", "fast_gap_ratio", "drift_rate", "drift_amount",
                            "first_seen", "last_seen")}
    for w, g in ev.sort_values("ts", kind="stable").groupby("wallet", sort=False):
        t = g["ts"].to_numpy(float)
        a = g["amt"].to_numpy(float)
        n = len(t)
        span_days = max((t[-1] - t[0]) / 86400.0, 1.0)
        cols["tx_per_day"][w] = n / span_days
        j = np.searchsorted(t, t + W, side="right")
        cols["burst_1h"][w] = float((j - np.arange(n)).max())
        gaps = np.diff(t)
        if n >= 3 and gaps.mean() > 0:
            cols["gap_cv"][w] = float(gaps.std() / gaps.mean())
        if n >= 2:
            cols["fast_gap_ratio"][w] = float((gaps < 60).mean())
        base = t < split
        nb, nr = int(base.sum()), int((~base).sum())
        if nb >= 2:
            cols["drift_rate"][w] = abs(float(np.log(((nr + 1) / d_rec) / ((nb + 1) / d_base))))
            if nr >= 1:
                cols["drift_amount"][w] = abs(float(np.log((a[~base].mean() + 1e-4) / (a[base].mean() + 1e-4))))
        cols["first_seen"][w] = float(t[0])
        cols["last_seen"][w] = float(t[-1])
    for k, d in cols.items():
        F[k] = pd.Series(d, dtype=float)

    # ---- network layer
    for c in ("n_ips", "n_asns", "n_countries", "geo_hops", "shared_ip_wallets", "odd_port_ratio"):
        F[c] = 0.0
    if len(net) and {"src_country", "src_asn"}.issubset(net.columns):
        origin = net.sort_values("ts", kind="stable").drop_duplicates("txid", keep="first")
        oe = o.merge(origin[["txid", "src_ip", "src_country", "src_asn", "dst_port", "ts"]]
                     .rename(columns={"ts": "obs_ts"}), on="txid", how="inner")
        if len(oe):
            known = oe[~oe["src_country"].isin(["XX", "ZZ"])]
            F["n_ips"] = oe.groupby("wallet")["src_ip"].nunique()
            F["n_asns"] = oe.groupby("wallet")["src_asn"].nunique()
            F["n_countries"] = known.groupby("wallet")["src_country"].nunique()
            std_ports = set(cfg.standard_ports)
            oe["odd"] = ~oe["dst_port"].fillna(cfg.standard_ports[0]).astype(int).isin(std_ports)
            F["odd_port_ratio"] = oe.groupby("wallet")["odd"].mean()
            ip_w = oe.groupby("src_ip")["wallet"].nunique()
            oe["ip_peers"] = oe["src_ip"].map(ip_w) - 1
            F["shared_ip_wallets"] = oe.groupby("wallet")["ip_peers"].max()
            hops = {}
            for w, g in known.sort_values("obs_ts", kind="stable").groupby("wallet", sort=False):
                if len(g) < 2:
                    continue
                c = g["src_country"].to_numpy()
                tt = g["obs_ts"].to_numpy(float)
                hops[w] = float(((c[1:] != c[:-1]) & ((tt[1:] - tt[:-1]) <= cfg.geo_hop_window_s)).sum())
            F["geo_hops"] = pd.Series(hops, dtype=float)
    F[["n_ips", "n_asns", "n_countries", "geo_hops", "shared_ip_wallets", "odd_port_ratio"]] = \
        F[["n_ips", "n_asns", "n_countries", "geo_hops", "shared_ip_wallets", "odd_port_ratio"]].fillna(0.0)

    # ---- graph layer (wallet projection)
    pair = edges.groupby(["src", "dst"], as_index=False)["amount_btc"].sum()
    Gp = nx.DiGraph()
    Gp.add_weighted_edges_from(pair.itertuples(index=False, name=None))
    pr = nx.pagerank(Gp, alpha=0.85, weight="weight") if Gp.number_of_nodes() else {}
    N = max(Gp.number_of_nodes(), 1)
    F["pagerank_rel"] = pd.Series({k: v * N for k, v in pr.items()}, dtype=float)
    rec = {}
    for w in F.index:
        out_c, in_c = set(Gp.successors(w)), set(Gp.predecessors(w))
        u = len(out_c | in_c)
        rec[w] = len(out_c & in_c) / u if u else 0.0
    F["reciprocity"] = pd.Series(rec, dtype=float)

    F = F.fillna(0.0)
    return F[FEATURE_NAMES + AUX_COLUMNS].astype(float)


def origin_groups(edges: pd.DataFrame, net: pd.DataFrame, min_wallets: int = 3) -> list[list[str]]:
    """Groups of wallets whose transactions were first seen from the same IP (shared infrastructure).
    Groups smaller than `min_wallets` are ignored so benign NAT / family pairs do not count."""
    if edges.empty or net is None or len(net) == 0:
        return []
    origin = net.sort_values("ts", kind="stable").drop_duplicates("txid", keep="first")[["txid", "src_ip"]]
    senders = edges.drop_duplicates(["txid", "src"])[["txid", "src"]]
    m = origin.merge(senders, on="txid")
    g = m.groupby("src_ip")["src"].agg(lambda x: sorted(set(x)))
    return [ws for ws in g if len(ws) >= min_wallets]
