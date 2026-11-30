"""Unified investigation graph: wallets <-> transactions <-> IPs <-> ASNs.

Node ids are prefixed:  w:<address>  t:<txid>  i:<ip>  a:<asn>
Edges:  w -> t   (wallet funded the tx)      t -> w (tx paid the wallet)
        i -> t   (IP was seen broadcasting)  i -> a (IP belongs to ASN)
This is what lets an investigator follow   wallet -> transaction -> IP   in one trail.
"""
from __future__ import annotations

from collections import deque

import networkx as nx
import numpy as np
import pandas as pd


def build_graph(edges: pd.DataFrame, net: pd.DataFrame) -> nx.DiGraph:
    G = nx.DiGraph()
    if edges.empty:
        return G
    sent = edges.groupby(["src", "txid"], as_index=False).agg(amt=("amount_btc", "sum"))
    paid = edges.groupby(["dst", "txid"], as_index=False).agg(amt=("amount_btc", "sum"))
    txs = edges.groupby("txid").agg(ts=("ts", "min"), amount=("amount_btc", "sum"))
    for txid, r in txs.iterrows():
        G.add_node(f"t:{txid}", kind="tx", label=txid[:10] + "…", full=txid, ts=float(r["ts"]), amount=float(r["amount"]))
    for w, txid, amt in sent.itertuples(index=False):
        G.add_node(f"w:{w}", kind="wallet", label=w[:8] + "…", full=w)
        G.add_edge(f"w:{w}", f"t:{txid}", kind="spend", amount=float(amt))
    for w, txid, amt in paid.itertuples(index=False):
        G.add_node(f"w:{w}", kind="wallet", label=w[:8] + "…", full=w)
        G.add_edge(f"t:{txid}", f"w:{w}", kind="pay", amount=float(amt))
    if len(net):
        has_geo = "src_country" in net.columns
        known = set(txs.index)
        first = net.sort_values("ts", kind="stable").drop_duplicates("txid")[["txid", "src_ip"]]
        origin = dict(zip(first["txid"], first["src_ip"]))
        for r in net.itertuples(index=False):
            if r.txid not in known:
                continue
            ip_id, t_id = f"i:{r.src_ip}", f"t:{r.txid}"
            if ip_id not in G:
                G.add_node(ip_id, kind="ip", label=r.src_ip, full=r.src_ip,
                           country=getattr(r, "src_country", "XX") if has_geo else "XX",
                           asn=int(getattr(r, "src_asn", 0)) if has_geo else 0,
                           org=getattr(r, "src_org", "") if has_geo else "")
            if not G.has_edge(ip_id, t_id):
                G.add_edge(ip_id, t_id, kind="seen", origin=(origin.get(r.txid) == r.src_ip), ts=float(r.ts))
            if has_geo and int(r.src_asn):
                a_id = f"a:{int(r.src_asn)}"
                if a_id not in G:
                    G.add_node(a_id, kind="asn", label=f"AS{int(r.src_asn)}", full=f"AS{int(r.src_asn)}", org=r.src_org)
                if not G.has_edge(ip_id, a_id):
                    G.add_edge(ip_id, a_id, kind="in_asn")
    return G


def attach_scores(G: nx.DiGraph, scores: pd.DataFrame) -> None:
    for w, r in scores["risk"].items():
        n = f"w:{w}"
        if n in G:
            G.nodes[n]["risk"] = float(r)


# --------------------------------------------------------------------------- queries
def wallet_projection(G: nx.DiGraph) -> nx.DiGraph:
    """Wallet -> wallet money-flow graph derived from the unified graph."""
    P = nx.DiGraph()
    for t, d in G.nodes(data=True):
        if d.get("kind") != "tx":
            continue
        ins = [(u, G.edges[u, t]["amount"]) for u in G.predecessors(t) if G.nodes[u]["kind"] == "wallet"]
        outs = [(v, G.edges[t, v]["amount"]) for v in G.successors(t) if G.nodes[v]["kind"] == "wallet"]
        tot = sum(a for _, a in ins) or 1.0
        for u, ua in ins:
            for v, va in outs:
                w = va * ua / tot
                if P.has_edge(u, v):
                    P[u][v]["weight"] += w
                    P[u][v]["n_tx"] += 1
                else:
                    P.add_edge(u, v, weight=w, n_tx=1)
    return P


def trace_funds(G: nx.DiGraph, wallet: str, depth: int = 3, direction: str = "out", min_btc: float = 0.0) -> list[dict]:
    """Breadth-first follow-the-money from `wallet` (direction 'out' = where did it go, 'in' = where from)."""
    P = wallet_projection(G)
    start = f"w:{wallet}"
    if start not in P:
        raise KeyError(f"Wallet not in graph: {wallet}")
    nbrs = P.successors if direction == "out" else P.predecessors
    seen, q, hops = {start}, deque([(start, 0)]), []
    while q:
        node, d = q.popleft()
        if d >= depth:
            continue
        for nxt in nbrs(node):
            e = P[node][nxt] if direction == "out" else P[nxt][node]
            if e["weight"] < min_btc:
                continue
            hops.append({"depth": d + 1, "from": G.nodes[node]["full"] if direction == "out" else G.nodes[nxt]["full"],
                         "to": G.nodes[nxt]["full"] if direction == "out" else G.nodes[node]["full"],
                         "btc": round(e["weight"], 8), "n_tx": e["n_tx"]})
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, d + 1))
    return hops


def shared_infrastructure(G: nx.DiGraph, min_wallets: int = 2) -> list[dict]:
    """IPs that originated transactions for >= min_wallets different wallets (single-operator hint)."""
    out = []
    for n, d in G.nodes(data=True):
        if d.get("kind") != "ip":
            continue
        wallets = set()
        for t in G.successors(n):
            if G.nodes[t].get("kind") != "tx" or not G.edges[n, t].get("origin"):
                continue
            wallets.update(G.nodes[u]["full"] for u in G.predecessors(t) if G.nodes[u]["kind"] == "wallet")
        if len(wallets) >= min_wallets:
            out.append({"ip": d["full"], "country": d.get("country"), "asn": d.get("asn"),
                        "n_wallets": len(wallets), "wallets": sorted(wallets)})
    return sorted(out, key=lambda r: -r["n_wallets"])


def communities(G: nx.DiGraph, seed: int = 42) -> list[set]:
    P = wallet_projection(G).to_undirected()
    if P.number_of_nodes() == 0:
        return []
    comms = nx.community.louvain_communities(P, weight="weight", seed=seed)
    return sorted(({G.nodes[n]["full"] for n in c} for c in comms), key=len, reverse=True)


# --------------------------------------------------------------------------- visual payload
def ego_subgraph(G: nx.DiGraph, wallet: str, radius: int = 4, max_nodes: int = 90) -> nx.DiGraph:
    """BFS neighbourhood (undirected) of a wallet, capped to max_nodes, ASNs hung off included IPs."""
    start = f"w:{wallet}"
    if start not in G:
        return nx.DiGraph()
    U = G.to_undirected(as_view=True)
    seen, order, q = {start}, [start], deque([(start, 0)])
    while q and len(order) < max_nodes:
        n, d = q.popleft()
        if d >= radius:
            continue
        for m in sorted(U.neighbors(n), key=lambda x: (G.nodes[x]["kind"] == "asn", str(x))):
            if m not in seen and len(order) < max_nodes:
                seen.add(m)
                order.append(m)
                q.append((m, d + 1))
    return G.subgraph(order).copy()


def graph_payload(G: nx.DiGraph, sub: nx.DiGraph, focus: str, seed: int = 7) -> dict:
    """JSON-serialisable nodes/edges with a deterministic layout (computed server-side, so the
    browser needs no physics engine and works fully offline)."""
    if sub.number_of_nodes() == 0:
        return {"nodes": [], "edges": [], "focus": f"w:{focus}"}
    pos = nx.spring_layout(sub.to_undirected(), seed=seed, iterations=120, k=1.4 / max(np.sqrt(sub.number_of_nodes()), 1))
    xs = np.array([p[0] for p in pos.values()])
    ys = np.array([p[1] for p in pos.values()])
    sx, sy = (xs.max() - xs.min()) or 1.0, (ys.max() - ys.min()) or 1.0
    nodes = []
    for n, d in sub.nodes(data=True):
        nodes.append({"id": n, "kind": d["kind"], "label": d.get("label", n), "full": d.get("full", n),
                      "x": round(float((pos[n][0] - xs.min()) / sx), 4), "y": round(float((pos[n][1] - ys.min()) / sy), 4),
                      "risk": round(float(d.get("risk", 0.0)), 3) if d["kind"] == "wallet" else None,
                      "country": d.get("country"), "asn": d.get("asn"), "org": d.get("org"),
                      "amount": round(float(d["amount"]), 6) if d["kind"] == "tx" else None})
    edges = [{"s": u, "t": v, "kind": d.get("kind", ""), "amount": round(float(d["amount"]), 6) if "amount" in d else None}
             for u, v, d in sub.edges(data=True)]
    return {"nodes": nodes, "edges": edges, "focus": f"w:{focus}"}


# --------------------------------------------------------------------------- evidence trail
def build_evidence(wallet: str, edges: pd.DataFrame, net: pd.DataFrame, max_items: int = 6) -> dict:
    """Concrete, checkable evidence for an alert: key transactions, origin IPs, shared-IP peers."""
    out_tx = edges[edges["src"] == wallet]
    in_tx = edges[edges["dst"] == wallet]
    rows = []
    for direction, df, cp_col in (("out", out_tx, "dst"), ("in", in_tx, "src")):
        if df.empty:
            continue
        g = df.groupby("txid").agg(ts=("ts", "min"), amount=("amount_btc", "sum"), n_cp=(cp_col, "nunique"),
                                   cp=(cp_col, "first"))
        g["direction"] = direction
        rows.append(g.reset_index())
    txs = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["txid", "ts", "amount", "n_cp", "cp", "direction"])
    key = txs.sort_values("amount", ascending=False).head(max_items)
    key_txs = [{"txid": r.txid, "ts": float(r.ts), "direction": r.direction, "btc": round(float(r.amount), 8),
                "counterparties": int(r.n_cp), "example_counterparty": r.cp} for r in key.itertuples()]

    ips, peers, trail = [], [], []
    if len(net) and (len(out_tx) or len(in_tx)):
        first = net.sort_values("ts", kind="stable").drop_duplicates("txid")
        first_idx = first.set_index("txid")

        def ip_note(txid):
            if txid not in first_idx.index:
                return None
            x = first_idx.loc[txid]
            return f"{x['src_ip']} [{x.get('src_country', 'XX')}, AS{int(x.get('src_asn', 0))}]"

        if len(out_tx):
            mine = first[first["txid"].isin(out_tx["txid"].unique())]
            if len(mine):
                cols = [c for c in ("src_country", "src_asn", "src_org") if c in mine.columns]
                g = mine.groupby("src_ip").agg(n_tx=("txid", "nunique"), first_seen=("ts", "min"), last_seen=("ts", "max"),
                                               **{c: (c, "first") for c in cols})
                for ip, r in g.sort_values("n_tx", ascending=False).head(max_items).iterrows():
                    ips.append({"ip": ip, "country": r.get("src_country", "XX"), "asn": int(r.get("src_asn", 0)),
                                "org": r.get("src_org", ""), "n_tx": int(r["n_tx"]),
                                "first_seen": float(r["first_seen"]), "last_seen": float(r["last_seen"])})
                all_orig = first[first["src_ip"].isin(g.index)]
                tx_sender = edges.drop_duplicates(["txid", "src"])[["txid", "src"]]
                m = all_orig.merge(tx_sender, on="txid")
                m = m[m["src"] != wallet]
                peers = sorted(({"wallet": w, "shared_ips": sorted(gg["src_ip"].unique())[:3]}
                                for w, gg in m.groupby("src")), key=lambda p: p["wallet"])[:12]
            amt = out_tx.groupby("txid")["amount_btc"].sum().sort_values(ascending=False)
            for txid, a in amt.items():
                note = ip_note(txid)
                if note:
                    trail.append(f"{wallet[:10]}… → tx {txid[:10]}… ({a:.4f} BTC) ← origin IP {note}")
                if len(trail) >= 3:
                    break
        if len(in_tx):
            inc = in_tx.groupby("txid").agg(amt=("amount_btc", "sum"), src=("src", "first")).sort_values("amt", ascending=False)
            n_in = 0
            for txid, r in inc.iterrows():
                note = ip_note(txid)
                trail.append(f"{r['src'][:10]}… → tx {txid[:10]}… ({r['amt']:.4f} BTC) → {wallet[:10]}…"
                             + (f"   [sender origin IP {note}]" if note else ""))
                n_in += 1
                if n_in >= 2:
                    break
    return {"key_transactions": key_txs, "origin_ips": ips, "shared_ip_peers": peers, "trail": trail}
