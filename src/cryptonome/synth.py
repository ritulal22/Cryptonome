"""Synthetic Bitcoin + network dataset generator with *planted* investigative patterns.

Used for development, demos and automated evaluation (the NTRO challenge dataset is not public).
Everything is synthetic: addresses are not on the real blockchain, IP blocks are arbitrary,
ASNs come from the private-use range (64512+), and the bundled GeoIP table is fictional.

Planted patterns (ground truth is written to truth.csv; the pipeline never reads it):
  fan_out      distributor wallet that splits large inbound funds to ~50 fresh wallets in batches
  collector    wallet that re-collects funds forwarded by the distributor's mules   (core)
  mule         fresh wallets that receive then forward quickly                      (not core)
  geo_hopper   wallet whose consecutive transactions originate from different countries within minutes
  burst_bot    dust-spraying bot: bursts of dozens of tiny transactions
  ring         wallets moving near-equal amounts in circles, all from one IP / one ASN / proxy ports
  drift        ordinary wallet that suddenly changes rate, size and origin country
Benign look-alikes (hard negatives): one exchange-like hub, wallets sharing a NAT IP, occasional VPN use.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

B58 = list("123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz")
BECH = list("qpzry9x8gf2tvdw0s3jn54khce6mua7l")
COUNTRIES = ["IN", "US", "DE", "GB", "RU", "CN", "BR", "NG", "SG", "NL", "AE", "FR"]
MONITORS = ["198.51.100.10", "198.51.100.11", "198.51.100.12"]      # TEST-NET-2
START = datetime(2026, 3, 1, tzinfo=timezone.utc)
CORE_PATTERNS = {"fan_out", "collector", "geo_hopper", "burst_bot", "ring", "drift"}


@dataclass
class SynthData:
    tx: pd.DataFrame
    net: pd.DataFrame
    truth: pd.DataFrame
    geoip: pd.DataFrame
    days: int


def geoip_table() -> pd.DataFrame:
    rows = []
    for c, cc in enumerate(COUNTRIES):
        for k in range(3):
            rows.append((f"{40 + c}.{10 + k}.0.0/16", cc, 64512 + c * 3 + k, f"SynthNet-{cc}-{k + 1}"))
    rows.append(("198.51.100.0/24", "ZZ", 64500, "Monitoring-Nodes"))
    return pd.DataFrame(rows, columns=["network", "country", "asn", "org"])


class _Gen:
    def __init__(self, seed: int, days: int):
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.days = days
        self.t0 = START.timestamp()
        self.used: set[str] = set()
        self.tx_rows: list[tuple] = []
        self.net_rows: list[tuple] = []
        self.truth: list[tuple] = []
        self._n = 0

    # ---- identifiers
    def addr(self) -> str:
        r = self.rng
        while True:
            if r.random() < 0.7:
                a = str(r.choice(["1", "3"])) + "".join(r.choice(B58, 33))
            else:
                a = "bc1q" + "".join(r.choice(BECH, 38))
            if a not in self.used:
                self.used.add(a)
                return a

    def ip(self, cc: str | None = None, asn_k: int | None = None) -> tuple[str, str]:
        r = self.rng
        cc = cc or str(r.choice(COUNTRIES))
        c = COUNTRIES.index(cc)
        k = int(r.integers(0, 3)) if asn_k is None else asn_k
        return f"{40 + c}.{10 + k}.{int(r.integers(0, 256))}.{int(r.integers(1, 255))}", cc

    def other_country(self, not_cc: str) -> str:
        return str(self.rng.choice([c for c in COUNTRIES if c != not_cc]))

    # ---- emit a transaction + its network observations
    def tx(self, t: float, src: str, outs: list[tuple[str, float]], ip: str | None, dport: int = 8333, relay: bool = True):
        self._n += 1
        txid = hashlib.sha256(f"{self.seed}:{self._n}".encode()).hexdigest()
        for dst, amt in outs:
            self.tx_rows.append((txid, t, src, dst, round(float(amt), 8)))
        if ip is None or self.rng.random() < 0.08:       # ~8% of transactions missed by the sensors
            return txid
        r = self.rng
        mon = str(r.choice(MONITORS))
        self.net_rows.append((txid, t + r.uniform(0.05, 2.5), ip, mon, int(r.integers(32768, 61000)), dport))
        if relay and r.random() < 0.2:                    # a later relay sighting from another node
            rip, _ = self.ip()
            self.net_rows.append((txid, t + r.uniform(3, 9), rip, mon, int(r.integers(32768, 61000)), 8333))
        return txid

    def label(self, wallet: str, label: int, pattern: str, incident: str = ""):
        self.truth.append((wallet, label, pattern, int(pattern in CORE_PATTERNS), incident))


def generate(seed: int = 7, n_wallets: int = 300, days: int = 30) -> SynthData:
    if days < 14 or n_wallets < 50:
        raise ValueError("generate needs days >= 14 and wallets >= 50 so the planted patterns fit.")
    g = _Gen(seed, days)
    r = g.rng
    span = days * 86400.0

    merchants = [g.addr() for _ in range(25)]
    exchange = g.addr()
    normals = [g.addr() for _ in range(n_wallets)]
    home = {w: str(r.choice(COUNTRIES)) for w in normals}
    ips = {}
    for w in normals:
        k = int(r.integers(0, 3))
        ips[w] = [g.ip(home[w], k)[0] for _ in range(int(r.integers(1, 3)))]
    # benign NAT sharing: 8 pairs of wallets behind the same address
    for i in range(0, 16, 2):
        ips[normals[i + 1]] = ips[normals[i]]
        home[normals[i + 1]] = home[normals[i]]
    zipf = 1.0 / np.arange(1, len(merchants) + 1)
    zipf /= zipf.sum()

    # ------------------------------------------------------------- normal behaviour
    for w in normals:
        rate = r.lognormal(np.log(0.38), 0.55)
        n = max(2, int(r.poisson(rate * days)))
        contacts = list(r.choice(normals, size=int(r.integers(2, 5)), replace=False))
        for t in np.sort(r.uniform(0, span, n)):
            u = r.random()
            if u < 0.45:
                dst = str(r.choice(contacts))
            elif u < 0.88:
                dst = str(r.choice(merchants, p=zipf))
            else:
                dst = exchange
            if dst == w:
                continue
            amt = max(0.0001, r.lognormal(np.log(0.02), 0.9))
            ip = ips[w][int(r.integers(0, len(ips[w])))]
            if r.random() < 0.03:                         # occasional VPN use
                ip, _ = g.ip()
            g.tx(g.t0 + t, w, [(dst, amt)], ip)
    # exchange-like hub: many withdrawals to normals (benign, hard negative)
    ex_ip, _ = g.ip("US", 0)
    for t in np.sort(r.uniform(0, span, 40)):
        g.tx(g.t0 + t, exchange, [(str(r.choice(normals)), max(0.001, r.lognormal(np.log(0.15), 0.7)))], ex_ip)
    g.label(exchange, 0, "benign_hub")

    # ------------------------------------------------------------- planted: distributor + collector + mules
    for inc in range(2):
        name = f"inc_dist_{inc + 1}"
        D, C = g.addr(), g.addr()
        d_ip, _ = g.ip("RU", 1)
        day = int(days * (0.3 + 0.37 * inc))
        t_in = g.t0 + day * 86400 + r.uniform(0, 3600)
        for s in range(3):                                # large inbound funds from fresh source wallets
            src = g.addr()
            sip, _ = g.ip()
            g.tx(t_in + s * 900, src, [(D, r.uniform(8, 15))], sip)
            g.label(src, 0, "source", name)
        t_out = t_in + 2 * 3600
        fresh = []
        for b in range(6):                                # batched multi-output transactions
            outs = []
            for _ in range(8):
                m = g.addr()
                fresh.append(m)
                outs.append((m, round(float(r.choice([0.25, 0.5, 0.75, 1.0])), 2)))
            g.tx(t_out + b * 600, D, outs, d_ip, dport=9050)
        for _ in range(4):
            m = g.addr()
            fresh.append(m)
            g.tx(t_out + 3700 + r.uniform(0, 900), D, [(m, 0.5)], d_ip, dport=9050)
        g.label(D, 1, "fan_out", name)
        recv = {}
        for row in g.tx_rows:
            if row[3] in fresh and row[2] == D:
                recv[row[3]] = recv.get(row[3], 0.0) + row[4]
        for m in fresh:
            g.label(m, 1, "mule", name)
            if r.random() < 0.4:                          # mule forwards to the collector
                mip, _ = g.ip()
                g.tx(t_out + 3600 * 3 + r.uniform(0, 20 * 3600), m, [(C, recv[m] * 0.985)], mip, dport=int(r.choice([9050, 1080])))
        g.label(C, 1, "collector", name)

    # ------------------------------------------------------------- planted: geo hoppers
    for k in range(3):
        W = g.addr()
        g.label(W, 1, "geo_hopper", f"inc_geo_{k + 1}")
        for _ in range(8):
            t = g.t0 + r.uniform(1, days - 1) * 86400
            ccs = list(r.choice(COUNTRIES, size=int(r.integers(3, 6)), replace=False))
            for cc in ccs:
                ip, _ = g.ip(str(cc))
                dst = str(r.choice(normals + merchants))
                g.tx(t, W, [(dst, r.uniform(0.05, 0.5))], ip)
                t += r.uniform(300, 1800)

    # ------------------------------------------------------------- planted: burst / dust bots
    pool = [g.addr() for _ in range(60)]
    for k in range(3):
        B = g.addr()
        b_ip, _ = g.ip()
        g.label(B, 1, "burst_bot", f"inc_bot_{k + 1}")
        for _ in range(3):
            t = g.t0 + r.uniform(1, days - 1) * 86400
            for _ in range(int(r.integers(25, 41))):
                g.tx(t, B, [(str(r.choice(pool)), r.uniform(0.0003, 0.002))], b_ip, dport=8080)
                t += r.uniform(1, 20)

    # ------------------------------------------------------------- planted: circular rings on one IP
    for k, size in enumerate((8, 6)):
        ring = [g.addr() for _ in range(size)]
        r_ip, _ = g.ip("NG", 2)
        base = r.uniform(1.2, 3.0)
        for w in ring:
            g.label(w, 1, "ring", f"inc_ring_{k + 1}")
        for lap in range(8):
            t = g.t0 + r.uniform(3, days - 3) * 86400
            amt = base
            for i in range(size):
                a, b = ring[i], ring[(i + 1) % size]
                g.tx(t, a, [(b, amt)], r_ip, dport=1080)
                amt *= 0.999
                t += r.uniform(120, 1800)
                if r.random() < 0.3:                      # back-flow -> reciprocity
                    g.tx(t, b, [(a, amt * 0.2)], r_ip, dport=1080)
                    t += r.uniform(60, 600)

    # ------------------------------------------------------------- planted: behavioural drift
    for k in range(3):
        W = g.addr()
        home_cc = str(r.choice(COUNTRIES))
        ip0, _ = g.ip(home_cc)
        new_cc = g.other_country(home_cc)
        ip1, _ = g.ip(new_cc)
        g.label(W, 1, "drift", f"inc_drift_{k + 1}")
        contacts = list(r.choice(normals, size=3, replace=False))
        for t in np.sort(r.uniform(0, 0.7 * span, 10)):
            g.tx(g.t0 + t, W, [(str(r.choice(contacts)), r.lognormal(np.log(0.02), 0.4))], ip0)
        for t in np.sort(r.uniform(0.71 * span, span, 45)):
            g.tx(g.t0 + t, W, [(str(r.choice(normals + merchants)), r.uniform(0.5, 2.0))], ip1)

    # ------------------------------------------------------------- assemble frames
    tx = pd.DataFrame(g.tx_rows, columns=["txid", "ts", "src", "dst", "amount_btc"])
    tx["timestamp"] = pd.to_datetime(tx["ts"], unit="s", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    tx = tx.sort_values("ts", kind="stable").reset_index(drop=True)[["txid", "timestamp", "src", "dst", "amount_btc"]]
    net = pd.DataFrame(g.net_rows, columns=["txid", "ts", "src_ip", "dst_ip", "src_port", "dst_port"])
    net["timestamp"] = pd.to_datetime(net["ts"], unit="s", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    net = net.sort_values("ts", kind="stable").reset_index(drop=True)[["txid", "timestamp", "src_ip", "dst_ip", "src_port", "dst_port"]]
    truth = pd.DataFrame(g.truth, columns=["wallet", "label", "pattern", "core", "incident"])
    return SynthData(tx=tx, net=net, truth=truth, geoip=geoip_table(), days=days)


# ----------------------------------------------------------------------------- writers
def _tx_to_nested(tx: pd.DataFrame) -> list[dict]:
    out = []
    for txid, g in tx.groupby("txid", sort=False):
        ins = g.groupby("src")["amount_btc"].sum()
        outs = g.groupby("dst")["amount_btc"].sum()
        out.append({"txid": txid, "time": g["timestamp"].iloc[0],
                    "vin": [{"address": a, "value": round(float(v), 8)} for a, v in ins.items()],
                    "vout": [{"address": a, "value": round(float(v), 8)} for a, v in outs.items()]})
    return out


def write_dataset(data: SynthData, out_dir: str | Path, extra_formats: bool = True) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "transactions": out / "transactions.csv",
        "network": out / "network.csv",
        "truth": out / "ground_truth.csv",
        "geoip": out / "geoip_synthetic.csv",
    }
    data.tx.to_csv(paths["transactions"], index=False)
    data.net.to_csv(paths["network"], index=False)
    data.truth.to_csv(paths["truth"], index=False)
    data.geoip.to_csv(paths["geoip"], index=False)
    if extra_formats:
        # same data in other shapes, to demonstrate / test multi-format ingestion
        paths["transactions_json"] = out / "transactions.json"
        paths["network_xml"] = out / "network.xml"
        paths["transactions_json"].write_text(json.dumps({"transactions": _tx_to_nested(data.tx)}))
        from xml.sax.saxutils import quoteattr
        lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<observations>"]
        for row in data.net.itertuples(index=False):
            lines.append(f"  <observation txid={quoteattr(row.txid)} timestamp={quoteattr(row.timestamp)}>"
                         f"<src_ip>{row.src_ip}</src_ip><dst_ip>{row.dst_ip}</dst_ip>"
                         f"<src_port>{row.src_port}</src_port><dst_port>{row.dst_port}</dst_port></observation>")
        lines.append("</observations>")
        paths["network_xml"].write_text("\n".join(lines))
    return paths
