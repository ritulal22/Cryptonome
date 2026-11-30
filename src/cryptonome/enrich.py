"""Offline GeoIP / ASN enrichment.

Backends (chosen automatically, all offline):
  1. MaxMind .mmdb (needs optional `geoip2`)      -> cfg.geoip_db = "GeoLite2-City.mmdb"
  2. CSV CIDR database (no dependencies)           -> columns: network,country,asn,org
"""
from __future__ import annotations

import bisect
import ipaddress
from pathlib import Path

import pandas as pd

UNKNOWN = {"country": "XX", "asn": 0, "org": "unknown"}
PRIVATE = {"country": "ZZ", "asn": 0, "org": "private/reserved"}


class GeoIPResolver:
    def __init__(self, path: str | Path | None = None, asn_path: str | Path | None = None,
                 *, synthetic: bool = False):
        self.source = "none"
        self.synthetic = synthetic
        self._mm = None
        self._mm_asn = None
        self._ranges = {4: [], 6: []}      # ver -> sorted list of (start, end, size, rec)
        self._starts = {4: [], 6: []}
        self._cache: dict[str, dict] = {}
        if path is not None:
            p = Path(path)
            if not p.exists():
                raise FileNotFoundError(f"GeoIP database not found: {p}")
            if p.suffix.lower() == ".mmdb":
                self._open_mmdb(p, Path(asn_path) if asn_path else None)
            else:
                self._load_csv(p)
            self.source = str(p)

    # ---------------------------------------------------------------- loading
    def _open_mmdb(self, path: Path, asn_path: Path | None):
        try:
            import geoip2.database
        except ImportError as e:
            raise RuntimeError("An .mmdb GeoIP database needs `pip install geoip2` "
                               "(or use a CSV CIDR database instead).") from e
        self._mm = geoip2.database.Reader(str(path))
        if asn_path:
            self._mm_asn = geoip2.database.Reader(str(asn_path))

    def _load_csv(self, path: Path):
        df = pd.read_csv(path, dtype={"network": str, "country": str, "org": str})
        need = {"network", "country", "asn", "org"}
        if not need.issubset(df.columns):
            raise ValueError(f"GeoIP CSV must have columns {sorted(need)}; got {list(df.columns)}")
        for net, cc, asn, org in df[["network", "country", "asn", "org"]].itertuples(index=False):
            n = ipaddress.ip_network(str(net).strip(), strict=False)
            rec = {"country": str(cc).strip().upper(), "asn": int(asn) if pd.notna(asn) else 0,
                   "org": "" if pd.isna(org) else str(org)}
            lo, hi = int(n.network_address), int(n.broadcast_address)
            self._ranges[n.version].append((lo, hi, hi - lo, rec))
        for v in (4, 6):
            self._ranges[v].sort(key=lambda r: (r[0], -r[2]))
            self._starts[v] = [r[0] for r in self._ranges[v]]

    # ---------------------------------------------------------------- lookup
    def lookup(self, ip: str) -> dict:
        if ip in self._cache:
            return self._cache[ip]
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            return dict(UNKNOWN)
        res = self._lookup(addr)
        self._cache[ip] = res
        return res

    def _lookup(self, addr) -> dict:
        if self._mm is not None:
            rec = dict(UNKNOWN)
            try:
                r = self._mm.city(str(addr)) if "City" in self._mm.metadata().database_type else self._mm.country(str(addr))
                rec["country"] = r.country.iso_code or "XX"
            except Exception:
                pass
            if self._mm_asn is not None:
                try:
                    a = self._mm_asn.asn(str(addr))
                    rec["asn"] = int(a.autonomous_system_number or 0)
                    rec["org"] = a.autonomous_system_organization or "unknown"
                except Exception:
                    pass
            if rec["country"] == "XX" and (addr.is_private or addr.is_reserved or addr.is_loopback):
                return dict(PRIVATE)
            return rec
        ranges, starts = self._ranges[addr.version], self._starts[addr.version]
        x = int(addr)
        i = bisect.bisect_right(starts, x) - 1
        best = None
        for j in range(i, max(i - 16, -1), -1):          # overlapping CIDRs: pick most specific
            lo, hi, size, rec = ranges[j]
            if lo <= x <= hi and (best is None or size < best[0]):
                best = (size, rec)
        if best:
            return dict(best[1])
        if addr.is_private or addr.is_reserved or addr.is_loopback or addr.is_link_local:
            return dict(PRIVATE)
        return dict(UNKNOWN)

    def close(self):
        for r in (self._mm, self._mm_asn):
            if r is not None:
                r.close()


def enrich_network(net: pd.DataFrame, resolver: GeoIPResolver) -> pd.DataFrame:
    """Add src_country / src_asn / src_org columns (origin side of every observation)."""
    out = net.copy()
    if out.empty:
        for c, d in (("src_country", "XX"), ("src_asn", 0), ("src_org", "unknown")):
            out[c] = d
        return out
    uniq = out["src_ip"].dropna().unique()
    table = {ip: resolver.lookup(ip) for ip in uniq}
    out["src_country"] = out["src_ip"].map(lambda i: table.get(i, UNKNOWN)["country"])
    out["src_asn"] = out["src_ip"].map(lambda i: table.get(i, UNKNOWN)["asn"]).astype(int)
    out["src_org"] = out["src_ip"].map(lambda i: table.get(i, UNKNOWN)["org"])
    return out
