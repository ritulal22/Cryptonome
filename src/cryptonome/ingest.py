"""Multi-format ingestion (CSV / TSV / JSON / JSON-lines / XML) and schema normalisation.

Transactions are normalised into a flat *edge table*:
    txid, ts (epoch seconds, UTC), src, dst, amount_btc
Multi-input / multi-output transactions ({"vin": [...], "vout": [...]}) are expanded by
allocating every output proportionally to the share each input contributed.

Network observations are normalised to:
    txid, ts, src_ip, dst_ip, src_port, dst_port

Nothing is ever fetched from the internet. XML is parsed with entity resolution and network
access disabled (protects against XXE / billion-laughs in untrusted files).
"""
from __future__ import annotations

import csv
import ipaddress
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

TX_COLUMNS = ["txid", "ts", "src", "dst", "amount_btc"]
NET_COLUMNS = ["txid", "ts", "src_ip", "dst_ip", "src_port", "dst_port"]

TX_ALIASES = {
    "txid": ["txid", "tx_id", "tx_hash", "hash", "transaction_id", "transaction_hash", "txhash"],
    "timestamp": ["timestamp", "time", "datetime", "date", "block_time", "blocktime", "tx_time", "ts",
                  "first_seen", "detected_at"],
    "src": ["src", "source", "from", "from_address", "sender", "sender_address", "input_address",
            "src_address", "src_wallet", "address_from"],
    "dst": ["dst", "destination", "to", "to_address", "receiver", "receiver_address", "recipient",
            "output_address", "dst_address", "dst_wallet", "address_to"],
    "amount_btc": ["amount_btc", "amount", "value_btc", "btc", "value", "btc_amount"],
    "amount_sat": ["amount_sat", "value_sat", "satoshi", "satoshis", "sat"],
}
NET_ALIASES = {
    "txid": ["txid", "tx_id", "tx_hash", "hash", "transaction_id", "transaction_hash"],
    "timestamp": ["timestamp", "observed_at", "time", "datetime", "first_seen", "ts", "seen_at", "date"],
    "src_ip": ["src_ip", "source_ip", "ip", "from_ip", "peer_ip", "client_ip", "origin_ip", "src"],
    "dst_ip": ["dst_ip", "destination_ip", "to_ip", "server_ip", "node_ip", "dst"],
    "src_port": ["src_port", "source_port", "sport", "from_port"],
    "dst_port": ["dst_port", "destination_port", "dport", "to_port", "port"],
}
VIN_KEYS = ["inputs", "vin", "input", "senders", "input_records", "input_addresses"]
VOUT_KEYS = ["outputs", "vout", "output", "receivers", "recipients", "output_records", "output_addresses"]
LIST_KEYS = ["transactions", "txs", "records", "data", "items", "network", "observations",
             "packets", "connections", "rows", "result"]

_B58 = re.compile(r"^[13][a-km-zA-HJ-NP-Z1-9]{25,34}$")
_BECH = re.compile(r"^(bc1|tb1)[02-9ac-hj-np-z]{11,71}$", re.I)
_TXID = re.compile(r"^[0-9a-f]{64}$", re.I)


@dataclass
class IngestReport:
    source: str = ""
    kind: str = ""
    records_read: int = 0
    rows_kept: int = 0
    dropped: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def drop(self, reason: str, n: int = 1) -> None:
        if n:
            self.dropped[reason] = self.dropped.get(reason, 0) + int(n)

    def to_dict(self) -> dict:
        return dict(source=self.source, kind=self.kind, records_read=self.records_read,
                    rows_kept=self.rows_kept, dropped=self.dropped, warnings=self.warnings)


# ----------------------------------------------------------------------------- readers
def _xml_elem_to_obj(el):
    """Element -> dict (attributes + children; repeated tags become lists) or plain text."""
    children = [c for c in el if isinstance(c.tag, str)]
    def local_name(tag):
        return tag.rsplit("}", 1)[-1].rsplit(":", 1)[-1]
    if not children and not el.attrib:
        return (el.text or "").strip()
    obj: dict = {local_name(str(k)): v for k, v in el.attrib.items()}
    multi: set = set()
    for ch in children:
        val = _xml_elem_to_obj(ch)
        key = local_name(ch.tag)
        if key in multi:
            obj[key].append(val)
        elif key in obj:
            obj[key] = [obj[key], val]
            multi.add(key)
        else:
            obj[key] = val
    text = (el.text or "").strip()
    if text and not children:
        obj["_text"] = text
    return obj


def _read_xml(path: Path) -> list[dict]:
    from xml.etree import ElementTree

    raw = path.read_bytes()
    text = raw.decode("utf-8-sig")
    # Strip DTD declarations before parsing and discard custom entity references.
    # This prevents XXE and entity expansion while preserving ordinary XML elements.
    text = re.sub(r"<!DOCTYPE\b.*?\]>", "", text, flags=re.I | re.S)
    text = re.sub(r"<!DOCTYPE[^>]*>", "", text, flags=re.I | re.S)
    text = re.sub(r"&(?!amp;|lt;|gt;|apos;|quot;)[A-Za-z_:][A-Za-z0-9_.:-]*;", "", text)

    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as exc:
        raise ValueError(f"Invalid XML in {path.name}: {exc}") from exc
    node = root
    # descend until we find a parent whose children are repeated records
    for _ in range(4):
        kids = [c for c in node if isinstance(c.tag, str)]
        if not kids:
            return []
        if len(kids) > 1 and len({c.tag for c in kids}) == 1:
            return [o for o in (_xml_elem_to_obj(c) for c in kids) if isinstance(o, dict)]
        if len(kids) == 1 and len(kids[0]) > 0 and any(len(g) > 0 or g.attrib for g in kids[0]):
            node = kids[0]
            continue
        # single record or heterogeneous children: treat each child as a record
        return [o for o in (_xml_elem_to_obj(c) for c in kids) if isinstance(o, dict)] or [_xml_elem_to_obj(node)]
    return []


def _read_json(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() in (".jsonl", ".ndjson"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return [d for d in data if isinstance(d, dict)]
    if isinstance(data, dict):
        for k in LIST_KEYS:
            v = data.get(k)
            if isinstance(v, list):
                return [d for d in v if isinstance(d, dict)]
        for v in data.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return v
        return [data]
    return []


def read_records(path: str | Path) -> list[dict]:
    """Read any supported file into a list of raw dict records."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    ext = p.suffix.lower()
    if ext in (".csv", ".tsv", ".txt"):
        delim = "\t" if ext == ".tsv" else None
        with p.open(newline="", encoding="utf-8-sig") as fh:
            sample = fh.read(4096)
            fh.seek(0)
            if delim is None:
                try:
                    delim = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
                except csv.Error:
                    delim = ","
            return list(csv.DictReader(fh, delimiter=delim))
    if ext in (".json", ".jsonl", ".ndjson"):
        return _read_json(p)
    if ext == ".xml":
        return _read_xml(p)
    raise ValueError(f"Unsupported file type: {ext} ({p.name}). Use CSV, JSON, JSONL or XML.")


# ----------------------------------------------------------------------------- helpers
def _lower_keys(rec: dict) -> dict:
    return {str(k).strip().lower(): v for k, v in rec.items() if k is not None}


def _pick(rec: dict, names: list[str]):
    for n in names:
        if n in rec and rec[n] not in (None, ""):
            v = rec[n]
            if isinstance(v, dict) and "_text" in v:      # XML element with attributes + text
                v = v["_text"]
            return v
    return None


def _unwrap(v):
    """<inputs><input/><input/></inputs> -> the inner list; {'input': [...]} -> [...]"""
    if isinstance(v, dict) and len(v) == 1:
        inner = next(iter(v.values()))
        if isinstance(inner, (list, dict)):
            return inner
    return v


def _as_list(v):
    if v is None or v == "":
        return []
    return v if isinstance(v, list) else [v]


def _record_collection(record: dict, keys: list[str], rep: IngestReport, label: str):
    for key in keys:
        if key not in record or record[key] is None or record[key] == "":
            continue
        value = record[key]
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                rep.drop(f"invalid JSON in {label}")
                return None
        if isinstance(value, (list, dict)):
            return _unwrap(value)
        rep.drop(f"invalid {label} structure")
        return None
    return None


def _outer_amount(record: dict, sat_names: list[str], btc_names: list[str]) -> float:
    sat = _num(_pick(record, sat_names))
    if not np.isnan(sat):
        return sat / 1e8
    return _num(_pick(record, btc_names))


def _num(v):
    try:
        if v is None or v == "":
            return np.nan
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def parse_time(values) -> np.ndarray:
    """Vectorised timestamp parser -> epoch seconds (float, UTC, NaN if unparseable).
    Accepts ISO-8601 strings, epoch seconds, epoch milliseconds."""
    s = pd.Series(list(values), dtype="object")
    num = pd.to_numeric(s, errors="coerce")
    out = np.full(len(s), np.nan, dtype=float)
    is_num = num.notna().to_numpy()
    if is_num.any():
        n = num[is_num].to_numpy(float)
        n = np.where(np.abs(n) >= 1e11, n / 1000.0, n)      # ms -> s
        out[is_num] = n
    if (~is_num).any():
        strs = s[~is_num].astype(str)
        dt = pd.to_datetime(strs, utc=True, errors="coerce", format="mixed")
        epoch = pd.Timestamp("1970-01-01", tz="UTC")
        out[~is_num] = (dt - epoch).dt.total_seconds().to_numpy(float)
    return out


def looks_like_btc_address(a: str) -> bool:
    return bool(_B58.match(a) or _BECH.match(a))


def _valid_ip(v) -> str | None:
    try:
        return str(ipaddress.ip_address(str(v).strip()))
    except ValueError:
        return None


def _port(v):
    n = _num(v)
    return int(n) if (not np.isnan(n) and 0 <= n <= 65535) else np.nan


# ----------------------------------------------------------------------------- transactions
def _expand_tx(rec: dict, rep: IngestReport):
    """Yield (txid, ts_raw, src, dst, btc) rows for one raw record."""
    r = _lower_keys(rec)
    txid = _pick(r, TX_ALIASES["txid"])
    ts = _pick(r, TX_ALIASES["timestamp"])
    vin = _record_collection(r, VIN_KEYS, rep, "transaction inputs")
    vout = _record_collection(r, VOUT_KEYS, rep, "transaction outputs")

    def amt_of(d: dict):
        d = _lower_keys(d) if isinstance(d, dict) else {}
        sat = _num(_pick(d, TX_ALIASES["amount_sat"]))
        if not np.isnan(sat):
            return sat / 1e8
        return _num(_pick(d, TX_ALIASES["amount_btc"]))

    def addr_of(d, kind: str):
        if isinstance(d, str):
            return d.strip() or None
        d = _lower_keys(d) if isinstance(d, dict) else {}
        a = _pick(d, ["address", "addr", "wallet", kind] + TX_ALIASES[kind])
        if isinstance(a, list):
            a = a[0] if a else None
        return str(a).strip() if a else None

    if vin is not None and vout is not None:
        ins = [(addr_of(i, "src"), amt_of(i)) for i in _as_list(vin) if isinstance(i, (dict, str))]
        outs = [(addr_of(o, "dst"), amt_of(o)) for o in _as_list(vout) if isinstance(o, (dict, str))]
        ins = [(a, v) for a, v in ins if a]
        outs = [(a, v) for a, v in outs if a]
        if not ins or not outs:
            rep.drop("tx without usable inputs/outputs")
            return
        input_total = _outer_amount(r, ["total_input_sat", "input_total_sat"],
                                    ["total_input_btc", "input_total_btc"])
        output_total = _outer_amount(r, ["total_output_sat", "output_total_sat"],
                                     ["total_output_btc", "output_total_btc"])
        if all(np.isnan(v) for _, v in ins):
            if not np.isnan(input_total) and input_total > 0:
                ins = [(a, input_total / len(ins)) for a, _ in ins]
            else:
                ins = [(a, 1.0) for a, _ in ins]
            warning = "Input values missing per address; equal input shares were estimated."
            if warning not in rep.warnings:
                rep.warnings.append(warning)
        elif any(np.isnan(v) for _, v in ins):
            rep.drop("transaction with partial input values")
            return
        if all(np.isnan(v) for _, v in outs):
            if not np.isnan(output_total) and output_total > 0:
                outs = [(a, output_total / len(outs)) for a, _ in outs]
                warning = "Output values missing per address; equal output shares were estimated."
                if warning not in rep.warnings:
                    rep.warnings.append(warning)
            else:
                rep.drop("transaction with unavailable output values")
                return
        elif any(np.isnan(v) for _, v in outs):
            rep.drop("transaction with partial output values")
            return
        tot_in = sum(v for _, v in ins if not np.isnan(v))
        for oa, ov in outs:
            if np.isnan(ov) or ov <= 0:
                rep.drop("output without positive amount")
                continue
            for ia, iv in ins:
                share = (iv / tot_in) if tot_in > 0 and not np.isnan(iv) else 1.0 / len(ins)
                yield txid, ts, ia, oa, ov * share
        return

    src = _pick(r, TX_ALIASES["src"])
    dst = _pick(r, TX_ALIASES["dst"])
    sat = _num(_pick(r, TX_ALIASES["amount_sat"]))
    btc = sat / 1e8 if not np.isnan(sat) else _num(_pick(r, TX_ALIASES["amount_btc"]))
    yield txid, ts, (str(src).strip() if src else None), (str(dst).strip() if dst else None), btc


def parse_transactions(records: list[dict], source: str = "") -> tuple[pd.DataFrame, IngestReport]:
    rep = IngestReport(source=source, kind="transactions", records_read=len(records))
    rows = []
    for rec in records:
        if not isinstance(rec, dict):
            rep.drop("non-object record")
            continue
        for txid, ts, s, d, v in _expand_tx(rec, rep):
            rows.append((txid, ts, s, d, v))
    if not rows:
        rep.warnings.append("No transaction rows could be parsed - check column names.")
        return pd.DataFrame(columns=TX_COLUMNS), rep
    df = pd.DataFrame(rows, columns=["txid", "ts_raw", "src", "dst", "amount_btc"])
    df["ts"] = parse_time(df["ts_raw"])
    n0 = len(df)
    for column in ("txid", "src", "dst"):
        df[column] = df[column].map(lambda value: "" if pd.isna(value) else str(value).strip())
    df["txid"] = df["txid"].str.lower()
    bad = df["txid"].eq("") | df["src"].eq("") | df["dst"].eq("")
    rep.drop("missing txid / address", int(bad.sum()))
    df = df[~bad]
    bad = df["ts"].isna()
    rep.drop("unparseable timestamp", int(bad.sum()))
    df = df[~bad]
    bad = ~(df["amount_btc"] > 0)
    rep.drop("missing or non-positive amount", int(bad.sum()))
    df = df[~bad]
    bad = df["src"] == df["dst"]
    rep.drop("self-transfer (change output)", int(bad.sum()))
    df = df[~bad]
    before = len(df)
    df = df.drop_duplicates(["txid", "src", "dst", "amount_btc"])
    rep.drop("duplicate row", before - len(df))
    df = df[TX_COLUMNS].sort_values(["ts", "txid"], kind="stable").reset_index(drop=True)
    df["amount_btc"] = df["amount_btc"].astype(float)
    invalid_txids = df.loc[~df["txid"].str.fullmatch(_TXID), "txid"].nunique()
    if invalid_txids:
        rep.warnings.append(
            f"{invalid_txids} unique transaction ID(s) are not 64-character hexadecimal Bitcoin TXIDs "
            "(retained for synthetic/placeholder datasets; verify before real-world use)."
        )
    addrs = pd.unique(pd.concat([df["src"], df["dst"]]))
    n_bad = sum(1 for a in addrs if not looks_like_btc_address(a))
    if n_bad:
        rep.warnings.append(f"{n_bad} of {len(addrs)} addresses do not look like Bitcoin addresses "
                            "(accepted anyway - fine for synthetic datasets).")
    rep.rows_kept = len(df)
    if n0 and not len(df):
        rep.warnings.append("All rows were dropped during validation.")
    return df, rep


# ----------------------------------------------------------------------------- network
def parse_network(records: list[dict], source: str = "") -> tuple[pd.DataFrame, IngestReport]:
    rep = IngestReport(source=source, kind="network", records_read=len(records))
    rows = []
    for rec in records:
        if not isinstance(rec, dict):
            rep.drop("non-object record")
            continue
        r = _lower_keys(rec)
        rows.append((_pick(r, NET_ALIASES["txid"]), _pick(r, NET_ALIASES["timestamp"]),
                     _pick(r, NET_ALIASES["src_ip"]), _pick(r, NET_ALIASES["dst_ip"]),
                     _pick(r, NET_ALIASES["src_port"]), _pick(r, NET_ALIASES["dst_port"])))
    if not rows:
        rep.warnings.append("No network rows could be parsed - check column names.")
        return pd.DataFrame(columns=NET_COLUMNS), rep
    df = pd.DataFrame(rows, columns=["txid", "ts_raw", "src_ip", "dst_ip", "src_port", "dst_port"])
    df["ts"] = parse_time(df["ts_raw"])
    df["src_ip"] = df["src_ip"].map(_valid_ip)
    df["dst_ip"] = df["dst_ip"].map(_valid_ip)
    df["txid"] = df["txid"].map(lambda value: "" if pd.isna(value) else str(value).strip().lower())
    bad = df["txid"].eq("") | df["src_ip"].isna()
    rep.drop("missing txid / invalid source IP", int(bad.sum()))
    df = df[~bad]
    bad = df["ts"].isna()
    rep.drop("unparseable timestamp", int(bad.sum()))
    df = df[~bad]
    df["src_port"] = df["src_port"].map(_port)
    df["dst_port"] = df["dst_port"].map(_port)
    df = df[NET_COLUMNS]
    before = len(df)
    df = df.drop_duplicates(NET_COLUMNS)
    rep.drop("duplicate row", before - len(df))
    df = df[NET_COLUMNS].sort_values("ts", kind="stable").reset_index(drop=True)
    invalid_txids = df.loc[~df["txid"].str.fullmatch(_TXID), "txid"].nunique()
    if invalid_txids:
        rep.warnings.append(
            f"{invalid_txids} unique network transaction ID(s) are not 64-character hexadecimal Bitcoin TXIDs "
            "(retained for synthetic/placeholder datasets; verify before real-world use)."
        )
    rep.rows_kept = len(df)
    return df, rep


# ----------------------------------------------------------------------------- convenience
def load_transactions(path) -> tuple[pd.DataFrame, IngestReport]:
    return parse_transactions(read_records(path), source=str(path))


def load_network(path) -> tuple[pd.DataFrame, IngestReport]:
    return parse_network(read_records(path), source=str(path))


def load_many(paths, loader):
    """Load and concatenate several files of the same kind (mixed formats allowed)."""
    frames, reports = [], []
    for p in ([paths] if isinstance(paths, (str, Path)) else list(paths)):
        df, rep = loader(p)
        frames.append(df)
        reports.append(rep)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not df.empty:
        key = ["txid", "src", "dst", "amount_btc"] if "amount_btc" in df else NET_COLUMNS
        before = len(df)
        df = df.drop_duplicates(key, keep="first").reset_index(drop=True)
        if before > len(df) and reports:
            reports[0].drop("duplicate row across input files", before - len(df))
    return df, reports
