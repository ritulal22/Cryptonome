"""Read supported local transaction and network file formats into raw records."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

LIST_KEYS = ["transactions", "txs", "records", "data", "items", "network", "observations",
             "packets", "connections", "rows", "result"]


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
    # Strip DTD declarations and discard custom entity references before parsing untrusted XML.
    text = re.sub(r"<!DOCTYPE\b.*?\]>", "", text, flags=re.I | re.S)
    text = re.sub(r"<!DOCTYPE[^>]*>", "", text, flags=re.I | re.S)
    text = re.sub(r"&(?!amp;|lt;|gt;|apos;|quot;)[A-Za-z_:][A-Za-z0-9_.:-]*;", "", text)

    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as exc:
        raise ValueError(f"Invalid XML in {path.name}: {exc}") from exc
    node = root
    for _ in range(4):
        kids = [c for c in node if isinstance(c.tag, str)]
        if not kids:
            return []
        if len(kids) > 1 and len({c.tag for c in kids}) == 1:
            return [o for o in (_xml_elem_to_obj(c) for c in kids) if isinstance(o, dict)]
        if len(kids) == 1 and len(kids[0]) > 0 and any(len(g) > 0 or g.attrib for g in kids[0]):
            node = kids[0]
            continue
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
        for key in LIST_KEYS:
            value = data.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        for value in data.values():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return value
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
