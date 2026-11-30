"""P1 - Hour 2-6.  Understand a new dataset file and see exactly which aliases are missing.

    PYTHONPATH=src python tools/inspect_dataset.py data/real_tx.csv --kind tx
    PYTHONPATH=src python tools/inspect_dataset.py data/real_net.xml --kind net
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cryptonome import ingest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file"); ap.add_argument("--kind", choices=["tx", "net"], required=True)
    a = ap.parse_args()
    recs = ingest.read_records(a.file)
    print(f"{len(recs)} records read from {a.file}")
    if not recs:
        print("Nothing parsed - check the file type / XML structure."); return 1
    keys = {}
    for r in recs[:500]:
        for k in r:
            keys[str(k)] = keys.get(str(k), 0) + 1
    print("\nFields found (name: count in first 500 records):")
    for k, n in sorted(keys.items(), key=lambda x: -x[1]):
        print(f"  {k}: {n}")
    print("\nFirst record:\n" + json.dumps(recs[0], indent=2, default=str)[:900])
    aliases = ingest.TX_ALIASES if a.kind == "tx" else ingest.NET_ALIASES
    low = {k.lower() for k in keys}
    nested = a.kind == "tx" and bool(low & set(ingest.VIN_KEYS)) and bool(low & set(ingest.VOUT_KEYS))
    print("\nField mapping:")
    missing = []
    for canon, names in aliases.items():
        hit = next((n for n in names if n in low), None)
        print(f"  {canon:12s} -> {hit or 'MISSING'}")
        if hit is None:
            missing.append(canon)
    if nested:
        print("  (nested vin/vout format detected - address/value keys are matched inside each input/output)")
    df, rep = (ingest.parse_transactions if a.kind == "tx" else ingest.parse_network)(recs, a.file)
    print(f"\nParsed rows kept: {rep.rows_kept} of {rep.records_read} records; dropped: {rep.dropped or 'nothing'}")
    for w in rep.warnings:
        print("  warning:", w)
    required = {"tx": ["txid", "timestamp", "src", "dst"], "net": ["txid", "timestamp", "src_ip"]}[a.kind]
    need = [m for m in missing if m in required and not (a.kind == "tx" and nested)]
    if need:
        print("\nACTION: add your column names to the alias lists at the top of src/cryptonome/ingest.py, e.g.")
        for m in need:
            print(f'    "{m}": [..., "your_column_name"],')
        return 2
    print("\nOK - required fields are all mapped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
