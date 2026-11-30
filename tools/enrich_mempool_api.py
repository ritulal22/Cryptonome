
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import math
from pathlib import Path
from urllib.parse import quote

from fetch_btc import EsploraClient, FetchError

INPUT_DEFAULT = "data/api/mempool_observations.csv"
OUTPUT_DEFAULT = "data/api/enriched_transactions_v2.csv"


def fetch_transaction(client, txid):
    return client.get_json(f"/tx/{quote(txid, safe='')}")


def enrich_transaction(tx, detected_at):
    txid = tx.get("txid", "")
    vin = tx.get("vin", [])
    vout = tx.get("vout", [])
    status = tx.get("status", {}) or {}

    input_records = []
    output_records = []

    for item in vin:
        prevout = item.get("prevout") or {}
        input_records.append({
            "address": prevout.get("scriptpubkey_address"),
            "value_sat": prevout.get("value"),
        })

    for item in vout:
        output_records.append({
            "address": item.get("scriptpubkey_address"),
            "value_sat": item.get("value"),
        })

    input_values = [
        r["value_sat"] for r in input_records
        if isinstance(r["value_sat"], (int, float))
    ]
    output_values = [
        r["value_sat"] for r in output_records
        if isinstance(r["value_sat"], (int, float))
    ]

    total_input = sum(input_values)
    total_output = sum(output_values)

    # Esplora's transaction fee is authoritative.
    fee = tx.get("fee")

    # Esplora normally provides weight; virtual size = ceil(weight / 4).
    vsize = tx.get("vsize")
    if not isinstance(vsize, (int, float)) or vsize <= 0:
        weight = tx.get("weight")
        if isinstance(weight, (int, float)) and weight > 0:
            vsize = math.ceil(weight / 4)
        else:
            vsize = None

    fee_rate = (
        fee / vsize
        if isinstance(fee, (int, float))
        and isinstance(vsize, (int, float))
        and vsize > 0
        else None
    )

    return {
        "txid": txid,
        "detected_at": detected_at,
        "confirmed": status.get("confirmed", False),
        "block_height": status.get("block_height"),
        "block_time": status.get("block_time"),
        "input_count": len(vin),
        "output_count": len(vout),
        "total_input_sat": total_input,
        "total_output_sat": total_output,
        "fee_sat": fee,
        "vsize": vsize,
        "fee_rate_sat_vbyte": fee_rate,
        "input_records": json.dumps(input_records),
        "output_records": json.dumps(output_records),
    }


def load_existing_txids(path):
    if not path.exists():
        return set()

    with path.open("r", newline="", encoding="utf-8") as f:
        return {
            row["txid"]
            for row in csv.DictReader(f)
            if row.get("txid")
        }


def main():
    parser = argparse.ArgumentParser(
        description="Enrich mempool transactions using Esplora."
    )
    parser.add_argument("--input", default=INPUT_DEFAULT)
    parser.add_argument("--output", default=OUTPUT_DEFAULT)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--delay", type=float, default=0.4)

    args = parser.parse_args()

    input_file = Path(args.input)
    output_file = Path(args.output)

    if not input_file.exists():
        parser.error(f"Input file not found: {input_file}")
    if args.limit <= 0 or args.delay < 0:
        parser.error("Limit must be positive and delay cannot be negative.")

    with input_file.open("r", newline="", encoding="utf-8") as f:
        observations = list(csv.DictReader(f))

    existing = load_existing_txids(output_file)
    pending = []
    seen = set(existing)

    for row in observations:
        txid = row.get("txid", "").strip()
        if txid and txid not in seen:
            seen.add(txid)
            pending.append(row)

    pending = pending[:args.limit]

    if not pending:
        print("All transactions already enriched.")
        return 0

    output_file.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "txid", "detected_at", "confirmed",
        "block_height", "block_time",
        "input_count", "output_count",
        "total_input_sat", "total_output_sat",
        "fee_sat", "vsize", "fee_rate_sat_vbyte",
        "input_records", "output_records",
    ]

    success = failed = 0
    exists = output_file.exists() and output_file.stat().st_size > 0
    client = EsploraClient()

    with output_file.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()

        for row in pending:
            txid = row["txid"].strip()
            try:
                tx = fetch_transaction(client, txid)
                result = enrich_transaction(
                    tx, row.get("detected_at", "")
                )
                writer.writerow(result)
                f.flush()
                success += 1
                print(f"[OK] {txid}")

            except (FetchError, OSError, ValueError, KeyError) as exc:
                failed += 1
                print(f"[FAILED] {txid}: {exc}", file=sys.stderr)

            time.sleep(args.delay)

    print("\nEnrichment completed.")
    print(f"Processed : {len(pending)}")
    print(f"Success   : {success}")
    print(f"Failed    : {failed}")
    print(f"Output    : {output_file.resolve()}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
