from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
import json


API_URL = "https://mempool.space/api/mempool/recent"

COLUMNS = [
    "txid",
    "detected_at",
    "fee",
    "vsize",
    "value",
    "source",
]


def fetch_recent_transactions() -> list[dict]:
    """Fetch recent mempool transactions from Mempool.space."""
    request = Request(
        API_URL,
        headers={"User-Agent": "Cryptonome-Mempool-Collector/1.0"},
    )

    with urlopen(request, timeout=20) as response:
        data = json.loads(response.read().decode("utf-8"))

    if not isinstance(data, list):
        raise ValueError("Unexpected API response format.")

    return data


def load_existing_txids(output_file: Path) -> set[str]:
    """Load previously collected TXIDs to avoid duplicate records."""
    if not output_file.exists():
        return set()

    existing = set()

    with output_file.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            txid = row.get("txid")
            if txid:
                existing.add(txid.strip())

    return existing


def save_transactions(
    transactions: list[dict],
    output_file: Path,
) -> int:
    """Save only newly detected transactions to CSV."""
    output_file.parent.mkdir(parents=True, exist_ok=True)

    existing_txids = load_existing_txids(output_file)

    new_transactions = []

    detected_at = datetime.now(timezone.utc).isoformat()

    for tx in transactions:
        txid = tx.get("txid")

        if not txid or txid in existing_txids:
            continue

        new_transactions.append(
            {
                "txid": txid,
                "detected_at": detected_at,
                "fee": tx.get("fee"),
                "vsize": tx.get("vsize"),
                "value": tx.get("value"),
                "source": "mempool.space",
            }
        )

        existing_txids.add(txid)

    file_exists = output_file.exists() and output_file.stat().st_size > 0

    with output_file.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)

        if not file_exists:
            writer.writeheader()

        writer.writerows(new_transactions)

    return len(new_transactions)


def collect_once(output_file: Path) -> int:
    """Perform one API collection cycle."""
    transactions = fetch_recent_transactions()

    count = save_transactions(transactions, output_file)

    print(f"API transactions received : {len(transactions)}")
    print(f"New transactions saved  : {count}")
    print(f"Output file            : {output_file.resolve()}")

    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect recent Bitcoin mempool transactions from Mempool.space."
    )

    parser.add_argument(
        "--out",
        default="data/api/mempool_observations.csv",
        help="Output CSV file.",
    )

    parser.add_argument(
        "--poll",
        action="store_true",
        help="Continuously poll the API.",
    )

    parser.add_argument(
        "--interval",
        type=int,
        default=30,
        help="Polling interval in seconds (default: 30).",
    )

    args = parser.parse_args()

    output_file = Path(args.out)

    if args.interval <= 0:
        parser.error("--interval must be greater than zero")

    if not args.poll:
        collect_once(output_file)
        return

    print("Continuous mempool collection started.")
    print("Press Ctrl+C to stop.")

    try:
        while True:
            try:
                collect_once(output_file)
            except Exception as exc:
                print(f"Collection error: {exc}")

            time.sleep(args.interval)

    except KeyboardInterrupt:
        print("\nCollection stopped.")


if __name__ == "__main__":
    main()
