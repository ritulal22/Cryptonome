"""Join operator-supplied Bitcoin node observations with Esplora transaction data.

This tool does not connect to Bitcoin peers. The input observations must come from a node
or sensor the operator controls. A peer IP is a relay observation, not proof of a sender.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cryptonome import ingest  # noqa: E402
from tools.fetch_btc import (  # noqa: E402
    DEFAULT_BASE_URL,
    EsploraClient,
    FetchError,
    NotFoundError,
    _normalise_transaction,
)


def collect_node_capture(
    network_log: str | Path,
    out_dir: str | Path,
    *,
    client: EsploraClient,
    max_tx: int = 1500,
) -> dict:
    if max_tx <= 0:
        raise ValueError("max-tx must be positive")

    log_path = Path(network_log)
    records = ingest.read_records(log_path)
    network, network_report = ingest.parse_network(records, source=str(log_path))
    if network.empty:
        raise ValueError("The capture contains no valid network observations.")

    first_seen = network.groupby("txid", sort=False)["ts"].min().sort_values(kind="stable")
    txids = list(first_seen.index[:max_tx])
    transactions = []
    not_found = 0
    unusable = 0
    unconfirmed = 0

    for txid in txids:
        path = f"/tx/{quote(str(txid), safe='')}"
        try:
            raw_tx = client.get_json(path)
        except NotFoundError:
            not_found += 1
            continue
        if not isinstance(raw_tx, dict):
            raise FetchError(f"Esplora returned a non-object transaction for {txid}")
        status = raw_tx.get("status") or {}
        if not isinstance(status, dict):
            raise FetchError(f"Esplora returned an invalid status object for {txid}")

        confirmed = status.get("confirmed") is True
        block_time = status.get("block_time") if confirmed else None
        if block_time is None:
            timestamp = int(first_seen[txid])
            time_source = "first_seen"
        else:
            try:
                timestamp = int(block_time)
            except (TypeError, ValueError, OverflowError) as exc:
                raise FetchError(f"Esplora returned an invalid block time for {txid}") from exc
            time_source = "block_time"

        normalized_input = dict(raw_tx)
        normalized_input["status"] = {}
        normalized_input["time"] = timestamp
        transaction = _normalise_transaction(normalized_input)
        if transaction is None:
            unusable += 1
            continue
        transaction["confirmed"] = confirmed
        transaction["time_source"] = time_source
        transactions.append(transaction)
        if not confirmed:
            unconfirmed += 1

    if not transactions:
        raise FetchError(
            "No usable transactions were returned; no output files were written "
            f"(not found: {not_found}, unusable: {unusable})."
        )

    matched_ids = {tx["txid"] for tx in transactions}
    matched_network = network[network["txid"].isin(matched_ids)].copy()
    if set(matched_network["txid"]) != matched_ids:
        raise RuntimeError("Internal join error: transaction and network TXID sets differ.")

    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tx_path = output_dir / "transactions.json"
    network_path = output_dir / "network.csv"
    info_path = output_dir / "collection_info.json"
    tx_path.write_text(
        json.dumps({"transactions": transactions}, indent=2) + "\n",
        encoding="utf-8",
    )
    matched_network.loc[:, ["txid", "ts", "src_ip", "dst_ip", "src_port", "dst_port"]].rename(
        columns={"ts": "timestamp"}
    ).to_csv(network_path, index=False)

    info = {
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "network_capture": log_path.name,
        "network_capture_source": "operator-supplied node observations",
        "api_base_url": client.base_url,
        "max_tx": max_tx,
        "transaction_ids_requested": len(txids),
        "transactions_written": len(transactions),
        "network_observations_written": len(matched_network),
        "transactions_not_found": not_found,
        "transactions_without_usable_addresses": unusable,
        "unconfirmed_transactions": unconfirmed,
        "network_ingestion": network_report.to_dict(),
        "timestamp_policy": (
            "Confirmed transactions use Esplora block_time. Unconfirmed transactions "
            "use the earliest timestamp in the supplied capture."
        ),
        "peer_ip_caveat": (
            "src_ip is the peer observed by the operator's own node. It may be a relay "
            "and is not evidence that the peer originated, owns, or controls a wallet."
        ),
    }
    info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network-log", required=True, help="CSV/JSON/JSONL/XML observations from your own node")
    parser.add_argument("--out-dir", required=True, help="directory for joined transaction and network files")
    parser.add_argument("--max-tx", type=int, default=1500, help="maximum unique TXIDs to enrich")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Esplora API base URL")
    parser.add_argument("--timeout", type=float, default=20.0, help="request timeout in seconds")
    parser.add_argument("--retries", type=int, default=3, help="retries for transient failures")
    parser.add_argument("--interval", type=float, default=0.4, help="minimum seconds between requests")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        client = EsploraClient(
            args.base_url,
            timeout=args.timeout,
            retries=args.retries,
            interval=args.interval,
        )
        info = collect_node_capture(args.network_log, args.out_dir, client=client, max_tx=args.max_tx)
    except (FetchError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(
        f"Saved {info['transactions_written']:,} joined transactions and "
        f"{info['network_observations_written']:,} observations to {args.out_dir}"
    )
    if info["transactions_not_found"] or info["transactions_without_usable_addresses"]:
        print(
            f"Skipped {info['transactions_not_found']} unknown and "
            f"{info['transactions_without_usable_addresses']} unusable transactions."
        )
    print("Peer IPs are relay observations, not sender attribution.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
