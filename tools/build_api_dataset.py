import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cryptonome.config import Config
from cryptonome.ingest import parse_transactions
from cryptonome.features import compute_features
from cryptonome import graph


API_FILE = ROOT / "data/api/enriched_transactions_v2.csv"
OUT = ROOT / "data/processed"


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(API_FILE)
    records = []

    for _, row in df.iterrows():
        inputs = json.loads(row["input_records"])
        outputs = json.loads(row["output_records"])

        vin = [
            {"address": x["address"], "amount_sat": int(x["value_sat"])}
            for x in inputs
            if x.get("address") and int(x.get("value_sat") or 0) > 0
        ]

        vout = [
            {"address": x["address"], "amount_sat": int(x["value_sat"])}
            for x in outputs
            if x.get("address") and int(x.get("value_sat") or 0) > 0
        ]

        timestamp = row.get("block_time")
        if pd.isna(timestamp) or not timestamp:
            timestamp = row.get("detected_at")

        records.append({
            "txid": row["txid"],
            "ts": timestamp,
            "vin": vin,
            "vout": vout,
        })

    edges, report = parse_transactions(
        records, source=str(API_FILE)
    )

    if edges.empty:
        raise RuntimeError(
            "No usable transaction edges were produced."
        )

    net = pd.DataFrame(columns=[
        "txid", "ts", "src_ip", "dst_ip",
        "src_port", "dst_port"
    ])

    cfg = Config()
    features = compute_features(edges, net, cfg)
    G = graph.build_graph(edges, net)

    projection = graph.wallet_projection(G)

    wallet = (
        edges["src"].value_counts()
        .add(edges["dst"].value_counts(), fill_value=0)
        .idxmax()
    )

    sub = graph.ego_subgraph(
        G, str(wallet),
        radius=cfg.ego_radius,
        max_nodes=cfg.ego_max_nodes
    )

    payload = graph.graph_payload(
        G, sub, str(wallet), seed=cfg.seed
    )

    edges.to_csv(OUT / "bitcoin_edges.csv", index=False)
    features.to_csv(OUT / "wallet_features.csv")

    with open(OUT / "bitcoin_graph.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    metadata = {
        "source": str(API_FILE),
        "transactions_in_source": int(len(df)),
        "transactions_in_edges": int(edges["txid"].nunique()),
        "wallets": int(len(features)),
        "graph_nodes": int(G.number_of_nodes()),
        "graph_edges": int(G.number_of_edges()),
        "wallet_projection_nodes": int(projection.number_of_nodes()),
        "wallet_projection_edges": int(projection.number_of_edges()),
        "network_observations": 0,
        "network_signals": "disabled: no real IP observations supplied",
        "ingestion_report": {
            "records_read": report.records_read,
            "rows_kept": report.rows_kept,
            "dropped": report.dropped,
            "warnings": report.warnings,
        },
    }

    with open(OUT / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)

    print("INTEGRATION COMPLETE")
    print(json.dumps(metadata, indent=2, default=str))
    print(f"\nOutput directory: {OUT}")


if __name__ == "__main__":
    main()
