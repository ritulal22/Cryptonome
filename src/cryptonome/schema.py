"""Feature registry: one place defining every behavioural feature, its signal group and
the human-readable phrasing used in explanations."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    group: str           # blockchain | network | temporal | behavioral
    label: str
    phrase: str          # {v}=value  {m}=population median
    log: bool = False    # log1p-transform before scaling
    fmt: str = "{:.0f}"


GROUPS = ["blockchain", "network", "temporal", "behavioral"]

FEATURES: list[FeatureSpec] = [
    # ---- blockchain layer
    FeatureSpec("n_tx", "blockchain", "Transaction count",
                "Involved in {v} transactions (typical wallet: {m})", True),
    FeatureSpec("fan_out", "blockchain", "Fan-out",
                "Paid {v} distinct wallets (typical: {m}) - fan-out / distribution pattern", True),
    FeatureSpec("fan_in", "blockchain", "Fan-in",
                "Received from {v} distinct wallet(s) (typical: {m}) - collection pattern", True),
    FeatureSpec("total_sent_btc", "blockchain", "Total sent",
                "Sent {v} BTC in total (typical: {m} BTC)", True, "{:.3f}"),
    FeatureSpec("total_recv_btc", "blockchain", "Total received",
                "Received {v} BTC in total (typical: {m} BTC)", True, "{:.3f}"),
    FeatureSpec("max_amount_btc", "blockchain", "Largest transfer",
                "Largest single transfer {v} BTC (typical: {m} BTC)", True, "{:.3f}"),
    FeatureSpec("amount_cv", "blockchain", "Amount variability",
                "Transfer amounts vary unusually (CV {v}, typical {m})", False, "{:.2f}"),
    # ---- temporal
    FeatureSpec("tx_per_day", "temporal", "Transaction frequency",
                "Transacts {v} times per day (typical: {m})", True, "{:.2f}"),
    FeatureSpec("burst_1h", "temporal", "Peak burst (1h)",
                "Up to {v} transactions inside a single hour (typical: {m}) - burst activity", True),
    FeatureSpec("gap_cv", "temporal", "Timing irregularity",
                "Highly irregular timing between transactions (CV {v}, typical {m})", False, "{:.2f}"),
    FeatureSpec("fast_gap_ratio", "temporal", "Rapid-fire ratio",
                "{v} of consecutive transactions are <60s apart (typical: {m}) - automated cadence", False, "{:.0%}"),
    # ---- network layer
    FeatureSpec("n_ips", "network", "Distinct origin IPs",
                "Broadcast from {v} distinct IP addresses (typical: {m})", True),
    FeatureSpec("n_asns", "network", "Distinct ASNs",
                "Broadcast across {v} different ASNs (typical: {m})", True),
    FeatureSpec("n_countries", "network", "Distinct countries",
                "Broadcast from {v} different countries (typical: {m})", True),
    FeatureSpec("geo_hops", "network", "Geo-inconsistency",
                "{v} rapid country change(s) between consecutive transactions (typical: {m}) - impossible travel / proxy hopping", True),
    FeatureSpec("shared_ip_wallets", "network", "Shared-IP wallets",
                "Shares its origin IP with {v} other wallet(s) (typical: {m}) - likely single operator", True),
    FeatureSpec("odd_port_ratio", "network", "Non-standard ports",
                "{v} of observations use non-standard Bitcoin ports (typical: {m}) - proxy/Tor-like", False, "{:.0%}"),
    # ---- behavioural
    FeatureSpec("drift_rate", "behavioral", "Activity drift",
                "Transaction rate changed sharply vs. its own baseline (log-ratio {v}, typical {m})", False, "{:.2f}"),
    FeatureSpec("drift_amount", "behavioral", "Amount drift",
                "Transfer sizes changed sharply vs. its own baseline (log-ratio {v}, typical {m})", False, "{:.2f}"),
    FeatureSpec("passthrough", "behavioral", "Pass-through ratio",
                "Forwards almost everything it receives (pass-through {v}, typical {m}) - relay / layering", False, "{:.2f}"),
    FeatureSpec("round_amount_ratio", "behavioral", "Round amounts",
                "{v} of transfers are round-number amounts (typical: {m}) - structured payments", False, "{:.0%}"),
    FeatureSpec("reciprocity", "behavioral", "Circular flows",
                "{v} of counterparties are both paid and paid-by (typical: {m}) - circular flow", False, "{:.0%}"),
    FeatureSpec("pagerank_rel", "behavioral", "Graph centrality",
                "Unusually central in the money-flow graph ({v}x uniform, typical {m}x)", True, "{:.1f}"),
]

FEATURE_NAMES = [f.name for f in FEATURES]
FEATURE_BY_NAME = {f.name: f for f in FEATURES}
