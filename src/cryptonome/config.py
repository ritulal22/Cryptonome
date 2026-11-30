"""Central configuration. Every tunable lives here; override with a YAML file."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, asdict
from pathlib import Path


@dataclass
class Config:
    seed: int = 42

    # --- ingestion / enrichment
    geoip_db: str | None = None          # CSV or MaxMind .mmdb; None disables GeoIP enrichment
    geoip_asn_db: str | None = None      # optional MaxMind ASN .mmdb
    standard_ports: tuple = (8333, 18333, 18444, 38333)

    # --- features
    burst_window_s: int = 3600           # window for burst detection
    geo_hop_window_s: int = 3600         # "impossible travel" window
    drift_split: float = 0.7             # baseline = first 70% of observation window
    min_tx_for_scoring: int = 2          # wallets with fewer tx are listed but not scored

    # --- models
    iforest_estimators: int = 300
    ae_backend: str = "sklearn"          # sklearn | torch | none
    ae_epochs: int = 400
    weight_iforest: float = 0.6
    weight_ae: float = 0.4

    # --- multi-signal fusion & alerting
    fusion_weight: float = 0.3           # risk = (1-w)*ensemble + w*fusion
    cluster_boost: float = 0.8           # 0 disables shared-IP cluster corroboration
    group_weights: dict = field(default_factory=lambda: {
        "blockchain": 0.30, "network": 0.30, "temporal": 0.20, "behavioral": 0.20})
    severity_thresholds: dict = field(default_factory=lambda: {
        "critical": 0.90, "high": 0.80, "medium": 0.70})
    max_alerts: int = 100

    # --- graph / report
    ego_radius: int = 4
    ego_max_nodes: int = 90
    report_graphs: int = 25              # ego graphs embedded in the HTML report
    timeline_windows: int = 10
    explain_method: str = "auto"         # auto | shap | shapley

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str | Path | None = None) -> Config:
    cfg = Config()
    if not path:
        return cfg
    import yaml
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML in config {p}: {e}") from e
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError("Config YAML must contain a mapping of option names to values.")
    known = {f.name for f in fields(Config)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    for k, v in data.items():
        if k == "standard_ports":
            if not isinstance(v, (list, tuple)) or not all(isinstance(p, int) and 0 <= p <= 65535 for p in v):
                raise ValueError("standard_ports must be a list of integer port numbers.")
            v = tuple(v)
        setattr(cfg, k, v)
    if not isinstance(cfg.seed, int):
        raise ValueError("seed must be an integer.")
    if cfg.ae_backend not in ("sklearn", "torch", "none"):
        raise ValueError("ae_backend must be one of: sklearn, torch, none.")
    if cfg.explain_method not in ("auto", "shap", "shapley"):
        raise ValueError("explain_method must be one of: auto, shap, shapley.")
    if not 0.0 <= cfg.fusion_weight <= 1.0:
        raise ValueError("fusion_weight must be between 0 and 1.")
    if not isinstance(cfg.min_tx_for_scoring, int) or cfg.min_tx_for_scoring < 1:
        raise ValueError("min_tx_for_scoring must be a positive integer.")
    if not isinstance(cfg.max_alerts, int) or cfg.max_alerts < 1:
        raise ValueError("max_alerts must be a positive integer.")
    if not isinstance(cfg.timeline_windows, int) or cfg.timeline_windows < 2:
        raise ValueError("timeline_windows must be an integer of at least 2.")
    return cfg
