"""Central configuration. Every tunable lives here; override with a YAML file."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path

from .schema import GROUPS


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

    def __post_init__(self):
        _validate_config(self)

    def to_dict(self) -> dict:
        return asdict(self)


def _validate_config(cfg: Config) -> None:
    if isinstance(cfg.seed, bool) or not isinstance(cfg.seed, int):
        raise ValueError("seed must be an integer.")

    positive_ints = (
        "burst_window_s", "geo_hop_window_s", "min_tx_for_scoring",
        "iforest_estimators", "ae_epochs", "max_alerts", "ego_max_nodes",
    )
    for name in positive_ints:
        value = getattr(cfg, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if isinstance(cfg.timeline_windows, bool) or not isinstance(cfg.timeline_windows, int) or cfg.timeline_windows < 2:
        raise ValueError("timeline_windows must be an integer of at least 2.")
    if isinstance(cfg.report_graphs, bool) or not isinstance(cfg.report_graphs, int) or cfg.report_graphs < 0:
        raise ValueError("report_graphs must be a non-negative integer.")
    if isinstance(cfg.ego_radius, bool) or not isinstance(cfg.ego_radius, int) or cfg.ego_radius < 0:
        raise ValueError("ego_radius must be a non-negative integer.")

    def finite_number(name: str, value) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
        return float(value)

    drift_split = finite_number("drift_split", cfg.drift_split)
    if not 0.0 <= drift_split <= 1.0:
        raise ValueError("drift_split must be between 0 and 1.")

    for name in ("fusion_weight", "cluster_boost"):
        value = finite_number(name, getattr(cfg, name))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1.")

    model_weights = [finite_number(name, getattr(cfg, name)) for name in ("weight_iforest", "weight_ae")]
    if any(value < 0.0 for value in model_weights) or sum(model_weights) <= 0.0:
        raise ValueError("weight_iforest and weight_ae must be non-negative and not both zero.")

    if not isinstance(cfg.standard_ports, (list, tuple)) or any(
        isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535
        for port in cfg.standard_ports
    ):
        raise ValueError("standard_ports must be a list of integer port numbers.")

    if not isinstance(cfg.group_weights, dict) or set(cfg.group_weights) - set(GROUPS):
        raise ValueError(f"group_weights must be a mapping with keys from {GROUPS}.")
    group_weights = {
        group: finite_number(f"group_weights.{group}", weight)
        for group, weight in cfg.group_weights.items()
    }
    if any(weight < 0.0 for weight in group_weights.values()):
        raise ValueError("group_weights values must be non-negative.")
    if sum(group_weights.get(group, 0.25) for group in GROUPS) <= 0.0:
        raise ValueError("group_weights must have a positive total weight.")

    required_severities = {"critical", "high", "medium"}
    if not isinstance(cfg.severity_thresholds, dict) or set(cfg.severity_thresholds) != required_severities:
        raise ValueError(f"severity_thresholds must contain exactly {sorted(required_severities)}.")
    thresholds = {
        name: finite_number(f"severity_thresholds.{name}", value)
        for name, value in cfg.severity_thresholds.items()
    }
    if any(not 0.0 <= value <= 1.0 for value in thresholds.values()):
        raise ValueError("severity_thresholds values must be between 0 and 1.")
    if not thresholds["critical"] >= thresholds["high"] >= thresholds["medium"]:
        raise ValueError("severity_thresholds must be ordered critical >= high >= medium.")

    if cfg.ae_backend not in ("sklearn", "torch", "none"):
        raise ValueError("ae_backend must be one of: sklearn, torch, none.")
    if cfg.explain_method not in ("auto", "shap", "shapley"):
        raise ValueError("explain_method must be one of: auto, shap, shapley.")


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
    _validate_config(cfg)
    return cfg
