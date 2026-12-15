"""
Central configuration loader. configs/config.yaml is the single source of truth;
built-in defaults fill any missing key; environment variables override a few keys.
(Phase 1 audit B4: the YAML file used to be decorative - nothing read it.)
"""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "configs" / "config.yaml"

DEFAULTS = {
    "experiment": {"seed": 42},
    "dataset": {"name": "synthetic", "paths": [], "synthetic_n_total": 16000, "max_rows_per_class": 20000},
    "partition": {
        "mode": "non_iid", "n_per_client": 1000, "emphasis_share": 0.5, "benign_share": 0.3,
        "val_fraction": 0.15, "test_fraction": 0.15,
        "clients": [
            {"id": "enterprise-A", "emphasis": ["BRUTE_FORCE"]},
            {"id": "enterprise-B", "emphasis": ["WEB_ATTACK"]},
            {"id": "enterprise-C", "emphasis": ["DOS", "PROBE"]},
        ],
    },
    "preprocessing": {"federated_scaler": True},
    "model": {"type": "mlp", "hidden_layers": [32, 16], "learning_rate_init": 0.01},
    "federated": {
        "epochs_per_round": 3, "total_rounds": 5, "min_clients_required": 2,
        "update_clip_norm": 5.0, "update_max_norm_reject": 50.0,
        "dp": {"mode": "off", "noise_multiplier": 1.0, "delta": 1e-5},
    },
    "risk_engine": {
        "weights": {"confidence": 0.35, "frequency": 0.20, "severity": 0.30, "honeypot_evidence": 0.15},
        "thresholds": {"medium": 0.35, "high": 0.60},
        "frequency_cap": 10, "frequency_window_seconds": 600,
        "alert_min_level": "HIGH", "max_events": 5000,
        "severity_by_class": {"BENIGN": 0.0, "PROBE": 0.4, "WEB_ATTACK": 0.6, "BRUTE_FORCE": 0.7, "DOS": 0.9},
    },
    "honeypot": {
        "mode": "simulated", "profiles_path": "honeypot/profiles/profiles.json",
        "repeated_offender_threshold": 2, "max_rotations": 3, "idle_ttl_seconds": 3600,
    },
    "feedback": {
        "min_confidence": 0.80, "min_risk_level": "MEDIUM", "require_honeypot_confirmation": True,
        "max_enriched_per_client": 500, "retrain_rounds": 1,
    },
    "api": {"host": "127.0.0.1", "port": 8000},
    "database": {"url": "sqlite:///./cyber_defense.db"},
}


class ConfigError(ValueError):
    pass


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def validate_config(cfg: dict) -> dict:
    w = cfg["risk_engine"]["weights"]
    if any(v < 0 for v in w.values()) or abs(sum(w.values()) - 1.0) > 1e-6:
        raise ConfigError(f"risk_engine.weights must be non-negative and sum to 1.0 (got {w})")
    t = cfg["risk_engine"]["thresholds"]
    if not (0.0 < t["medium"] < t["high"] <= 1.0):
        raise ConfigError(f"risk_engine.thresholds must satisfy 0 < medium < high <= 1 (got {t})")
    if cfg["risk_engine"]["alert_min_level"] not in ("LOW", "MEDIUM", "HIGH"):
        raise ConfigError("risk_engine.alert_min_level must be LOW, MEDIUM or HIGH")
    if cfg["federated"]["dp"]["mode"] not in ("off", "experimental_noise", "gaussian"):
        raise ConfigError("federated.dp.mode must be off, experimental_noise or gaussian")
    if cfg["dataset"]["name"] not in ("synthetic", "cicids2017", "unsw_nb15", "ton_iot"):
        raise ConfigError("dataset.name must be synthetic, cicids2017, unsw_nb15 or ton_iot")
    if cfg["honeypot"]["mode"] != "simulated":
        raise ConfigError(
            "honeypot.mode must be 'simulated'. Real honeypot integration (e.g. Cowrie) is intentionally "
            "not implemented; it would need an isolated, authorised lab network."
        )
    if cfg["federated"]["min_clients_required"] < 1:
        raise ConfigError("federated.min_clients_required must be >= 1")
    return cfg


def load_config(path=None, overrides: dict | None = None) -> dict:
    """defaults <- YAML file <- environment variables <- explicit overrides."""
    path = Path(path or os.environ.get("FEDDEFENDER_CONFIG") or DEFAULT_CONFIG_PATH)
    cfg = copy.deepcopy(DEFAULTS)
    if path.exists():
        with open(path, encoding="utf-8") as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    env = os.environ
    if env.get("FEDDEFENDER_DATASET"):
        cfg["dataset"]["name"] = env["FEDDEFENDER_DATASET"].strip().lower()
    if env.get("FEDDEFENDER_DATASET_PATHS"):
        cfg["dataset"]["paths"] = [p for p in env["FEDDEFENDER_DATASET_PATHS"].split(os.pathsep) if p]
    if env.get("FEDDEFENDER_SEED"):
        cfg["experiment"]["seed"] = int(env["FEDDEFENDER_SEED"])
    cfg = deep_merge(cfg, overrides or {})
    return validate_config(cfg)


def resolve_path(p) -> Path:
    """Resolve a config path relative to the project root (Windows/Linux safe)."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p
