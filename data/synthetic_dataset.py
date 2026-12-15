"""
Synthetic network-intrusion dataset generator.

This prototype uses a reproducible SYNTHETIC dataset that mimics the
statistical shape of common IDS benchmark datasets referenced in the
project plan (CICIDS2017 / UNSW-NB15 / TON_IoT style feature groups:
flow duration, packet counts, byte counts, port entropy, protocol,
error rates, etc.) so the framework can be demonstrated end-to-end
without a large external download in the prototype/lab environment.

Swapping this module for a loader of a real benchmark CSV (CICIDS2017,
UNSW-NB15, TON_IoT) is a drop-in replacement -- `load_or_generate()`
is the single integration point the rest of the pipeline depends on.
"""
import numpy as np
import pandas as pd

RNG_SEED = 42
FEATURE_NAMES = [
    "flow_duration", "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes",
    "packet_rate", "byte_rate", "avg_packet_size", "syn_count", "rst_count",
    "fin_count", "unique_dst_ports", "port_entropy", "protocol_tcp",
    "protocol_udp", "error_rate", "iat_mean", "iat_std", "conn_repeat_count",
    "payload_entropy",
]
from data.classes import ATTACK_CLASSES  # single source of truth
from data.schema import FeatureSchema


def _gen_class_samples(n, cls, rng):
    """Generate n rows for a given class with class-specific feature shifts."""
    base = rng.normal(loc=0.0, scale=1.0, size=(n, len(FEATURE_NAMES)))
    df = pd.DataFrame(base, columns=FEATURE_NAMES)

    if cls == "BENIGN":
        df["syn_count"] *= 0.2
        df["unique_dst_ports"] = rng.integers(1, 4, n)
        df["error_rate"] = np.abs(df["error_rate"]) * 0.05
        df["conn_repeat_count"] *= 0.2
        df["payload_entropy"] *= 0.2
    elif cls == "DOS":
        df["packet_rate"] += 7.0
        df["byte_rate"] += 6.0
        df["syn_count"] += 6.0
        df["error_rate"] = np.abs(df["error_rate"]) * 0.6 + 0.3
    elif cls == "PROBE":
        df["unique_dst_ports"] = rng.integers(20, 200, n)
        df["port_entropy"] += 6.0
        df["fwd_packets"] *= 0.4
    elif cls == "BRUTE_FORCE":
        df["conn_repeat_count"] += 9.0
        df["fin_count"] += 3.0
        df["iat_mean"] -= 2.0
        df["unique_dst_ports"] = rng.integers(1, 3, n)
    elif cls == "WEB_ATTACK":
        df["payload_entropy"] += 6.0
        df["avg_packet_size"] += 3.0
        df["error_rate"] = np.abs(df["error_rate"]) * 0.4 + 0.1

    df["protocol_tcp"] = (rng.random(n) > 0.3).astype(float)
    df["protocol_udp"] = 1.0 - df["protocol_tcp"]
    df["label"] = cls
    return df


def load_or_generate(n_total=6000, seed=RNG_SEED):
    """Return the full labeled dataset as a DataFrame."""
    rng = np.random.default_rng(seed)
    class_shares = {
        "BENIGN": 0.55, "DOS": 0.18, "PROBE": 0.14,
        "BRUTE_FORCE": 0.08, "WEB_ATTACK": 0.05,
    }
    frames = []
    for cls, share in class_shares.items():
        n = int(n_total * share)
        frames.append(_gen_class_samples(n, cls, rng))
    df = pd.concat(frames, ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def partition_non_iid(df, client_specs, seed=RNG_SEED):
    """
    Partition df across clients with different attack-class emphasis,
    per section 12.1 (Client A: brute-force heavy, Client B: web-attack
    heavy, Client C: scanning/DoS heavy), while every client keeps some
    benign traffic as its majority class.

    client_specs: dict[client_id] -> {"emphasis": [class,...], "n": int}
    """
    rng = np.random.default_rng(seed)
    by_class = {c: df[df.label == c].sample(frac=1.0, random_state=seed) for c in df.label.unique()}
    used_idx = {c: 0 for c in by_class}
    partitions = {}

    for client_id, spec in client_specs.items():
        n = spec["n"]
        emphasis = spec["emphasis"]
        n_emphasis = int(n * 0.55)
        n_benign = int(n * 0.30)
        n_rest = n - n_emphasis - n_benign

        parts = []
        per_emph = max(1, n_emphasis // len(emphasis))
        for cls in emphasis:
            pool = by_class[cls]
            start = used_idx[cls]
            chunk = pool.iloc[start:start + per_emph]
            used_idx[cls] += len(chunk)
            parts.append(chunk)

        benign_pool = by_class["BENIGN"]
        start = used_idx["BENIGN"]
        chunk = benign_pool.iloc[start:start + n_benign]
        used_idx["BENIGN"] += len(chunk)
        parts.append(chunk)

        other_classes = [c for c in by_class if c not in emphasis and c != "BENIGN"]
        if other_classes:
            per_other = max(1, n_rest // len(other_classes))
            for cls in other_classes:
                pool = by_class[cls]
                start = used_idx[cls]
                chunk = pool.iloc[start:start + per_other]
                used_idx[cls] += len(chunk)
                parts.append(chunk)

        client_df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed)
        partitions[client_id] = client_df.reset_index(drop=True)

    return partitions


SYNTHETIC_SCHEMA = FeatureSchema(name="synthetic", numeric=list(FEATURE_NAMES))


def load_synthetic(n_total=12000, seed=RNG_SEED):
    """Synthetic IDS-style dataset with the same columns/labels contract as the real loaders."""
    df = load_or_generate(n_total=n_total, seed=seed)
    df["original_label"] = df["label"]
    df.insert(0, "row_id", np.arange(len(df)))
    return df
