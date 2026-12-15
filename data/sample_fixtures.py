"""
Generates SMALL CSV files in the documented layout of CICIDS2017 / UNSW-NB15 / TON_IoT.

!!! These are synthetic stand-ins in the real file FORMAT (used for loader tests and for trying the
!!! loaders without a multi-GB download). They are NOT real benchmark traffic and must never be
!!! reported as benchmark results.

CLI:  python -m data.sample_fixtures data/samples
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from data.loaders import cicids2017, ton_iot, unsw_nb15

CIC_LABELS = {"BENIGN": "BENIGN", "DOS": "DoS Hulk", "PROBE": "PortScan",
              "BRUTE_FORCE": "SSH-Patator", "WEB_ATTACK": "Web Attack \x96 XSS"}
CIC_EXTRA = ["Bot", "Infiltration"]
TON_TYPES = {"BENIGN": "normal", "DOS": "ddos", "PROBE": "scanning", "BRUTE_FORCE": "password", "WEB_ATTACK": "injection"}
TON_EXTRA = ["ransomware", "mitm"]
UNSW_TYPES = {"BENIGN": "Normal", "DOS": "DoS", "PROBE": "Reconnaissance"}
UNSW_EXTRA = ["Exploits", "Fuzzers"]
CLASS_ORDER = ["BENIGN", "DOS", "PROBE", "BRUTE_FORCE", "WEB_ATTACK"]


def _numeric_block(n, ncols, cls_idx, rng):
    """Positive heavy-tailed values; each class shifts a different set of columns so models can learn it."""
    X = rng.lognormal(mean=1.0, sigma=0.6, size=(n, ncols))
    for j in range(ncols):
        if j % len(CLASS_ORDER) == cls_idx:
            X[:, j] *= 8.0
    return X


def make_cicids2017(path, n_per_class=120, seed=0, inject_noise=True):
    rng = np.random.default_rng(seed)
    rows = []
    for ci, cls in enumerate(CLASS_ORDER):
        block = pd.DataFrame(_numeric_block(n_per_class, len(cicids2017.NUMERIC), ci, rng), columns=cicids2017.NUMERIC)
        block["label"] = CIC_LABELS[cls]
        rows.append(block)
    extra = pd.DataFrame(_numeric_block(30, len(cicids2017.NUMERIC), 0, rng), columns=cicids2017.NUMERIC)
    extra["label"] = [CIC_EXTRA[i % 2] for i in range(30)]
    rows.append(extra)
    df = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    # mimic real quirks: padded header names, Infinity / NaN values
    pretty = {c: " " + " ".join(w.capitalize() for w in c.split("_")) for c in cicids2017.NUMERIC}
    pretty["flow_bytes_s"], pretty["flow_packets_s"] = " Flow Bytes/s", " Flow Packets/s"
    out = df.rename(columns={**pretty, "label": " Label"})
    if inject_noise:
        out = out.astype({" Flow Bytes/s": object})
        out.loc[0, " Flow Bytes/s"] = "Infinity"
        out.loc[1, " Flow Packets/s"] = np.nan
    out.to_csv(path, index=False, encoding="latin-1")
    return Path(path)


def make_unsw_nb15(path, n_per_class=150, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for ci, (cls, name) in enumerate(UNSW_TYPES.items()):
        b = pd.DataFrame(_numeric_block(n_per_class, len(unsw_nb15.NUMERIC), ci, rng), columns=unsw_nb15.NUMERIC)
        b["proto"] = rng.choice(["tcp", "udp", "icmp"], n_per_class)
        b["service"] = rng.choice(["-", "http", "dns", "ftp"], n_per_class)
        b["state"] = rng.choice(["FIN", "CON", "INT"], n_per_class)
        b["attack_cat"] = name
        rows.append(b)
    extra = pd.DataFrame(_numeric_block(40, len(unsw_nb15.NUMERIC), 3, rng), columns=unsw_nb15.NUMERIC)
    extra["proto"], extra["service"], extra["state"] = "tcp", "http", "FIN"
    extra["attack_cat"] = [UNSW_EXTRA[i % 2] for i in range(40)]
    rows.append(extra)
    df = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    df["id"] = np.arange(len(df))
    df["label"] = (df["attack_cat"] != "Normal").astype(int)
    df.to_csv(path, index=False)
    return Path(path)


def make_ton_iot(path, n_per_class=120, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for ci, cls in enumerate(CLASS_ORDER):
        b = pd.DataFrame(_numeric_block(n_per_class, len(ton_iot.NUMERIC), ci, rng), columns=ton_iot.NUMERIC)
        b["proto"] = rng.choice(["tcp", "udp"], n_per_class)
        b["service"] = rng.choice(["-", "http", "dns", "ssh"], n_per_class)
        b["conn_state"] = rng.choice(["S0", "SF", "REJ", "OTH"], n_per_class)
        b["type"] = TON_TYPES[cls]
        rows.append(b)
    extra = pd.DataFrame(_numeric_block(30, len(ton_iot.NUMERIC), 1, rng), columns=ton_iot.NUMERIC)
    extra["proto"], extra["service"], extra["conn_state"] = "tcp", "-", "S0"
    extra["type"] = [TON_EXTRA[i % 2] for i in range(30)]
    rows.append(extra)
    df = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    df["label"] = (df["type"] != "normal").astype(int)
    df.to_csv(path, index=False)
    return Path(path)


def write_all(directory, seed=0):
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    return {
        "cicids2017": make_cicids2017(d / "cicids2017_format_sample.csv", seed=seed),
        "unsw_nb15": make_unsw_nb15(d / "unsw_nb15_format_sample.csv", seed=seed),
        "ton_iot": make_ton_iot(d / "ton_iot_format_sample.csv", seed=seed),
    }


if __name__ == "__main__":
    for k, p in write_all(sys.argv[1] if len(sys.argv) > 1 else "data/samples").items():
        print(f"wrote {p}  (FORMAT SAMPLE, not real {k} traffic)")
