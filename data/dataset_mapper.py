"""
Label mapping from original benchmark labels to the five supported categories.

Rules (documented in docs/PHASE2_ARCHITECTURE.md):
  * Only labels with a defensible equivalence are mapped.
  * Everything else (e.g. Bot, Infiltration, Backdoor, Exploits, Ransomware) is NOT forced into a
    category: those rows are excluded and counted in the mapping report.
  * The original label is always retained (column `original_label`) for traceability.
"""
from __future__ import annotations

import re

import pandas as pd


def normalize_label(s) -> str:
    """lower-case, non-alphanumerics collapsed to a single space ('Web Attack \ufffd XSS' -> 'web attack xss')."""
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def map_labels(original: pd.Series, label_map: dict):
    """Return (mapped Series with NaN for unmapped, report dict)."""
    norm = original.map(normalize_label)
    mapped = norm.map(label_map)
    report = {"mapped": {}, "excluded_unmapped": {}}
    for orig, cls in zip(norm[mapped.notna()], mapped[mapped.notna()]):
        report["mapped"].setdefault(orig, {"category": cls, "rows": 0})["rows"] += 1
    for orig in norm[mapped.isna()]:
        report["excluded_unmapped"][orig] = report["excluded_unmapped"].get(orig, 0) + 1
    return mapped, report


def merge_mapping_reports(reports):
    out = {"mapped": {}, "excluded_unmapped": {}}
    for r in reports:
        for k, v in r["mapped"].items():
            out["mapped"].setdefault(k, {"category": v["category"], "rows": 0})["rows"] += v["rows"]
        for k, n in r["excluded_unmapped"].items():
            out["excluded_unmapped"][k] = out["excluded_unmapped"].get(k, 0) + n
    return out
