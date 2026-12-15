"""Dataset file/column validation and cleaning (missing values, inf, categoricals, duplicates)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from data.schema import DataValidationError


class DatasetNotFoundError(FileNotFoundError):
    pass


def norm_col(c) -> str:
    """' Flow Duration' / 'Flow Bytes/s' -> 'flow_duration' / 'flow_bytes_s'."""
    return re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")


def resolve_csv_paths(paths, spec_name: str, hint: str):
    """Expand files/folders to a list of existing .csv paths or raise a clear error. Never downloads anything."""
    if not paths:
        raise DatasetNotFoundError(
            f"Dataset '{spec_name}' selected but no file was provided. {hint}\n"
            f"Set dataset.paths in configs/config.yaml (or env FEDDEFENDER_DATASET_PATHS). "
            f"FedDefender does not download datasets automatically and will NOT fall back to synthetic data."
        )
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out += sorted(p.glob("*.csv"))
        elif p.exists():
            out.append(p)
        else:
            raise DatasetNotFoundError(f"File not found: {p}\n{hint}")
    if not out:
        raise DatasetNotFoundError(f"No .csv files found in {paths}. {hint}")
    for p in out:
        if p.suffix.lower() != ".csv":
            raise DataValidationError([f"{p.name}: only .csv files are supported"])
    return out


def validate_columns(columns, required, file_label=""):
    present = {norm_col(c) for c in columns}
    missing = [c for c in required if c not in present]
    if missing:
        raise DataValidationError(
            [f"{file_label}missing required column '{c}'" for c in missing],
            f"{file_label}CSV does not match the expected format; missing columns: {missing}",
        )


def clean_frame(df: pd.DataFrame, schema):
    """Coerce numerics, replace +/-inf, fill NaN with 0.0, normalise categoricals. Returns (df, stats)."""
    stats = {"non_numeric_coerced": 0, "inf_replaced": 0, "nan_filled": 0}
    for c in schema.numeric:
        raw = df[c]
        num = pd.to_numeric(raw, errors="coerce")
        stats["non_numeric_coerced"] += int((num.isna() & raw.notna()).sum())
        arr = np.array(num.to_numpy(dtype=np.float64), copy=True)
        inf = np.isinf(arr)
        stats["inf_replaced"] += int(inf.sum())
        arr[inf] = np.nan
        stats["nan_filled"] += int(np.isnan(arr).sum())
        df[c] = np.nan_to_num(arr, nan=0.0)
    for c in schema.categorical:
        df[c] = df[c].fillna("").astype(str).str.strip().str.lower()
    return df, stats


def dataset_statistics(df: pd.DataFrame, schema, extra=None) -> dict:
    s = {
        "total_records": int(len(df)),
        "n_raw_features": len(schema.raw_features),
        "n_model_features": schema.n_features,
        "class_distribution": {k: int(v) for k, v in df["label"].value_counts().items()},
        "original_label_distribution": {k: int(v) for k, v in df["original_label"].value_counts().items()},
        "classes_available": sorted(df["label"].unique().tolist()),
    }
    s.update(extra or {})
    return s
