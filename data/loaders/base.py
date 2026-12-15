"""Generic, spec-driven benchmark CSV loader used by the CICIDS2017 / UNSW-NB15 / TON_IoT modules."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd

from data.dataset_mapper import map_labels, merge_mapping_reports
from data.dataset_validator import (clean_frame, dataset_statistics, norm_col, resolve_csv_paths,
                                    validate_columns)
from data.schema import FeatureSchema


@dataclass
class DatasetSpec:
    key: str
    display_name: str
    label_column: str             # normalised column name holding the ORIGINAL label
    schema: FeatureSchema
    label_map: Dict[str, str]     # normalised original label -> supported category
    obtain_hint: str
    notes: str = ""


@dataclass
class DatasetBundle:
    name: str
    df: pd.DataFrame              # raw feature columns + label + original_label + row_id
    schema: FeatureSchema
    stats: dict
    sources: List[str] = field(default_factory=list)
    is_synthetic: bool = False
    mapping_report: dict = field(default_factory=dict)

    @property
    def provenance(self) -> str:
        return "SYNTHETIC (generated, not real traffic)" if self.is_synthetic else \
            f"USER-SUPPLIED {self.name} CSV FILE(S): {', '.join(self.sources)} (authenticity of the files is the user's responsibility)"


def load_benchmark(spec: DatasetSpec, paths, seed=42, max_rows_per_class=20000, chunksize=200_000) -> DatasetBundle:
    files = resolve_csv_paths(paths, spec.display_name, spec.obtain_hint)
    needed = set(spec.schema.raw_features) | {spec.label_column}
    keep_cols = list(spec.schema.raw_features)
    rng_seed = seed
    frames, reports = [], []
    rows_read = 0
    cleaning = {"non_numeric_coerced": 0, "inf_replaced": 0, "nan_filled": 0}

    for f in files:
        header = pd.read_csv(f, nrows=0, encoding="utf-8", encoding_errors="replace")
        validate_columns(header.columns, needed, file_label=f"{f.name}: ")
        reader = pd.read_csv(
            f, usecols=lambda c: norm_col(c) in needed, chunksize=chunksize,
            encoding="utf-8", encoding_errors="replace", low_memory=False,
        )
        for chunk in reader:
            chunk.columns = [norm_col(c) for c in chunk.columns]
            rows_read += len(chunk)
            mapped, rep = map_labels(chunk[spec.label_column], spec.label_map)
            reports.append(rep)
            keep = mapped.notna()
            orig = chunk.loc[keep, spec.label_column].astype(str).str.strip().to_numpy()
            chunk = chunk.loc[keep, keep_cols].copy()
            chunk["label"] = mapped[keep].to_numpy()
            chunk["original_label"] = orig
            chunk, st = clean_frame(chunk, spec.schema)
            for k in cleaning:
                cleaning[k] += st[k]
            frames.append(chunk)
            rng_seed += 1
        # bound memory between files
        if frames:
            big = pd.concat(frames, ignore_index=True)
            frames = [_cap(big, max_rows_per_class * 2, seed)]

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if df.empty:
        from data.schema import DataValidationError
        raise DataValidationError(["no rows with a supported attack/benign label were found in the file(s)"])
    before = len(df)
    df = df.drop_duplicates(subset=keep_cols + ["label"]).reset_index(drop=True)
    dups = before - len(df)
    df = _cap(df, max_rows_per_class, seed).reset_index(drop=True)
    df.insert(0, "row_id", np.arange(len(df)))

    report = merge_mapping_reports(reports)
    stats = dataset_statistics(df, spec.schema, {
        "rows_read": rows_read, "duplicates_removed": dups, "cleaning": cleaning,
        "unmapped_rows_excluded": int(sum(report["excluded_unmapped"].values())),
        "max_rows_per_class": max_rows_per_class, "files": [str(p) for p in files],
        "notes": spec.notes,
    })
    return DatasetBundle(name=spec.key, df=df, schema=spec.schema, stats=stats,
                         sources=[p.name for p in files], mapping_report=report)


def _cap(df, n, seed):
    """Stratified down-sampling: at most n rows per label (deterministic)."""
    if df.empty:
        return df
    parts = [g.sample(min(len(g), n), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts, ignore_index=True)
