"""
Feature schema shared by every dataset (synthetic and real).

A FeatureSchema defines the RAW input fields a network-flow record must have
(numeric + categorical) and deterministically turns them into the model's
feature vector (optional signed-log transform for heavy-tailed real features,
fixed-vocabulary one-hot for categoricals). Training data, replayed events and
API input all pass through the same code, so feature ordering can never drift.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd

OTHER = "__other__"
MAX_ABS_VALUE = 1e15


class DataValidationError(ValueError):
    """Raised with a list of human-readable problems."""

    def __init__(self, problems, message=None):
        self.problems = list(problems) if isinstance(problems, (list, tuple)) else [str(problems)]
        super().__init__(message or "; ".join(self.problems))


@dataclass
class FeatureSchema:
    name: str
    numeric: List[str]
    categorical: Dict[str, List[str]] = field(default_factory=dict)  # column -> fixed public vocabulary
    log_transform: bool = False

    @property
    def raw_features(self) -> List[str]:
        return list(self.numeric) + list(self.categorical)

    @property
    def model_features(self) -> List[str]:
        cols = list(self.numeric)
        for c, vocab in self.categorical.items():
            cols += [f"{c}={v}" for v in list(vocab) + [OTHER]]
        return cols

    @property
    def n_features(self) -> int:
        return len(self.model_features)

    # ---------------------------------------------------------------- records
    def validate_record(self, record) -> dict:
        """Validate one flow record (dict). Returns a cleaned dict of raw features only."""
        if record is None or not isinstance(record, dict):
            raise DataValidationError(["record must be a JSON object / dict of feature values"])
        if len(record) == 0:
            raise DataValidationError(["record is empty"])
        problems, clean = [], {}
        for f in self.numeric:
            if f not in record:
                problems.append(f"missing feature '{f}'")
                continue
            v = record[f]
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
                problems.append(f"feature '{f}' must be numeric, got {type(v).__name__}")
                continue
            v = float(v)
            if not math.isfinite(v):
                problems.append(f"feature '{f}' must be finite (got {v})")
            elif abs(v) > MAX_ABS_VALUE:
                problems.append(f"feature '{f}' out of range (|value| > {MAX_ABS_VALUE:g})")
            else:
                clean[f] = v
        for f in self.categorical:
            if f not in record:
                problems.append(f"missing feature '{f}'")
            elif not isinstance(record[f], str):
                problems.append(f"feature '{f}' must be a string, got {type(record[f]).__name__}")
            else:
                clean[f] = record[f].strip().lower()
        if problems:
            raise DataValidationError(problems)
        return clean

    # ----------------------------------------------------------- vectorisation
    def vectorize_df(self, df: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.raw_features if c not in df.columns]
        if missing:
            raise DataValidationError([f"missing column '{c}'" for c in missing])
        parts = []
        if self.numeric:
            X = np.nan_to_num(df[self.numeric].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            if self.log_transform:
                X = np.sign(X) * np.log1p(np.abs(X))
            parts.append(X)
        for c, vocab in self.categorical.items():
            vals = df[c].astype(str).str.strip().str.lower().to_numpy()
            vocab_l = [v.lower() for v in vocab]
            cols = vocab_l + [OTHER]
            idx = np.array([vocab_l.index(v) if v in vocab_l else len(vocab_l) for v in vals], dtype=int)
            oh = np.zeros((len(vals), len(cols)))
            oh[np.arange(len(vals)), idx] = 1.0
            parts.append(oh)
        return np.hstack(parts).astype(np.float32)

    def vectorize_record(self, record: dict) -> np.ndarray:
        clean = self.validate_record(record)
        return self.vectorize_df(pd.DataFrame([clean]))[0]

    def to_dict(self) -> dict:
        return {"name": self.name, "numeric": self.numeric, "categorical": self.categorical,
                "log_transform": self.log_transform, "n_model_features": self.n_features}
