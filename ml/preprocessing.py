"""
Preprocessing / feature engineering module (Section 8.2).
Cleans, encodes, normalizes, and splits data into train/val/test.
"""
from dataclasses import dataclass, field

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from data.classes import ATTACK_CLASSES
from data.synthetic_dataset import FEATURE_NAMES
from ml.federated_scaler import local_stats, combine_stats


@dataclass
class SplitData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    n_train: int
    n_enriched: int = 0                                   # rows added by the honeypot feedback loop
    enriched_hashes: set = field(default_factory=set)      # de-duplication of enriched rows
    provenance: list = field(default_factory=list)         # one record per enriched row


class ClassEncoder:
    """
    Label encoder whose index order is pinned to ``ATTACK_CLASSES``.

    Why not sklearn's LabelEncoder: it sorts class names alphabetically
    (BENIGN, BRUTE_FORCE, DOS, PROBE, WEB_ATTACK), while inference maps
    model output indices back to names via ``ATTACK_CLASSES`` (BENIGN, DOS,
    PROBE, BRUTE_FORCE, WEB_ATTACK). The two orders disagreed, so DOS /
    PROBE / BRUTE_FORCE were reported under the wrong names (fixed here;
    see tests/test_label_consistency.py). Single source of truth = ATTACK_CLASSES.
    """

    def __init__(self, classes=None):
        self.classes_ = np.array(list(classes or ATTACK_CLASSES))
        self._index = {c: i for i, c in enumerate(self.classes_)}

    def transform(self, labels):
        try:
            return np.array([self._index[str(l)] for l in labels], dtype=int)
        except KeyError as e:
            raise ValueError(f"Unknown class label: {e.args[0]!r}; expected one of {list(self.classes_)}")

    def inverse_transform(self, indices):
        return np.array([self.classes_[int(i)] for i in indices])


def build_encoders():
    return ClassEncoder(ATTACK_CLASSES)


def preprocess_client_df(df, scaler: StandardScaler, label_encoder: ClassEncoder, fit_scaler=False, seed=42):
    """
    Clean missing values, encode labels, normalize numeric features,
    and split into train/val/test (Section 8.2).
    """
    df = df.dropna().drop_duplicates().reset_index(drop=True)

    X = df[FEATURE_NAMES].values.astype(np.float32)
    y = label_encoder.transform(df["label"].values)

    if fit_scaler:
        X = scaler.fit_transform(X)
    else:
        X = scaler.transform(X)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y if len(set(y)) > 1 else None
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=seed, stratify=y_temp if len(set(y_temp)) > 1 else None
    )

    return SplitData(X_train, y_train, X_val, y_val, X_test, y_test, n_train=len(X_train))


def transform_honeypot_event(event_features: dict, scaler: StandardScaler):
    """
    Transform a single honeypot-derived feature dict into the same
    feature schema as the IDS dataset (Section 12.2 / 8.8), so it can
    be appended to local training data.
    """
    row = np.array([[event_features.get(f, 0.0) for f in FEATURE_NAMES]], dtype=np.float32)
    return scaler.transform(row)


# ---------------------------------------------------------------------------------------------
# Phase 2: schema-driven, leakage-free preprocessing with a federated scaler
# ---------------------------------------------------------------------------------------------
def _safe_split(idx, y, test_size, seed):
    """Split an index array (labels y aligned with idx). Stratified when every class has >=2 members."""
    counts = np.bincount(y) if len(y) else np.array([0])
    n_test = int(round(test_size * len(y)))
    can_strat = (counts[counts > 0] >= 2).all() and n_test >= len(np.unique(y)) and (len(y) - n_test) >= len(np.unique(y))
    return train_test_split(idx, test_size=test_size, random_state=seed, stratify=y if can_strat else None)


@dataclass
class RawClientData:
    """Unscaled model-space splits for one client + the raw test rows (for replay / simulation)."""
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    raw_test: object = None      # DataFrame with raw feature columns + label (test rows only)


def split_client_frame(df, schema, encoder, seed=42, val_fraction=0.15, test_fraction=0.15):
    """Split a client's DataFrame into train/val/test BEFORE any statistic is computed (no leakage)."""
    df = df.drop_duplicates(subset=schema.raw_features + ["label"]).reset_index(drop=True)
    X = schema.vectorize_df(df)
    y = encoder.transform(df["label"].values)
    idx = np.arange(len(df))
    hold = val_fraction + test_fraction
    idx_tr, idx_hold = _safe_split(idx, y, hold, seed)
    idx_val, idx_te = _safe_split(idx_hold, y[idx_hold], test_fraction / hold, seed)
    return RawClientData(X[idx_tr], y[idx_tr], X[idx_val], y[idx_val], X[idx_te], y[idx_te],
                         raw_test=df.iloc[idx_te].reset_index(drop=True))


def build_federated_splits(client_frames, schema, encoder, seed=42, val_fraction=0.15,
                           test_fraction=0.15, federated_scaler=True):
    """
    client_frames: dict[client_id] -> DataFrame. Returns (splits, scaler_params, info).
    Scaler statistics come from each client's TRAIN split only and are combined server-side.
    """
    raw = {cid: split_client_frame(df, schema, encoder, seed + i, val_fraction, test_fraction)
           for i, (cid, df) in enumerate(client_frames.items())}
    if federated_scaler:
        stats = {cid: local_stats(r.X_train) for cid, r in raw.items()}
        params = combine_stats(list(stats.values()))
        scaler_payload = int(sum(s.payload_bytes() for s in stats.values()))
    else:  # explicit opt-out: fixed identity transform (still leak-free)
        from ml.federated_scaler import ScalerParams
        d = next(iter(raw.values())).X_train.shape[1]
        params, scaler_payload = ScalerParams(np.zeros(d), np.ones(d), 0), 0
    splits, raw_tests = {}, {}
    for cid, r in raw.items():
        splits[cid] = SplitData(
            params.transform(r.X_train), r.y_train, params.transform(r.X_val), r.y_val,
            params.transform(r.X_test), r.y_test, n_train=len(r.X_train))
        raw_tests[cid] = r.raw_test
    info = {"scaler": params.to_dict(), "scaler_payload_bytes": scaler_payload, "federated_scaler": federated_scaler}
    return splits, params, raw_tests, info
