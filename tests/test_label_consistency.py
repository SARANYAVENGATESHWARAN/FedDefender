"""Regression tests for the class-index mismatch found in the Phase 1 audit."""
import sys, os, warnings
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import numpy as np
import pytest
from collections import Counter
from sklearn.preprocessing import StandardScaler

from data.generate_dataset import load_or_generate, partition_non_iid, FEATURE_NAMES, ATTACK_CLASSES
from ml.preprocessing import build_encoders, preprocess_client_df
from clients.inference import infer_event
from server.federated_server import FederatedServer


def test_encoder_order_matches_attack_classes():
    enc = build_encoders()
    assert list(enc.classes_) == ATTACK_CLASSES
    assert list(enc.transform(ATTACK_CLASSES)) == list(range(len(ATTACK_CLASSES)))
    assert list(enc.inverse_transform(range(5))) == ATTACK_CLASSES


def test_encoder_rejects_unknown_label():
    with pytest.raises(ValueError):
        build_encoders().transform(["NOT_A_CLASS"])


def test_pipeline_reports_true_class_names():
    """Train a small federated model and check inference names match ground truth."""
    df = load_or_generate(n_total=3000, seed=7)
    specs = {"A": {"emphasis": ["BRUTE_FORCE"], "n": 700},
             "B": {"emphasis": ["WEB_ATTACK"], "n": 500},
             "C": {"emphasis": ["DOS", "PROBE"], "n": 700}}
    parts = partition_non_iid(df, specs, seed=7)
    enc = build_encoders()
    scaler = StandardScaler().fit(df[FEATURE_NAMES].values)
    splits = {c: preprocess_client_df(d, scaler, enc, False, 7) for c, d in parts.items()}
    fs = FederatedServer(splits, epochs_per_round=6, seed=7)
    fs.run_rounds(6)
    model = fs.get_global_model()

    for cls in ATTACK_CLASSES:
        rows = df[df.label == cls].sample(60, random_state=1)
        X = scaler.transform(rows[FEATURE_NAMES].values)
        reported = Counter(infer_event(model, x)["predicted_class"] for x in X)
        assert reported[cls] / 60 >= 0.9, f"true {cls} reported as {dict(reported)}"
