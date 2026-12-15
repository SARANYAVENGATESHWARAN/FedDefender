import numpy as np
import pytest

from data.classes import ATTACK_CLASSES
from data.schema import DataValidationError
from ml.detector import IntrusionDetector, ModelNotReadyError
from ml.evaluation import detailed_report, plot_comparison_bars, plot_confusion_matrix, plot_round_accuracy
from ml.preprocessing import build_encoders


def test_prediction_comes_from_the_model_not_a_constant(fd_shared):
    fd = fd_shared
    model = fd.server.get_global_model()
    for cid in fd.server.clients:
        for _ in range(5):
            rec, _t = fd.sample_record(cid)
            pred = fd.detector.predict(rec)
            x = fd.detector.preprocess(rec).reshape(1, -1)
            assert pred["predicted_class"] == ATTACK_CLASSES[int(model.predict(x)[0])]
            assert pred["confidence"] == pytest.approx(float(model.predict_proba(x).max()), abs=1e-5)


def test_each_attack_category_is_detected_with_probabilities(fd_shared):
    fd = fd_shared
    import pandas as pd
    pooled = pd.concat(fd.raw_test.values())
    for cls in ATTACK_CLASSES:
        rows = pooled[pooled.label == cls]
        assert len(rows) >= 5
        ok = 0
        for _, row in rows.head(40).iterrows():
            rec = {k: row[k].item() if hasattr(row[k], "item") else row[k] for k in fd.schema.raw_features}
            p = fd.detector.predict(rec)
            ok += p["predicted_class"] == cls
            assert 0 <= p["confidence"] <= 1 and sum(p["class_probabilities"].values()) == pytest.approx(1, abs=1e-3)
            assert p["is_attack"] == (p["predicted_class"] != "BENIGN") and p["traffic_class"] in ("BENIGN", "MALICIOUS")
        assert ok / min(40, len(rows)) >= 0.85, f"{cls}: {ok}"


def test_benign_vs_malicious_labelling(fd_shared):
    rec, _ = fd_shared.sample_record("enterprise-A", "BENIGN")
    assert fd_shared.detector.predict(rec)["traffic_class"] == "BENIGN"
    rec, _ = fd_shared.sample_record("enterprise-A", "BRUTE_FORCE")
    assert fd_shared.detector.predict(rec)["traffic_class"] == "MALICIOUS"


@pytest.mark.parametrize("mutate", [
    lambda r, f: None, lambda r, f: {}, lambda r, f: "not a dict", lambda r, f: {k: v for k, v in r.items() if k != f[0]},
    lambda r, f: {**r, f[1]: "high"}, lambda r, f: {**r, f[1]: None}, lambda r, f: {**r, f[2]: float("nan")},
    lambda r, f: {**r, f[2]: float("-inf")}, lambda r, f: {**r, f[0]: [1, 2]}, lambda r, f: {**r, f[0]: 1e99}])
def test_invalid_records_are_rejected_with_validation_error(fd_shared, mutate):
    rec, _ = fd_shared.sample_record("enterprise-A")
    with pytest.raises(DataValidationError):
        fd_shared.detector.predict(mutate(rec, fd_shared.schema.numeric))


def test_extra_fields_are_ignored(fd_shared):
    rec, _ = fd_shared.sample_record("enterprise-A")
    assert fd_shared.detector.predict({**rec, "comment": "x"})["predicted_class"] in ATTACK_CLASSES


def test_model_not_ready_before_training(fd_untrained):
    rec, _ = fd_untrained.sample_record("enterprise-A")
    with pytest.raises(ModelNotReadyError):
        fd_untrained.detector.predict(rec)
    with pytest.raises(ModelNotReadyError):
        IntrusionDetector(fd_untrained.schema, fd_untrained.scaler, lambda: (None, 0, False)).predict(rec)


def test_unknown_label_rejected_by_encoder():
    with pytest.raises(ValueError):
        build_encoders().transform(["MALWARE"])


def test_evaluation_metrics_match_independent_computation(fd_shared):
    from sklearn.metrics import accuracy_score, f1_score
    ev = fd_shared.evaluate()
    p = ev["pooled_test"]
    X = np.vstack([s.X_test for s in fd_shared.splits.values()]); y = np.concatenate([s.y_test for s in fd_shared.splits.values()])
    pred = fd_shared.server.get_global_model().predict(X)
    assert p["accuracy"] == pytest.approx(accuracy_score(y, pred))
    assert p["f1"] == pytest.approx(f1_score(y, pred, average="macro"))
    cm = np.array(p["confusion_matrix"])
    assert cm.shape == (5, 5) and cm.sum() == len(y) and np.trace(cm) == int(round(p["accuracy"] * len(y)))
    assert set(p["per_class"]) == set(ATTACK_CLASSES) and "precision" in p["classification_report"]
    assert set(ev["per_client"]) == set(fd_shared.server.clients)


def test_detailed_report_with_missing_class():
    r = detailed_report([0, 1, 1, 2], [0, 1, 2, 2], ATTACK_CLASSES)
    assert r["per_class"]["WEB_ATTACK"]["support"] == 0 and r["accuracy"] == 0.75
    assert detailed_report([], [], ATTACK_CLASSES)["n_samples"] == 0


def test_visualisations_are_written(fd_shared, tmp_path):
    ev = fd_shared.evaluate()
    f1 = plot_confusion_matrix(ev["pooled_test"]["confusion_matrix"], ATTACK_CLASSES, tmp_path / "cm.png")
    f2 = plot_round_accuracy(fd_shared.server.round_history, tmp_path / "conv.png", baseline=0.99)
    f3 = plot_comparison_bars(fd_shared.comparison(2), tmp_path / "cmp.png")
    for f in (f1, f2, f3):
        assert (tmp_path / f.name).stat().st_size > 1000
