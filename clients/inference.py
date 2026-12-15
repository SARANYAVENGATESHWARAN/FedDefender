"""
Client-side inference (Section 13): consumes the latest accepted global or local model and turns a feature row
into a prediction the risk engine can use. Class names come from ATTACK_CLASSES, whose order is the SAME order
the ClassEncoder used for training (Phase 1 audit B1).
"""
from data.classes import ATTACK_CLASSES
from ml.model import predict_proba_single


def infer_event(model, feature_row):
    import numpy as np
    proba = model.predict_proba(np.asarray(feature_row).reshape(1, -1))[0]
    cls_idx = int(np.argmax(proba))
    classes = list(model.classes_) if hasattr(model, "classes_") else list(range(len(ATTACK_CLASSES)))
    probs = {ATTACK_CLASSES[int(c)]: round(float(p), 6) for c, p in zip(classes, proba)}
    name = ATTACK_CLASSES[int(classes[cls_idx])]
    return {"predicted_class": name, "confidence": float(proba[cls_idx]),
            "is_attack": name != "BENIGN", "class_probabilities": probs}
