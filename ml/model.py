"""
Local Intrusion Detection Model (Section 8.3 / 11).

Prototype uses a compact MLP (scikit-learn MLPClassifier) as the
federated-compatible neural network referenced in Section 11, plus a
RandomForest baseline for the non-federated comparison baseline
(Section 4.1 / 20.2). The MLP exposes coefs_/intercepts_, which is
exactly what FedAvg needs to average (Section 9.2) -- swapping this
for a PyTorch/TF model later only changes get_weights/set_weights.
"""
import copy

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
import warnings

warnings.filterwarnings("ignore", category=ConvergenceWarning)

from data.classes import ATTACK_CLASSES

N_CLASSES = len(ATTACK_CLASSES)
HIDDEN_LAYERS = (32, 16)
DEFAULT_N_FEATURES = 20


def new_global_model(seed=42, n_features=DEFAULT_N_FEATURES, hidden_layers=HIDDEN_LAYERS, learning_rate=0.01):
    """Create a freshly-initialized global MLP model (Section 9.1 step 1)."""
    model = MLPClassifier(
        hidden_layer_sizes=tuple(hidden_layers),
        max_iter=1,
        warm_start=True,
        random_state=seed,
        learning_rate_init=learning_rate,
    )
    # Force weight initialization with a dummy partial_fit over all classes.
    dummy_X = np.zeros((N_CLASSES, n_features))
    dummy_y = np.arange(N_CLASSES)
    model.partial_fit(dummy_X, dummy_y, classes=np.arange(N_CLASSES))
    return model


def get_weights(model):
    return [w.copy() for w in model.coefs_], [b.copy() for b in model.intercepts_]


def set_weights(model, coefs, intercepts):
    model.coefs_ = [c.copy() for c in coefs]
    model.intercepts_ = [b.copy() for b in intercepts]
    return model


def clone_with_weights(base_model, coefs, intercepts):
    """Return a deep copy of base_model with the given weights loaded."""
    m = copy.deepcopy(base_model)
    set_weights(m, coefs, intercepts)
    # warm_start's incremental-fit path additionally requires every
    # partial_fit call to see the *same* class set as the very first
    # fit; since some non-IID clients don't observe every attack class
    # in a given local batch, we disable warm_start on the working
    # clone (weights are already loaded explicitly above) so
    # partial_fit's `classes=` argument is what governs class handling
    # instead (Section 12.1 non-IID clients).
    m.warm_start = False
    m.classes_ = np.arange(N_CLASSES)
    # Each federated round starts a FRESH Adam optimiser. Without this, the optimiser state (and its stale
    # references to the pre-set_weights arrays) from the base model's dummy initialisation fit leaks into
    # every client (Phase 2 consistency check for weight aggregation after independent local training).
    if hasattr(m, "_optimizer"):
        del m._optimizer
    return m


def local_train(model, X_train, y_train, epochs=3):
    """
    Train the (already weight-loaded) model locally for `epochs` epochs
    (Section 8.4 / 9.1 step 3). Uses partial_fit so training never needs
    to leave the local process/node.
    """
    classes = np.arange(N_CLASSES)
    for _ in range(epochs):
        model.partial_fit(X_train, y_train, classes=classes)
    return model


def evaluate(model, X, y):
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    )
    if len(X) == 0:
        return {"accuracy": None, "precision": None, "recall": None, "f1": None}
    y_pred = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, y_pred, labels=np.arange(N_CLASSES)).tolist(),
    }


def train_baseline_random_forest(X_train, y_train, seed=42):
    """Non-federated centralized baseline model (Section 11 / 20.2 comparison)."""
    rf = RandomForestClassifier(n_estimators=100, random_state=seed, max_depth=12)
    rf.fit(X_train, y_train)
    return rf


def predict_proba_single(model, x_row):
    """Return (predicted_class_idx, confidence) for a single feature row."""
    proba = model.predict_proba(x_row.reshape(1, -1))[0]
    cls_idx = int(np.argmax(proba))
    return cls_idx, float(proba[cls_idx])


def payload_nbytes(coefs, intercepts):
    """Size in bytes of a model update as transmitted (float64 weights + biases)."""
    return int(sum(c.nbytes for c in coefs) + sum(b.nbytes for b in intercepts))
