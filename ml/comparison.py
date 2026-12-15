"""
Local-only vs centralized Random Forest vs federated learning (Module 1.5).

Every number is produced by training and evaluating real models in this call. All three are scored on the SAME
pooled held-out test set (union of the clients' test splits) and, additionally, on each client's own test split.
The centralized RF necessarily pools all training rows (this violates data locality and is only a reference).
"""
from __future__ import annotations

import time

import numpy as np

from data.classes import ATTACK_CLASSES
from ml.evaluation import detailed_report
from ml.model import (clone_with_weights, get_weights, local_train, new_global_model,
                      train_baseline_random_forest)
from server.federated_server import FederatedServer


def _eval(model, splits, pooled_X, pooled_y):
    out = {"pooled_test": detailed_report(pooled_y, model.predict(pooled_X), ATTACK_CLASSES), "per_client_test": {}}
    for cid, s in splits.items():
        out["per_client_test"][cid] = detailed_report(s.y_test, model.predict(s.X_test), ATTACK_CLASSES)
    return out


def run_comparison(splits, rounds=5, epochs=3, seed=42, n_features=None, hidden_layers=(32, 16),
                   learning_rate=0.01, clip_norm=5.0, dataset_name="?", client_meta=None):
    n_features = n_features or next(iter(splits.values())).X_train.shape[1]
    pooled_X = np.vstack([s.X_test for s in splits.values()])
    pooled_y = np.concatenate([s.y_test for s in splits.values()])
    result = {"dataset": dataset_name, "rounds": rounds, "epochs_per_round": epochs, "seed": seed,
              "n_pooled_test": int(len(pooled_y)), "n_clients": len(splits)}

    # 1) local-only: same total number of local epochs as federated training (rounds * epochs)
    local = {}
    for cid, s in splits.items():
        t0 = time.perf_counter()
        m0 = new_global_model(seed, n_features, hidden_layers, learning_rate)
        m = clone_with_weights(m0, *get_weights(m0))
        local_train(m, s.X_train, s.y_train, epochs=rounds * epochs)
        dur = time.perf_counter() - t0
        local[cid] = {**_eval(m, splits, pooled_X, pooled_y), "training_duration_s": dur,
                      "communication_payload_bytes": 0, "n_train": s.n_train}
    result["local_only"] = local

    # 2) centralized RF (pooled TRAIN data)
    Xtr = np.vstack([s.X_train for s in splits.values()])
    ytr = np.concatenate([s.y_train for s in splits.values()])
    t0 = time.perf_counter()
    rf = train_baseline_random_forest(Xtr, ytr, seed=seed)
    result["centralized_rf"] = {**_eval(rf, splits, pooled_X, pooled_y), "training_duration_s": time.perf_counter() - t0,
                                "raw_data_centralized_bytes": int(Xtr.nbytes + ytr.nbytes), "n_train": int(len(ytr))}

    # 3) federated MLP
    fs = FederatedServer(splits, epochs_per_round=epochs, seed=seed, n_features=n_features, hidden_layers=hidden_layers,
                         learning_rate=learning_rate, clip_norm=clip_norm, min_clients_required=1, client_meta=client_meta)
    t0 = time.perf_counter()
    fs.run_rounds(rounds)
    dur = time.perf_counter() - t0
    result["federated"] = {
        **_eval(fs.get_global_model(), splits, pooled_X, pooled_y), "training_duration_s": dur,
        "rounds_completed": len(fs.round_history), "participating_clients": len(splits),
        "communication_payload_bytes": int(sum(r["payload_bytes_up"] + r["payload_bytes_down"] for r in fs.round_history)),
        "raw_records_transmitted": 0,
        "round_accuracy": [r["global_val_accuracy"] for r in fs.round_history],
    }
    return result


def summarize(c):
    """Compact table-friendly summary of a comparison result."""
    rows = []
    for cid, m in c["local_only"].items():
        rows.append({"model": f"local-only {cid}", **_row(m)})
    rows.append({"model": "centralized RF", **_row(c["centralized_rf"])})
    rows.append({"model": "federated MLP", **_row(c["federated"])})
    return rows


def _row(m):
    p = m["pooled_test"]
    return {"accuracy": p["accuracy"], "precision": p["precision"], "recall": p["recall"], "f1": p["f1"],
            "train_s": round(m["training_duration_s"], 3), "payload_bytes": m.get("communication_payload_bytes", m.get("raw_data_centralized_bytes"))}
