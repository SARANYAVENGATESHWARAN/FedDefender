"""
Federated Client Module (Section 8.4).

Receives the current global model, trains it on local data for a defined number of epochs, and returns model
updates + training metadata WITHOUT transmitting raw records.
"""
import time
from dataclasses import dataclass, field
from typing import Any, Dict

from ml.model import clone_with_weights, local_train, evaluate, get_weights, payload_nbytes


@dataclass
class ModelUpdate:
    client_id: str
    round_id: int
    sample_count: int
    coefs: list
    intercepts: list
    local_train_metrics: Dict[str, Any] = field(default_factory=dict)
    local_val_metrics: Dict[str, Any] = field(default_factory=dict)
    validation_status: str = "PENDING"
    local_test_metrics: Dict[str, Any] = field(default_factory=dict)
    train_duration_s: float = 0.0
    payload_bytes: int = 0
    update_norm: float = 0.0
    clipped: bool = False


def run_local_round(client_id, round_id, base_model, global_coefs, global_intercepts,
                    split_data, epochs=3):
    """Execute one federated round on a single client (Section 9.1 steps 2-4)."""
    t0 = time.perf_counter()
    local_model = clone_with_weights(base_model, global_coefs, global_intercepts)
    local_model = local_train(local_model, split_data.X_train, split_data.y_train, epochs=epochs)
    duration = time.perf_counter() - t0

    coefs, intercepts = get_weights(local_model)
    update = ModelUpdate(
        client_id=client_id, round_id=round_id, sample_count=split_data.n_train,
        coefs=coefs, intercepts=intercepts,
        local_train_metrics=evaluate(local_model, split_data.X_train, split_data.y_train),
        local_val_metrics=evaluate(local_model, split_data.X_val, split_data.y_val),
        local_test_metrics=evaluate(local_model, split_data.X_test, split_data.y_test),
        validation_status="VALID", train_duration_s=duration,
        payload_bytes=payload_nbytes(coefs, intercepts),
    )
    return update, local_model
