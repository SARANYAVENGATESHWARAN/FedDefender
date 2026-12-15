"""
Intrusion Detection prediction engine (Module 2.3).

record (dict) -> schema validation -> vectorise -> federated-scaler transform -> latest GLOBAL model ->
class + confidence + benign/malicious. Predictions always come from the trained model; there is no
hard-coded or fallback result. If no trained global model exists, ModelNotReadyError is raised.
"""
from __future__ import annotations

import time

import numpy as np

from clients.inference import infer_event
from data.schema import DataValidationError  # noqa: F401  (re-exported for callers)


class ModelNotReadyError(RuntimeError):
    pass


class IntrusionDetector:
    def __init__(self, schema, scaler_params, model_provider):
        """model_provider() -> (model, version, trained: bool)"""
        self.schema, self.scaler, self.model_provider = schema, scaler_params, model_provider

    def preprocess(self, record: dict) -> np.ndarray:
        x = self.schema.vectorize_record(record)          # raises DataValidationError on bad input
        return self.scaler.transform(x.reshape(1, -1))[0]

    def predict(self, record: dict) -> dict:
        model, version, trained = self.model_provider()
        if model is None or not trained:
            raise ModelNotReadyError("No trained global model is available yet. Run federated training first.")
        t0 = time.perf_counter()
        x = self.preprocess(record)
        pred = infer_event(model, x)
        pred.update({"model_version": version, "inference_ms": round((time.perf_counter() - t0) * 1000, 3),
                     "traffic_class": "MALICIOUS" if pred["is_attack"] else "BENIGN"})
        return pred

    def predict_batch(self, records):
        return [self.predict(r) for r in records]
