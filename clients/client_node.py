"""
An enterprise client node: owns its private split, trains independently, keeps its own history/status, and is
the ONLY object that ever touches its raw/training rows. The server receives ModelUpdate objects only.
"""
from __future__ import annotations

from datetime import datetime, timezone

from clients.local_training import run_local_round

STATUSES = ("IDLE", "TRAINING", "SUBMITTED", "REJECTED", "NO_DATA", "NOT_SELECTED")


class ClientNode:
    def __init__(self, client_id, split, emphasis=None):
        self.client_id = client_id
        self.split = split
        self.emphasis = list(emphasis or [])
        self.status = "IDLE" if split.n_train > 0 else "NO_DATA"
        self.history = []              # one dict per participated round
        self.last_seen = None
        self.model_version_seen = 0

    def train_round(self, round_id, base_model, global_coefs, global_intercepts, epochs, model_version=0):
        self.status, self.model_version_seen = "TRAINING", model_version
        update, _ = run_local_round(self.client_id, round_id, base_model, global_coefs, global_intercepts,
                                    self.split, epochs=epochs)
        self.last_seen = datetime.now(timezone.utc).isoformat()
        return update

    def record_outcome(self, round_id, update, status, reason=None):
        self.status = status
        self.history.append({
            "round_id": round_id, "status": status, "reason": reason, "sample_count": update.sample_count,
            "train_metrics": _brief(update.local_train_metrics), "val_metrics": _brief(update.local_val_metrics),
            "test_metrics": _brief(update.local_test_metrics), "train_duration_s": round(update.train_duration_s, 4),
            "payload_bytes": update.payload_bytes, "update_norm": round(update.update_norm, 4), "clipped": update.clipped,
        })

    def add_training_sample(self, x_scaled, y, sample_hash, provenance) -> bool:
        """Append ONE already-validated, already-scaled row to the local training set. Rejects duplicates."""
        import numpy as np
        if sample_hash in self.split.enriched_hashes:
            return False
        self.split.X_train = np.vstack([self.split.X_train, np.asarray(x_scaled, dtype=np.float32).reshape(1, -1)])
        self.split.y_train = np.concatenate([self.split.y_train, [int(y)]])
        self.split.n_train = len(self.split.X_train)
        self.split.n_enriched += 1
        self.split.enriched_hashes.add(sample_hash)
        self.split.provenance.append(provenance)
        return True

    def summary(self):
        return {"client_id": self.client_id, "status": self.status, "emphasis": self.emphasis,
                "n_train": self.split.n_train, "n_val": len(self.split.X_val), "n_test": len(self.split.X_test),
                "n_enriched": self.split.n_enriched, "rounds_participated": len(self.history),
                "last_seen": self.last_seen, "model_version_seen": self.model_version_seen}


def _brief(m):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in (m or {}).items() if k != "confusion_matrix"}
