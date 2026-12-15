"""
Model Registry (Section 8.5 / 16): tracks global model versions and
round metadata for reproducibility (Section 8.10 / 19 Reproducibility).
"""
import pickle
from datetime import datetime, timezone


class ModelRegistry:
    def __init__(self):
        self.versions = {}  # version -> {"model":..., "created_at":..., "metrics":...}
        self.current_version = 0

    def register(self, model, metrics=None, round_id=None):
        self.current_version += 1
        self.versions[self.current_version] = {
            "model": pickle.dumps(model),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "metrics": metrics or {},
            "round_id": round_id,
        }
        return self.current_version

    def get(self, version=None):
        v = version or self.current_version
        entry = self.versions.get(v)
        if entry is None:
            return None
        return pickle.loads(entry["model"])

    def latest_version(self):
        return self.current_version

    def history(self):
        return [
            {"version": v, "created_at": e["created_at"], "metrics": e["metrics"], "round_id": e["round_id"]}
            for v, e in sorted(self.versions.items())
        ]
