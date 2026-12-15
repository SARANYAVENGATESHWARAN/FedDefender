"""
Honeypot telemetry -> local training data feedback loop (Module 6 / 5.5).

Design decision (documented): simulated honeypot session statistics (bytes, duration, command counts) are NOT in
the units of the IDS feature space, so injecting them as features would corrupt the training data (this was the
Phase 1 approach, audit B7). Instead the honeypot interaction acts as CONFIRMATION of hostile behaviour for the
FLAGGED FLOW, and that flow's own IDS-schema feature vector (validated by the same FeatureSchema used for
training) is added, labelled with the confirmed class, to the owning client's local training set.

Eligibility (all configurable): attack label (never BENIGN), model confidence >= min_confidence, risk level >=
min_risk_level, honeypot confirmation present, valid features, not a duplicate, per-client cap not reached.
Simulated confirmations are recorded as such; a real deployment would need real observations.
"""
from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone

import numpy as np

from data.schema import DataValidationError
from threat_engine.risk_score import LEVEL_RANK


class FeedbackManager:
    def __init__(self, clients, schema, encoder, scaler, config):
        self.clients, self.schema, self.encoder, self.scaler = clients, schema, encoder, scaler
        self.cfg = config
        self.ledger = []
        self.processed = set()

    def extract_training_row(self, tel):
        """telemetry event -> (raw record dict, class label). Raises DataValidationError if unusable."""
        if not tel.get("flow_features"):
            raise DataValidationError(["telemetry has no flow features"])
        record = self.schema.validate_record(tel["flow_features"])
        label = tel["attack_category"]
        self.encoder.transform([label])           # unknown label -> ValueError
        return record, label

    def _entry(self, tel, status, reason, label=None, sample_hash=None, n_after=None):
        e = {"enrichment_id": f"enr-{uuid.uuid4().hex[:8]}", "timestamp": datetime.now(timezone.utc).isoformat(),
             "client_id": tel["client_id"], "telemetry_event_id": tel["event_id"], "security_event_id": tel["security_event_id"],
             "label": label or tel.get("attack_category"), "status": status, "reason": reason, "sample_hash": sample_hash,
             "n_train_after": n_after, "flow_origin": tel.get("flow_origin"), "confirmation_type": tel.get("observation_type")}
        self.ledger.append(e)
        return e

    def process_telemetry(self, tel):
        c = self.cfg
        if tel["event_id"] in self.processed:
            return None
        self.processed.add(tel["event_id"])
        node = self.clients.get(tel["client_id"])
        if node is None:
            return self._entry(tel, "REJECTED", "UNKNOWN_CLIENT")
        label = tel["attack_category"]
        ctx = tel.get("context") or {}
        if label == "BENIGN":
            return self._entry(tel, "REJECTED", "BENIGN_LABEL_NOT_ELIGIBLE")
        if c.get("require_honeypot_confirmation", True) and tel.get("observation_type") != "SIMULATED_INTERACTION":
            return self._entry(tel, "REJECTED", "NO_HONEYPOT_CONFIRMATION")
        if ctx.get("confidence", 0.0) < c["min_confidence"]:
            return self._entry(tel, "REJECTED", "LOW_CONFIDENCE")
        if LEVEL_RANK.get(tel.get("risk_level"), -1) < LEVEL_RANK[c["min_risk_level"]]:
            return self._entry(tel, "REJECTED", "RISK_BELOW_MINIMUM")
        if node.split.n_enriched >= c["max_enriched_per_client"]:
            return self._entry(tel, "REJECTED", "CLIENT_CAP_REACHED")
        try:
            record, label = self.extract_training_row(tel)
        except (DataValidationError, ValueError) as e:
            return self._entry(tel, "REJECTED", f"INVALID_FEATURES: {e}")
        x = self.scaler.transform(self.schema.vectorize_record(record).reshape(1, -1))[0]
        y = int(self.encoder.transform([label])[0])
        h = hashlib.sha256((tel["client_id"] + label).encode() + np.round(x, 5).tobytes()).hexdigest()[:20]
        prov = {"telemetry_event_id": tel["event_id"], "security_event_id": tel["security_event_id"], "flow_origin": tel.get("flow_origin"),
                "confirmation": "SIMULATED_HONEYPOT_INTERACTION", "timestamp": datetime.now(timezone.utc).isoformat()}
        if not node.add_training_sample(x, y, h, prov):
            return self._entry(tel, "REJECTED", "DUPLICATE_SAMPLE", label, h)
        return self._entry(tel, "ACCEPTED", "ENRICHED", label, h, node.split.n_train)

    def enrich_pending(self, controller, client_id=None):
        out = []
        for tel in controller.telemetry:
            if client_id and tel["client_id"] != client_id:
                continue
            e = self.process_telemetry(tel)
            if e:
                out.append(e)
        return out

    def summary(self):
        acc = [e for e in self.ledger if e["status"] == "ACCEPTED"]
        rej = {}
        for e in self.ledger:
            if e["status"] == "REJECTED":
                rej[e["reason"].split(":")[0]] = rej.get(e["reason"].split(":")[0], 0) + 1
        return {"accepted": len(acc), "rejected": sum(rej.values()), "rejected_by_reason": rej,
                "by_client": {cid: n.split.n_enriched for cid, n in self.clients.items()}}
