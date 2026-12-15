"""
Event processing pipeline (Section 14, steps 9-15):
detection result -> repeated-suspicious-activity tracking -> risk score + explanation -> security event ->
alert (if configured level reached) -> honeypot controller.

`process()` keeps the Phase 1 signature (model + feature row). `process_prediction()` is the Phase 2 entry point
used by the integrated framework (prediction already produced by the IntrusionDetector).
"""
from __future__ import annotations

import time
import uuid
from collections import deque
from datetime import datetime, timezone

from clients.inference import infer_event
from threat_engine.alerts import AlertManager
from threat_engine.risk_score import (DEFAULT_THRESHOLDS, DEFAULT_WEIGHTS, SEVERITY_BY_CLASS, compute_risk_score,
                                      risk_level_from_score, severity_label)

DEFAULT_RISK_CFG = {
    "weights": DEFAULT_WEIGHTS, "thresholds": DEFAULT_THRESHOLDS, "frequency_cap": 10,
    "frequency_window_seconds": 600, "alert_min_level": "HIGH", "max_events": 5000,
    "severity_by_class": SEVERITY_BY_CLASS,
}


class EventProcessor:
    def __init__(self, honeypot_controller, risk_threshold=None, config=None, alert_manager=None, clock=time.time):
        cfg = dict(DEFAULT_RISK_CFG)
        cfg.update(config or {})
        self.cfg = cfg                      # `risk_threshold` (Phase 1 arg) is accepted but no longer used
        self.honeypot_controller = honeypot_controller
        self.alert_manager = alert_manager or AlertManager(cfg["alert_min_level"], cfg["max_alerts"] if "max_alerts" in cfg else cfg["max_events"])
        self.clock = clock
        self._suspicious = {}            # (client, source) -> deque of timestamps (sliding window)
        self.events_log = []

    @property
    def alerts(self):
        return self.alert_manager.alerts

    # ------------------------------------------------------------------ helpers
    def _recent_count(self, key, add=False):
        now, win = self.clock(), self.cfg["frequency_window_seconds"]
        dq = self._suspicious.setdefault(key, deque())
        while dq and now - dq[0] > win:
            dq.popleft()
        if add:
            dq.append(now)
        return len(dq)

    def repeated_sources(self, min_count=2):
        return [{"client_id": k[0], "source_indicator": k[1], "recent_suspicious_events": self._recent_count(k)}
                for k in list(self._suspicious) if self._recent_count(k) >= min_count]

    # --------------------------------------------------------------------- API
    def process(self, client_id, model, feature_row, source_indicator="unknown"):
        """Phase 1 compatible entry: infers with `model`, then processes. Returns (event, honeypot_result)."""
        return self.process_prediction(client_id, infer_event(model, feature_row), source_indicator)

    def process_prediction(self, client_id, prediction, source_indicator="unknown", flow_features=None,
                           data_origin="SIMULATED", model_version=None):
        key = (client_id, source_indicator)
        # Only SUSPICIOUS predictions count towards repeated-activity frequency (benign traffic does not).
        recent = self._recent_count(key, add=prediction["is_attack"]) if prediction["is_attack"] else self._recent_count(key)
        hp_evidence = 1.0 if self.honeypot_controller.has_evidence(client_id, source_indicator) else 0.0
        score, factors = compute_risk_score(
            prediction["predicted_class"], prediction["confidence"], recent, hp_evidence,
            weights=self.cfg["weights"], thresholds=self.cfg["thresholds"],
            severity_map=self.cfg["severity_by_class"], frequency_cap=self.cfg["frequency_cap"])
        level = risk_level_from_score(score, self.cfg["thresholds"])
        sev = self.cfg["severity_by_class"].get(prediction["predicted_class"], 0.5)

        event_id = f"evt-{uuid.uuid4().hex[:8]}"
        event = {
            "event_id": event_id, "client_id": client_id, "timestamp": datetime.now(timezone.utc).isoformat(),
            "source_indicator": source_indicator, "prediction": prediction["predicted_class"],
            "confidence": round(prediction["confidence"], 3), "is_attack": prediction["is_attack"],
            "risk_score": round(score, 3), "risk_level": level, "risk_factors": factors,
            "attack_severity": sev, "threat_severity": severity_label(sev),
            "repeated_suspicious_events": recent, "data_origin": data_origin, "model_version": model_version,
            "honeypot_action": "MONITOR", "honeypot_event_id": None, "alert_id": None,
        }

        # Every attack prediction is forwarded; the honeypot POLICY decides MONITOR/PREPARE/ACTIVATE/ROTATE from the risk level.
        if prediction["is_attack"]:
            hp_result = self.honeypot_controller.handle_security_event(
                client_id, source_indicator, prediction["predicted_class"], score,
                event_id=event_id, flow_features=flow_features, data_origin=data_origin,
                context={"confidence": prediction["confidence"], "risk_level": level})
            event["honeypot_action"] = hp_result["action"]
            if hp_result.get("interaction"):
                event["honeypot_event_id"] = hp_result["interaction"]["event_id"]
        else:
            hp_result = None

        alert = self.alert_manager.create_for_event(event)
        if alert:
            event["alert_id"] = alert["alert_id"]

        self.events_log.append(event)
        if len(self.events_log) > self.cfg["max_events"]:
            self.events_log.pop(0)
        return event, hp_result
