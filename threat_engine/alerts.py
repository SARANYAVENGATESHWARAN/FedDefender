"""Alert management: generation, identifiers, history, status lifecycle, de-duplication per event."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from threat_engine.risk_score import LEVEL_RANK

STATUSES = ("OPEN", "ACKNOWLEDGED", "RESOLVED")
_NEXT = {"OPEN": {"ACKNOWLEDGED", "RESOLVED"}, "ACKNOWLEDGED": {"RESOLVED"}, "RESOLVED": set()}


class AlertManager:
    def __init__(self, min_level="HIGH", max_alerts=5000):
        self.min_level = min_level
        self.max_alerts = max_alerts
        self.alerts = []                 # chronological history
        self._by_event = {}              # event_id -> alert  (no duplicate alerts for one event)
        self._by_id = {}

    def should_alert(self, risk_level) -> bool:
        return LEVEL_RANK[risk_level] >= LEVEL_RANK[self.min_level]

    def create_for_event(self, event):
        """Returns the alert (new or existing) when the event qualifies, else None."""
        if not self.should_alert(event["risk_level"]):
            return None
        if event["event_id"] in self._by_event:
            return self._by_event[event["event_id"]]
        now = datetime.now(timezone.utc).isoformat()
        alert = {
            "alert_id": f"alrt-{uuid.uuid4().hex[:8]}", "event_id": event["event_id"], "client_id": event["client_id"],
            "level": event["risk_level"], "severity": event.get("threat_severity"), "status": "OPEN",
            "timestamp": now, "updated_at": now, "source_indicator": event["source_indicator"],
            "attack_category": event["prediction"], "data_origin": event.get("data_origin"),
            "message": (f"{event['prediction']} detected from {event['source_indicator']} "
                        f"(confidence={event['confidence']:.2f}, risk={event['risk_score']:.2f})"),
            "explanation": event["risk_factors"]["explanation"],
            "history": [{"status": "OPEN", "timestamp": now, "actor": "system"}],
        }
        self.alerts.append(alert)
        self._by_event[event["event_id"]] = alert
        self._by_id[alert["alert_id"]] = alert
        if len(self.alerts) > self.max_alerts:
            old = self.alerts.pop(0)
            self._by_id.pop(old["alert_id"], None)
            self._by_event.pop(old["event_id"], None)
        return alert

    def update_status(self, alert_id, status, actor="analyst"):
        alert = self._by_id.get(alert_id)
        if alert is None:
            raise KeyError(alert_id)
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        if status not in _NEXT[alert["status"]]:
            raise ValueError(f"invalid alert transition {alert['status']} -> {status}")
        now = datetime.now(timezone.utc).isoformat()
        alert["status"], alert["updated_at"] = status, now
        alert["history"].append({"status": status, "timestamp": now, "actor": actor})
        return alert

    def get(self, alert_id):
        return self._by_id.get(alert_id)

    def list(self, status=None, level=None, client_id=None, limit=100):
        out = [a for a in self.alerts if (status is None or a["status"] == status)
               and (level is None or a["level"] == level) and (client_id is None or a["client_id"] == client_id)]
        return out[-limit:]

    def counts(self):
        c = {s: 0 for s in STATUSES}
        for a in self.alerts:
            c[a["status"]] += 1
        return c
