"""
Dynamic Honeypot Controller + Telemetry (Section 8.7 / 8.8) - SIMULATED, in-process, safe by construction.

Safety (Section 10.3): this controller never opens a network listener, never runs a vulnerable service and
never sends traffic. "Interactions" are generated records, tagged observation_type=SIMULATED_INTERACTION so
they can never be confused with real observations. A real honeypot (e.g. Cowrie) is deliberately NOT supported;
it would require an isolated, authorised lab network.
"""
from __future__ import annotations

import random
import time
import uuid
from datetime import datetime, timezone

from honeypot.lifecycle import InvalidTransition, check_transition, transition_record
from honeypot.policies import decide_action, load_profiles
from threat_engine.risk_score import DEFAULT_THRESHOLDS, risk_level_from_score


class Honeypot:
    def __init__(self, honeypot_id, client_id, profile_name, profile, log):
        self.honeypot_id, self.client_id = honeypot_id, client_id
        self.profile_name, self.profile = profile_name, dict(profile)
        self.state = None
        self.created_at = self.updated_at = datetime.now(timezone.utc).isoformat()
        self.last_activity_ts = time.time()
        self.events, self.rotations = [], []
        self._log = log

    @property
    def rotation_count(self):
        return len(self.rotations)

    def transition(self, to_state, reason, trigger_event_id=None):
        check_transition(self.state, to_state)          # raises InvalidTransition
        self._log.append(transition_record(self.honeypot_id, self.client_id, self.state, to_state, reason, trigger_event_id))
        self.state = to_state
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self):
        return {"honeypot_id": self.honeypot_id, "client_id": self.client_id, "profile": self.profile_name,
                "service": self.profile["service"], "port": self.profile["port"], "banner": self.profile["banner"],
                "state": self.state, "created_at": self.created_at, "updated_at": self.updated_at,
                "event_count": len(self.events), "rotation_count": self.rotation_count, "simulated": True}


class HoneypotController:
    def __init__(self, profiles=None, repeated_offender_threshold=2, max_rotations=3, idle_ttl_seconds=3600,
                 risk_thresholds=None, seed=None, clock=time.time, mode="simulated"):
        if mode != "simulated":
            raise ValueError("Only the simulated honeypot mode is implemented (real honeypots are out of scope and "
                             "must never be exposed to the public internet).")
        self.profiles = profiles or load_profiles()
        self.repeated_threshold, self.max_rotations, self.idle_ttl = repeated_offender_threshold, max_rotations, idle_ttl_seconds
        self.thresholds = risk_thresholds or DEFAULT_THRESHOLDS
        self.rng, self.clock = random.Random(seed), clock
        self.honeypots = {}            # honeypot_id -> Honeypot
        self.offender_history = {}     # (client, source) -> number of suspicious events seen
        self.interaction_counts = {}   # (client, source) -> number of simulated honeypot interactions
        self.source_honeypot = {}      # (client, source) -> honeypot_id last used
        self.telemetry = []            # HoneypotEvent dicts (all SIMULATED)
        self.transitions = []          # lifecycle history
        self._evidence = set()

    # ------------------------------------------------------------------ queries
    def has_evidence(self, client_id, source_indicator):
        return (client_id, source_indicator) in self._evidence

    def _repeated_offender(self, client_id, source_indicator):
        return self.interaction_counts.get((client_id, source_indicator), 0) >= self.repeated_threshold

    def repeated_sources(self):
        return [{"client_id": k[0], "source_indicator": k[1], "suspicious_events": n,
                 "honeypot_interactions": self.interaction_counts.get(k, 0)}
                for k, n in self.offender_history.items() if n >= self.repeated_threshold]

    # ------------------------------------------------------------------ main entry
    def handle_security_event(self, client_id, source_indicator, attack_category, risk_score, event_id=None,
                              flow_features=None, data_origin="SIMULATED", context=None):
        level = risk_level_from_score(risk_score, self.thresholds)
        key = (client_id, source_indicator)
        hp = self.honeypots.get(self.source_honeypot.get(key))
        if hp is not None and hp.state == "DEACTIVATED":
            hp = None
        decision = decide_action(level, attack_category, self._repeated_offender(*key), self.profiles,
                                 existing_state=hp.state if hp else "NONE",
                                 rotations=hp.rotation_count if hp else 0, max_rotations=self.max_rotations,
                                 current_profile=hp.profile_name if hp else None)
        self.offender_history[key] = self.offender_history.get(key, 0) + 1
        action = decision["action"]
        result = {"client_id": client_id, "source_indicator": source_indicator, "attack_category": attack_category,
                  "risk_level": level, "action": action, "reason": decision["reason"], "honeypot": None, "interaction": None,
                  "simulated": True}
        if action == "MONITOR":
            return result

        if action == "PREPARE":
            hp = self._get_or_create(client_id, decision["profile_name"], decision["profile"], event_id)
        elif action == "ACTIVATE":
            hp = self._get_or_create(client_id, decision["profile_name"], decision["profile"], event_id)
            if hp.state in ("PREPARED", "ROTATED"):
                hp.transition("ACTIVE", "policy: risk HIGH", event_id)
        elif action == "ROTATE":
            if hp is None:                                  # legacy path: policy without tracked state
                hp = self._get_or_create(client_id, decision["profile_name"], decision["profile"], event_id)
            if hp.state == "PREPARED":
                hp.transition("ACTIVE", "activate before rotation", event_id)
            self._rotate(hp, decision, event_id)

        if action in ("ACTIVATE", "ROTATE"):
            result["interaction"] = self._simulate_interaction(hp, source_indicator, attack_category, risk_score, level,
                                                               event_id, flow_features, data_origin, context)
            self.source_honeypot[key] = hp.honeypot_id
            self.interaction_counts[key] = self.interaction_counts.get(key, 0) + 1
            self._evidence.add(key)
        hp.last_activity_ts = self.clock()
        result["honeypot"] = hp.to_dict()
        return result

    # ------------------------------------------------------------------ lifecycle
    def _get_or_create(self, client_id, profile_name, profile, trigger_event_id=None):
        for hp in self.honeypots.values():
            if hp.client_id == client_id and hp.profile_name == profile_name and hp.state != "DEACTIVATED":
                return hp
        hp = Honeypot(f"hp-{uuid.uuid4().hex[:8]}", client_id, profile_name, profile, self.transitions)
        self.honeypots[hp.honeypot_id] = hp
        hp.transition("PREPARED", "policy: risk MEDIUM or higher", trigger_event_id)
        return hp

    def _rotate(self, hp, decision, trigger_event_id):
        before = {"profile": hp.profile_name, "port": hp.profile["port"], "banner": hp.profile["banner"]}
        hp.transition("ROTATED", decision["reason"], trigger_event_id)
        if decision.get("port_only"):
            new_name, new_profile = hp.profile_name, dict(hp.profile)
        else:
            new_name, new_profile = decision["profile_name"], dict(decision["profile"])
        new_profile["port"] = self.profiles[new_name]["port"] + self.rng.randint(1, 50)   # re-keyed port (simulated)
        hp.profile_name, hp.profile = new_name, new_profile
        hp.rotations.append({"from": before, "to": {"profile": new_name, "port": new_profile["port"], "banner": new_profile["banner"]},
                             "reason": decision["reason"], "trigger_event_id": trigger_event_id,
                             "timestamp": datetime.now(timezone.utc).isoformat()})
        hp.transition("ACTIVE", "rotation complete", trigger_event_id)

    def deactivate(self, honeypot_id, reason="manual"):
        hp = self.honeypots[honeypot_id]
        hp.transition("DEACTIVATED", reason)
        return hp.to_dict()

    def expire_idle(self):
        now, out = self.clock(), []
        for hp in self.honeypots.values():
            if hp.state in ("PREPARED", "ACTIVE", "ROTATED") and now - hp.last_activity_ts > self.idle_ttl:
                hp.transition("DEACTIVATED", "idle TTL expired")
                out.append(hp.honeypot_id)
        return out

    # ------------------------------------------------------------------ telemetry
    def _simulate_interaction(self, hp, source, attack_category, risk_score, risk_level, event_id, flow_features,
                              data_origin, context):
        r = self.rng
        extra = {
            "BRUTE_FORCE": {"login_attempts": r.randint(5, 60), "distinct_usernames": r.randint(1, 8)},
            "WEB_ATTACK": {"http_requests": r.randint(3, 40), "suspicious_payloads": r.randint(1, 10)},
            "DOS": {"connections_opened": r.randint(50, 500), "peak_packets_per_s": r.randint(500, 5000)},
            "PROBE": {"ports_touched": r.randint(5, 80), "services_enumerated": r.randint(1, 6)},
        }.get(attack_category, {})
        ev = {
            "event_id": f"ev-{uuid.uuid4().hex[:8]}", "honeypot_id": hp.honeypot_id, "client_id": hp.client_id,
            "timestamp": datetime.now(timezone.utc).isoformat(), "source_indicator": source,
            "targeted_service": hp.profile["service"], "profile": hp.profile_name,
            "attack_category": attack_category, "event_type": f"{attack_category}_INTERACTION",
            "severity": "HIGH" if attack_category in ("DOS", "BRUTE_FORCE") else "MEDIUM",
            "risk_score": round(risk_score, 3), "risk_level": risk_level,
            "session_stats": {"commands_observed": r.randint(1, 8), "duration_seconds": round(r.uniform(2, 60), 2),
                              "bytes_exchanged": r.randint(200, 5000), **extra},
            "observation_type": "SIMULATED_INTERACTION",   # never a real observation
            "flow_origin": data_origin,                    # origin of the flagged FLOW (SIMULATED / DATASET_REPLAY / OBSERVED)
            "security_event_id": event_id,
            "flow_features": dict(flow_features) if flow_features else None,
            "context": dict(context or {}),
        }
        hp.events.append(ev)
        self.telemetry.append(ev)
        return ev

    def telemetry_for_event(self, security_event_id):
        return [e for e in self.telemetry if e["security_event_id"] == security_event_id]

    def eligible_training_features(self, attack_category):
        """LEGACY (Phase 1): aggregate telemetry into one pseudo feature row. Superseded by honeypot.feedback,
        which uses the real flagged flow's features instead of mixing telemetry units into feature space."""
        recent = [e for e in self.telemetry if e["event_type"].startswith(attack_category)]
        if not recent:
            return None
        n = len(recent)
        return {"flow_duration": sum(e["session_stats"]["duration_seconds"] for e in recent) / n,
                "fwd_bytes": sum(e["session_stats"]["bytes_exchanged"] for e in recent) / n,
                "conn_repeat_count": n, "unique_dst_ports": 1,
                "payload_entropy": sum(e["session_stats"]["commands_observed"] for e in recent) / n / 2.0,
                "label": attack_category}

    def list_honeypots(self):
        return [hp.to_dict() for hp in self.honeypots.values()]

    def list_events(self, limit=100):
        return self.telemetry[-limit:]

    def list_transitions(self, limit=200):
        return self.transitions[-limit:]

    def rotation_history(self):
        return [{"honeypot_id": hp.honeypot_id, "client_id": hp.client_id, **rot}
                for hp in self.honeypots.values() for rot in hp.rotations]

    def lifecycle_summary(self):
        states = {}
        for hp in self.honeypots.values():
            states[hp.state] = states.get(hp.state, 0) + 1
        return {"honeypots": len(self.honeypots), "by_state": states, "transitions": len(self.transitions),
                "rotations": sum(h.rotation_count for h in self.honeypots.values()),
                "telemetry_events": len(self.telemetry), "mode": "simulated"}
