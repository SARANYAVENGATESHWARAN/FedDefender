"""
Honeypot state machine. MONITOR (no honeypot) -> PREPARE (PREPARED) -> ACTIVATE (ACTIVE) -> ROTATE (ROTATED -> ACTIVE).

None -> PREPARED -> ACTIVE <-> ROTATED ; any live state -> DEACTIVATED (terminal).
Every transition is validated and recorded with a reason and the triggering event.
"""
from __future__ import annotations

from datetime import datetime, timezone

STATES = ("PREPARED", "ACTIVE", "ROTATED", "DEACTIVATED")
VALID_TRANSITIONS = {
    None: {"PREPARED"},
    "PREPARED": {"ACTIVE", "DEACTIVATED"},
    "ACTIVE": {"ROTATED", "DEACTIVATED"},
    "ROTATED": {"ACTIVE", "DEACTIVATED"},
    "DEACTIVATED": set(),
}


class InvalidTransition(Exception):
    pass


def check_transition(from_state, to_state):
    if to_state not in VALID_TRANSITIONS.get(from_state, set()):
        raise InvalidTransition(f"invalid honeypot transition {from_state} -> {to_state}")


def transition_record(honeypot_id, client_id, from_state, to_state, reason, trigger_event_id=None):
    return {"honeypot_id": honeypot_id, "client_id": client_id, "from_state": from_state, "to_state": to_state,
            "reason": reason, "trigger_event_id": trigger_event_id,
            "timestamp": datetime.now(timezone.utc).isoformat()}
