"""
Honeypot adaptive decision logic (Section 10.1 / 10.2). Decides WHICH action/profile; it never opens a port.

  LOW                    -> MONITOR  (no honeypot)
  MEDIUM                 -> PREPARE  (stage a matching decoy; not yet exposed to the source)
  HIGH                   -> ACTIVATE (simulated decoy interaction)
  HIGH + repeated source -> ROTATE   (only from an ACTIVE/ROTATED honeypot, capped by max_rotations)

Profile choice honours trigger_categories, risk_suitability, enabled flag and priority.
"""
import json
from pathlib import Path

from threat_engine.risk_score import risk_level_from_score  # noqa: F401  (re-exported; Phase 1 import path)

PROFILES_PATH = Path(__file__).resolve().parent / "profiles" / "profiles.json"
RISK_LEVELS = ["LOW", "MEDIUM", "HIGH"]
_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 2}
_REQUIRED = ("service", "banner", "port", "trigger_categories")


def load_profiles(path=None):
    with open(path or PROFILES_PATH, encoding="utf-8") as f:
        profiles = json.load(f)
    for name, p in profiles.items():
        missing = [k for k in _REQUIRED if k not in p]
        if missing:
            raise ValueError(f"honeypot profile {name} is missing {missing}")
        p.setdefault("risk_suitability", ["MEDIUM", "HIGH"])
        p.setdefault("activation_policy", {"prepare_at": "MEDIUM", "activate_at": "HIGH"})
        p.setdefault("priority", 100)
        p.setdefault("enabled", True)
        p["simulated"] = True        # Phase 2: only simulated decoys exist
    return profiles


def select_decoy_profile(attack_category, profiles, risk_level=None, exclude=None):
    """Best-matching enabled profile (lowest priority number). Returns (name, profile) or (None, None)
    when `exclude` leaves no alternative. Without exclusions, falls back to GENERIC_DECOY."""
    exclude = set(exclude or [])
    level = "HIGH" if risk_level == "CRITICAL" else risk_level
    cands = [(p.get("priority", 100), n, p) for n, p in profiles.items()
             if p.get("enabled", True) and n not in exclude and attack_category in p["trigger_categories"]
             and (level is None or level in p.get("risk_suitability", RISK_LEVELS))]
    if cands:
        _, n, p = sorted(cands, key=lambda t: (t[0], t[1]))[0]
        return n, p
    if exclude:
        return None, None
    return "GENERIC_DECOY", profiles["GENERIC_DECOY"]


def decide_action(risk_level, attack_category, repeated_offender, profiles, existing_state="UNKNOWN",
                  rotations=0, max_rotations=3, current_profile=None):
    """
    existing_state: state of this source's honeypot - "NONE", "PREPARED", "ACTIVE", "ROTATED", or "UNKNOWN"
    (legacy callers that do not track state). Returns dict(action, profile_name, profile, reason, port_only).
    """
    out = lambda a, n=None, p=None, r="", po=False: {"action": a, "profile_name": n, "profile": p, "reason": r, "port_only": po}
    level = "HIGH" if risk_level == "CRITICAL" else risk_level
    if level == "LOW":
        return out("MONITOR", r="risk LOW: observe only")
    name, profile = select_decoy_profile(attack_category, profiles, risk_level=level)
    if name is None:
        return out("MONITOR", r="no enabled profile suits this category/risk")
    pol = profile.get("activation_policy", {})
    if _RANK[level] < _RANK[pol.get("prepare_at", "MEDIUM")]:
        return out("MONITOR", r="risk below profile prepare threshold")
    if _RANK[level] < _RANK[pol.get("activate_at", "HIGH")]:
        return out("PREPARE", name, profile, "risk MEDIUM: stage decoy, do not expose")

    can_rotate = repeated_offender and existing_state in ("ACTIVE", "ROTATED", "UNKNOWN")
    if can_rotate and rotations >= max_rotations:
        return out("ACTIVATE", name, profile, f"repeated source but rotation cap ({max_rotations}) reached")
    if can_rotate:
        if current_profile:
            alt_name, alt = select_decoy_profile(attack_category, profiles, risk_level=level, exclude=[current_profile])
            if alt_name is None:
                return out("ROTATE", current_profile, profiles[current_profile], "repeated source: re-key same profile (new port/banner)", True)
            return out("ROTATE", alt_name, alt, "repeated source: rotate to alternate profile")
        return out("ROTATE", name, profile, "repeated source: rotate")
    return out("ACTIVATE", name, profile, "risk HIGH: activate simulated decoy")
