import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from honeypot.policies import load_profiles, decide_action, select_decoy_profile
from honeypot.controller import HoneypotController


def test_low_risk_only_monitors():
    profiles = load_profiles()
    decision = decide_action("LOW", "PROBE", repeated_offender=False, profiles=profiles)
    assert decision["action"] == "MONITOR"
    assert decision["profile_name"] is None


def test_medium_risk_prepares_matching_profile():
    profiles = load_profiles()
    decision = decide_action("MEDIUM", "WEB_ATTACK", repeated_offender=False, profiles=profiles)
    assert decision["action"] == "PREPARE"
    assert decision["profile_name"] == "HTTP_DECOY"


def test_high_risk_activates_matching_profile():
    profiles = load_profiles()
    decision = decide_action("HIGH", "BRUTE_FORCE", repeated_offender=False, profiles=profiles)
    assert decision["action"] == "ACTIVATE"
    assert decision["profile_name"] == "SSH_DECOY"


def test_repeated_offender_rotates():
    profiles = load_profiles()
    decision = decide_action("HIGH", "BRUTE_FORCE", repeated_offender=True, profiles=profiles)
    assert decision["action"] == "ROTATE"


def test_select_decoy_profile_falls_back_to_generic():
    profiles = load_profiles()
    name, profile = select_decoy_profile("UNKNOWN_CATEGORY", profiles)
    assert name == "GENERIC_DECOY"


def test_controller_creates_honeypot_and_logs_telemetry():
    hc = HoneypotController()
    result = hc.handle_security_event("enterprise-A", "1.2.3.4", "BRUTE_FORCE", risk_score=0.9)
    assert result["action"] in ("ACTIVATE", "ROTATE")
    assert result["honeypot"] is not None
    assert len(hc.telemetry) == 1


def test_controller_rotates_on_repeated_offender():
    hc = HoneypotController()
    hc.handle_security_event("enterprise-A", "1.2.3.4", "BRUTE_FORCE", risk_score=0.9)
    hc.handle_security_event("enterprise-A", "1.2.3.4", "BRUTE_FORCE", risk_score=0.9)
    third = hc.handle_security_event("enterprise-A", "1.2.3.4", "BRUTE_FORCE", risk_score=0.9)
    assert third["action"] == "ROTATE"
