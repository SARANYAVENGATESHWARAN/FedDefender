import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from threat_engine.risk_score import compute_risk_score, normalize_frequency
from honeypot.policies import risk_level_from_score


def test_benign_traffic_has_low_risk():
    score, factors = compute_risk_score("BENIGN", confidence=0.99, recent_event_count=1)
    assert score < 0.35
    assert risk_level_from_score(score) == "LOW"


def test_dos_high_confidence_has_high_risk():
    score, factors = compute_risk_score("DOS", confidence=0.95, recent_event_count=8, honeypot_evidence_score=1.0)
    assert score > 0.6
    assert risk_level_from_score(score) in ("HIGH", "CRITICAL")


def test_normalize_frequency_caps_at_one():
    assert normalize_frequency(999, cap=10) == 1.0
    assert normalize_frequency(0, cap=10) == 0.0


def test_risk_level_boundaries():
    assert risk_level_from_score(0.0) == "LOW"
    assert risk_level_from_score(0.34) == "LOW"
    assert risk_level_from_score(0.35) == "MEDIUM"
    assert risk_level_from_score(0.6) == "HIGH"
    assert risk_level_from_score(0.85) == "HIGH"  # Phase 2: 3 levels (CRITICAL merged into HIGH)
