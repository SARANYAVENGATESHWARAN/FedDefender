"""
Threat Detection and Risk Module (Section 8.6) / Risk Scoring Concept (Section 15):

  Risk = w1*(Model Confidence) + w2*(Event Frequency) + w3*(Attack Severity) + w4*(Honeypot Evidence)

Weights, thresholds, severity map and frequency cap are configurable (configs/config.yaml -> risk_engine).
Categories: score < medium -> LOW, < high -> MEDIUM, else HIGH (Phase 1 had a 4th level, CRITICAL; merged into HIGH).
Every score is returned with the exact per-factor contributions that sum to it (explainability).
"""
SEVERITY_BY_CLASS = {"BENIGN": 0.0, "PROBE": 0.4, "WEB_ATTACK": 0.6, "BRUTE_FORCE": 0.7, "DOS": 0.9}
DEFAULT_WEIGHTS = {"confidence": 0.35, "frequency": 0.20, "severity": 0.30, "honeypot_evidence": 0.15}
DEFAULT_THRESHOLDS = {"medium": 0.35, "high": 0.60}
LEVEL_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}


def risk_level_from_score(score: float, thresholds=None) -> str:
    t = thresholds or DEFAULT_THRESHOLDS
    if score < t["medium"]:
        return "LOW"
    if score < t["high"]:
        return "MEDIUM"
    return "HIGH"


def severity_label(severity: float) -> str:
    """Threat severity of the attack CATEGORY itself (independent of confidence/frequency)."""
    if severity <= 0:
        return "NONE"
    if severity < 0.5:
        return "LOW"
    if severity < 0.8:
        return "MEDIUM"
    return "HIGH"


def normalize_frequency(recent_event_count, cap=10):
    return min(max(recent_event_count, 0), cap) / cap


def compute_risk_score(predicted_class, confidence, recent_event_count, honeypot_evidence_score=0.0,
                       weights=None, thresholds=None, severity_map=None, frequency_cap=10):
    """Returns (score in [0,1], factors dict). factors['contributions'] sum to factors['raw_total']."""
    w = weights or DEFAULT_WEIGHTS
    sev_map = severity_map or SEVERITY_BY_CLASS
    confidence = min(max(float(confidence), 0.0), 1.0)
    severity = sev_map.get(predicted_class, 0.5)
    frequency = normalize_frequency(recent_event_count, frequency_cap)
    conf_component = confidence if predicted_class != "BENIGN" else 0.0
    hp = min(max(float(honeypot_evidence_score), 0.0), 1.0)

    contributions = {
        "confidence": w["confidence"] * conf_component,
        "frequency": w["frequency"] * frequency,
        "severity": w["severity"] * severity,
        "honeypot_evidence": w["honeypot_evidence"] * hp,
    }
    raw_total = sum(contributions.values())
    score = max(0.0, min(1.0, raw_total))
    level = risk_level_from_score(score, thresholds)
    parts = ", ".join(f"{k}={v:.3f}" for k, v in contributions.items())
    factors = {
        "model_confidence": round(conf_component, 3), "event_frequency": round(frequency, 3),
        "attack_severity": round(severity, 3), "honeypot_evidence": round(hp, 3), "weights": dict(w),
        "contributions": {k: round(v, 4) for k, v in contributions.items()},
        "raw_total": round(raw_total, 4), "risk_score": round(score, 4), "risk_level": level,
        "thresholds": dict(thresholds or DEFAULT_THRESHOLDS),
        "explanation": (f"{predicted_class} (confidence {confidence:.2f}) -> {parts}; total {score:.3f} => {level} "
                        f"[MEDIUM>={(thresholds or DEFAULT_THRESHOLDS)['medium']}, HIGH>={(thresholds or DEFAULT_THRESHOLDS)['high']}]"),
    }
    return score, factors
