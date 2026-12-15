import pytest

from core.settings import ConfigError, load_config
from honeypot.controller import HoneypotController
from threat_engine.alerts import AlertManager
from threat_engine.event_processor import EventProcessor
from threat_engine.risk_score import compute_risk_score, risk_level_from_score, severity_label


def pred(cls="BRUTE_FORCE", conf=0.95):
    return {"predicted_class": cls, "confidence": conf, "is_attack": cls != "BENIGN", "class_probabilities": {cls: conf}}


class Clock:
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t


def test_explanation_matches_formula_exactly():
    s, f = compute_risk_score("DOS", 0.8, 5, 1.0)
    w = f["weights"]
    expected = w["confidence"] * 0.8 + w["frequency"] * 0.5 + w["severity"] * 0.9 + w["honeypot_evidence"] * 1.0
    assert s == pytest.approx(expected) == pytest.approx(f["raw_total"], abs=1e-4)
    assert sum(f["contributions"].values()) == pytest.approx(f["raw_total"], abs=1e-3)
    assert f["risk_level"] == risk_level_from_score(s) == "HIGH"
    assert "DOS" in f["explanation"] and "HIGH" in f["explanation"]


def test_weights_and_thresholds_are_configurable():
    w = {"confidence": 0.0, "frequency": 0.0, "severity": 1.0, "honeypot_evidence": 0.0}
    s, f = compute_risk_score("PROBE", 0.1, 0, 0, weights=w)
    assert s == pytest.approx(0.4)
    assert risk_level_from_score(0.4, {"medium": 0.2, "high": 0.3}) == "HIGH" and risk_level_from_score(0.4) == "MEDIUM"
    _, f2 = compute_risk_score("PROBE", 0.1, 0, 0, weights=w, thresholds={"medium": 0.2, "high": 0.3})
    assert f2["risk_level"] == "HIGH"


def test_config_rejects_bad_weights_and_thresholds():
    with pytest.raises(ConfigError):
        load_config(overrides={"risk_engine": {"weights": {"confidence": 0.5, "frequency": 0.5, "severity": 0.5, "honeypot_evidence": 0.0}}})
    with pytest.raises(ConfigError):
        load_config(overrides={"risk_engine": {"thresholds": {"medium": 0.7, "high": 0.5}}})
    with pytest.raises(ConfigError):
        load_config(overrides={"honeypot": {"mode": "real"}})


def test_benign_scores_low_and_bounds():
    s, f = compute_risk_score("BENIGN", 0.99, 0, 0)
    assert s == 0 and f["risk_level"] == "LOW"
    s, _ = compute_risk_score("DOS", 5.0, 999, 5.0)
    assert 0 <= s <= 1
    assert severity_label(0) == "NONE" and severity_label(0.4) == "LOW" and severity_label(0.9) == "HIGH"


def test_frequency_counts_only_suspicious_events_in_window():
    clk = Clock()
    ep = EventProcessor(HoneypotController(seed=1), clock=clk)
    for _ in range(3):
        ep.process_prediction("c", pred("BENIGN", 0.99), "10.0.0.1")
    e, _ = ep.process_prediction("c", pred(), "10.0.0.1")
    assert e["repeated_suspicious_events"] == 1                       # benign traffic did not count
    e, _ = ep.process_prediction("c", pred(), "10.0.0.1")
    assert e["repeated_suspicious_events"] == 2
    clk.t += 10_000                                                   # outside the 600 s window
    e, _ = ep.process_prediction("c", pred(), "10.0.0.1")
    assert e["repeated_suspicious_events"] == 1
    e, _ = ep.process_prediction("c", pred(), "10.0.0.2")             # other source tracked separately
    assert e["repeated_suspicious_events"] == 1


def test_event_fields_and_routing_to_honeypot():
    hc = HoneypotController(seed=1)
    ep = EventProcessor(hc)
    ev, hp = ep.process_prediction("c1", pred("BENIGN", 0.99), "s1")
    assert hp is None and ev["honeypot_action"] == "MONITOR" and not hc.honeypots
    ev, hp = ep.process_prediction("c1", pred("WEB_ATTACK", 0.97), "s2", flow_features={"a": 1}, data_origin="DATASET_REPLAY", model_version=3)
    for k in ("event_id", "client_id", "timestamp", "prediction", "confidence", "risk_score", "risk_level", "risk_factors",
              "threat_severity", "attack_severity", "data_origin", "model_version", "honeypot_action", "alert_id"):
        assert k in ev
    assert ev["data_origin"] == "DATASET_REPLAY" and ev["model_version"] == 3 and ev["threat_severity"] == "MEDIUM"
    assert hp is not None and ev in ep.events_log


def test_alert_generation_threshold_and_dedup():
    ep = EventProcessor(HoneypotController(seed=1), config={"alert_min_level": "HIGH"})
    levels = []
    for _ in range(5):
        e, _ = ep.process_prediction("c", pred("DOS", 0.99), "s")
        levels.append((e["risk_level"], e["alert_id"] is not None))
    assert all((lvl == "HIGH") == has for lvl, has in levels) and any(h for _, h in levels)
    e = ep.events_log[-1]
    n = len(ep.alerts)
    assert ep.alert_manager.create_for_event(e) is ep.alert_manager.get(e["alert_id"]) and len(ep.alerts) == n   # no duplicate
    ep2 = EventProcessor(HoneypotController(seed=1), config={"alert_min_level": "MEDIUM"})
    e2, _ = ep2.process_prediction("c", pred("PROBE", 0.9), "s")
    assert e2["risk_level"] in ("MEDIUM", "HIGH") and e2["alert_id"]


def test_alert_lifecycle_and_filters():
    ep = EventProcessor(HoneypotController(seed=1))
    for _ in range(4):
        ep.process_prediction("c1", pred("DOS", 0.99), "s")
    am = ep.alert_manager
    a = am.alerts[0]
    assert a["alert_id"].startswith("alrt-") and a["status"] == "OPEN" and a["timestamp"] and a["client_id"] == "c1"
    am.update_status(a["alert_id"], "ACKNOWLEDGED"); am.update_status(a["alert_id"], "RESOLVED")
    assert [h["status"] for h in a["history"]] == ["OPEN", "ACKNOWLEDGED", "RESOLVED"]
    with pytest.raises(ValueError):
        am.update_status(a["alert_id"], "OPEN")
    with pytest.raises(ValueError):
        am.update_status(am.alerts[1]["alert_id"], "BOGUS")
    with pytest.raises(KeyError):
        am.update_status("alrt-nope", "RESOLVED")
    assert len(am.list(status="RESOLVED")) == 1 and am.list(client_id="zzz") == [] and am.counts()["RESOLVED"] == 1


def test_risk_engine_on_real_model_predictions(fd_shared):
    fd = fd_shared
    rec, _ = fd.sample_record("enterprise-C", "DOS")
    ev, _ = fd.detect(rec, "enterprise-C", "198.51.100.77", "DATASET_REPLAY")
    assert ev["prediction"] == "DOS" and ev["risk_factors"]["attack_severity"] == 0.9
    assert ev["risk_factors"]["contributions"]["confidence"] == pytest.approx(0.35 * ev["confidence"], abs=2e-3)
