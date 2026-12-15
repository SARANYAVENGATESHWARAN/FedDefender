import numpy as np
import pytest

from honeypot.controller import HoneypotController
from honeypot.feedback import FeedbackManager
from data.schema import DataValidationError


def build(fd):
    hc = HoneypotController(seed=1)
    fm = FeedbackManager(fd.server.clients, fd.schema, fd.encoder, fd.scaler, fd.cfg["feedback"])
    return hc, fm


def tel(fd, hc, cid="enterprise-A", cat="BRUTE_FORCE", conf=0.95, level="HIGH", rec=None, ev="evt-x", flow=True):
    rec = rec or fd.sample_record(cid, cat)[0]
    r = hc.handle_security_event(cid, "198.51.100.9", cat, 0.9, event_id=ev, flow_features=rec if flow else None,
                                 data_origin="DATASET_REPLAY", context={"confidence": conf, "risk_level": level})
    return r["interaction"], rec


def test_eligible_telemetry_enriches_the_owning_client_only(fd):
    hc, fm = build(fd)
    t, rec = tel(fd, hc)
    n = {c: nd.split.n_train for c, nd in fd.server.clients.items()}
    e = fm.process_telemetry(t)
    assert e["status"] == "ACCEPTED" and e["flow_origin"] == "DATASET_REPLAY" and e["confirmation_type"] == "SIMULATED_INTERACTION"
    assert fd.server.clients["enterprise-A"].split.n_train == n["enterprise-A"] + 1
    assert fd.server.clients["enterprise-B"].split.n_train == n["enterprise-B"] and fd.server.clients["enterprise-C"].split.n_train == n["enterprise-C"]
    s = fd.server.clients["enterprise-A"].split
    expected = fd.scaler.transform(fd.schema.vectorize_record(rec).reshape(1, -1))[0]
    np.testing.assert_allclose(s.X_train[-1], expected, rtol=1e-5)
    assert fd.encoder.classes_[s.y_train[-1]] == "BRUTE_FORCE" and s.n_enriched == 1 and s.provenance[0]["confirmation"].startswith("SIMULATED")


def test_duplicate_telemetry_and_duplicate_samples_are_prevented(fd):
    hc, fm = build(fd)
    t, rec = tel(fd, hc)
    assert fm.process_telemetry(t)["status"] == "ACCEPTED"
    assert fm.process_telemetry(t) is None                                  # same telemetry id: ignored
    t2, _ = tel(fd, hc, rec=rec, ev="evt-y")                                 # same flow, new telemetry id
    e = fm.process_telemetry(t2)
    assert e["status"] == "REJECTED" and e["reason"] == "DUPLICATE_SAMPLE"
    assert fd.server.clients["enterprise-A"].split.n_enriched == 1


@pytest.mark.parametrize("kw,reason", [({"conf": 0.5}, "LOW_CONFIDENCE"), ({"level": "LOW"}, "RISK_BELOW_MINIMUM")])
def test_ineligible_telemetry_is_rejected(fd, kw, reason):
    hc, fm = build(fd)
    t, _ = tel(fd, hc, **{k: v for k, v in kw.items() if k != "level"})
    if "level" in kw:
        t["risk_level"] = kw["level"]          # telemetry's own risk level is authoritative
    assert fm.process_telemetry(t)["reason"] == reason and fd.server.clients["enterprise-A"].split.n_enriched == 0


def test_missing_flow_invalid_features_benign_and_unknown_client(fd):
    hc, fm = build(fd)
    t, _ = tel(fd, hc, flow=False)
    assert fm.process_telemetry(t)["reason"].startswith("INVALID_FEATURES")
    rec = fd.sample_record("enterprise-A", "BRUTE_FORCE")[0]; rec[fd.schema.numeric[0]] = float("nan")
    t, _ = tel(fd, hc, rec=rec, ev="e2")
    assert fm.process_telemetry(t)["reason"].startswith("INVALID_FEATURES")
    t, _ = tel(fd, hc, ev="e3"); t["attack_category"] = "BENIGN"
    assert fm.process_telemetry(t)["reason"] == "BENIGN_LABEL_NOT_ELIGIBLE"
    t, _ = tel(fd, hc, ev="e4"); t["client_id"] = "ghost"
    assert fm.process_telemetry(t)["reason"] == "UNKNOWN_CLIENT"
    t, _ = tel(fd, hc, ev="e5"); t["attack_category"] = "MALWARE"
    assert fm.process_telemetry(t)["reason"].startswith("INVALID_FEATURES")
    assert sum(n.split.n_enriched for n in fd.server.clients.values()) == 0


def test_per_client_cap(fd):
    hc, fm = build(fd)
    fm.cfg = {**fm.cfg, "max_enriched_per_client": 1}
    t1, _ = tel(fd, hc, ev="a"); t2, _ = tel(fd, hc, ev="b")
    assert fm.process_telemetry(t1)["status"] == "ACCEPTED"
    assert fm.process_telemetry(t2)["reason"] == "CLIENT_CAP_REACHED"


def test_extract_training_row_validates(fd):
    hc, fm = build(fd)
    t, rec = tel(fd, hc)
    clean, label = fm.extract_training_row(t)
    assert label == "BRUTE_FORCE" and set(clean) == set(fd.schema.raw_features)
    t["flow_features"] = None
    with pytest.raises(DataValidationError):
        fm.extract_training_row(t)


def test_enrichment_flows_into_next_federated_round(fd):
    rec_src = "198.51.100.40"
    for _ in range(6):
        rec, _ = fd.sample_record("enterprise-A", "BRUTE_FORCE")
        fd.detect(rec, "enterprise-A", rec_src, "DATASET_REPLAY")
    n0, v0 = fd.server.clients["enterprise-A"].split.n_train, fd.server.current_version()
    ledger = fd.enrich("enterprise-A")
    added = sum(e["status"] == "ACCEPTED" for e in ledger)
    assert added >= 1 and fd.server.clients["enterprise-A"].split.n_train == n0 + added
    r = fd.retrain()[-1]
    assert r["model_version"] == v0 + 1 and r["client_reports"]["enterprise-A"]["sample_count"] == n0 + added
    assert fd.enrich("enterprise-A") == []                                   # nothing re-processed
    s = fd.feedback.summary()
    assert s["accepted"] == added and s["by_client"]["enterprise-A"] == added
