"""Module-to-module integration + the end-to-end workflow (synthetic and benchmark-format fixtures)."""
import numpy as np
import pytest

from core.framework import FedDefender
from core.settings import deep_merge
from data.dataset_validator import DatasetNotFoundError
from data.sample_fixtures import make_cicids2017, make_ton_iot, make_unsw_nb15
from helpers import SMALL, make_fd
from honeypot.lifecycle import check_transition


def test_dataset_to_client_to_server_to_inference_chain(fd_untrained):
    fd = fd_untrained
    # dataset -> clients
    assert sum(len(p) for p in [fd.bundle.df]) == fd.bundle.stats["total_records"]
    assert all(n.split.X_train.shape[1] == fd.schema.n_features for n in fd.server.clients.values())
    # clients -> server -> published model -> inference
    fd.train(2)
    assert fd.server.current_version() == 3
    rec, _ = fd.sample_record("enterprise-B", "WEB_ATTACK")
    pred = fd.detector.predict(rec)
    assert pred["model_version"] == 3
    # inference -> risk -> honeypot -> telemetry -> local training -> FedAvg
    # a WEB_ATTACK (severity 0.6) escalates to HIGH only after several repeats from one source
    for _ in range(15):
        ev, hp = fd.detect(fd.sample_record("enterprise-B", "WEB_ATTACK")[0], "enterprise-B", "198.51.100.5", "DATASET_REPLAY")
        if ev["honeypot_action"] in ("ACTIVATE", "ROTATE") and len(fd.controller.telemetry) >= 2:
            break
    assert ev["honeypot_action"] in ("ACTIVATE", "ROTATE") and fd.controller.telemetry
    assert fd.controller.telemetry[0]["security_event_id"] in {e["event_id"] for e in fd.processor.events_log}
    acc = [e for e in fd.enrich() if e["status"] == "ACCEPTED"]
    assert acc and all(e["client_id"] == "enterprise-B" for e in acc)
    res = fd.retrain()
    assert res[-1]["model_version"] == 4 and res[-1]["client_reports"]["enterprise-B"]["sample_count"] == fd.server.clients["enterprise-B"].split.n_train


def test_full_25_step_workflow_on_synthetic():
    fd = make_fd(train=False)
    rep = fd.run_workflow(client_id="enterprise-A", n_events=6)
    steps = rep["steps"]
    assert [s["step"] for s in steps] == list(range(1, 26)) and all(s["status"] == "OK" for s in steps)
    d = {s["step"]: s["details"] for s in steps}
    assert d[1]["dataset"] == "synthetic" and "SYNTHETIC" in d[1]["provenance"]
    assert d[9]["weights_sum"] == pytest.approx(1.0)
    assert d[10]["version_after"] > d[10]["version_before"]
    assert int(d[13]["matches_ground_truth"].split("/")[0]) >= 5
    assert any(a == "ROTATE" for a in d[17]["actions"]) and any(a == "ACTIVATE" for a in d[17]["actions"])
    assert d[20]["observation_type"] == "SIMULATED_INTERACTION" and d[20]["telemetry_events"] >= 1
    assert d[22]["n_train_after"] > d[22]["n_train_before"]
    assert d[24]["version_after"] == d[24]["version_before"] + 1
    last = {}
    for t in fd.controller.transitions:
        check_transition(last.get(t["honeypot_id"]), t["to_state"]); last[t["honeypot_id"]] = t["to_state"]
    assert len(rep["events"]) == 6 and fd.processor.alerts


def test_workflow_is_deterministic_for_a_seed():
    a = make_fd(train=False); b = make_fd(train=False)
    ra, rb = a.run_workflow(n_events=4), b.run_workflow(n_events=4)
    assert ra["steps"][9]["details"]["val_accuracy"] == rb["steps"][9]["details"]["val_accuracy"]
    assert [e["prediction"] for e in ra["events"]] == [e["prediction"] for e in rb["events"]]
    assert [e["risk_score"] for e in ra["events"]] == [e["risk_score"] for e in rb["events"]]


FORMATS = {"cicids2017": make_cicids2017, "unsw_nb15": make_unsw_nb15, "ton_iot": make_ton_iot}


@pytest.mark.parametrize("name", list(FORMATS))
def test_end_to_end_on_benchmark_format_files(name, tmp_path):
    path = FORMATS[name](tmp_path / f"{name}.csv")
    fd = FedDefender(overrides=deep_merge(SMALL, {"dataset": {"name": name, "paths": [str(path)]},
                                                  "partition": {"n_per_client": 150}, "federated": {"total_rounds": 3}})).setup()
    assert "USER-SUPPLIED" in fd.bundle.provenance and not fd.bundle.is_synthetic
    rep = fd.run_workflow(n_events=5)
    assert all(s["status"] == "OK" for s in rep["steps"]) and len(rep["steps"]) == 25
    ev = fd.evaluate()["pooled_test"]
    assert ev["accuracy"] > 0.8                                             # format fixtures are class-separable
    present = {k for k, v in ev["per_class"].items() if v["support"] > 0}
    assert present == set(fd.bundle.stats["classes_available"])             # no class invented for a dataset
    if name == "unsw_nb15":
        assert present == {"BENIGN", "DOS", "PROBE"}


def test_selecting_real_dataset_without_files_fails_loudly_no_synthetic_fallback():
    with pytest.raises(DatasetNotFoundError):
        FedDefender(overrides={"dataset": {"name": "cicids2017", "paths": []}}).setup()


def test_environment_variable_selects_dataset(monkeypatch, tmp_path):
    from core.settings import load_config
    p = make_ton_iot(tmp_path / "t.csv")
    monkeypatch.setenv("FEDDEFENDER_DATASET", "ton_iot"); monkeypatch.setenv("FEDDEFENDER_DATASET_PATHS", str(p)); monkeypatch.setenv("FEDDEFENDER_SEED", "5")
    c = load_config()
    assert c["dataset"]["name"] == "ton_iot" and c["dataset"]["paths"] == [str(p)] and c["experiment"]["seed"] == 5


def test_performance_metrics_are_recorded(fd_untrained):
    fd = fd_untrained
    fd.train(2)
    t = fd.timings
    assert t["dataset_load_s"] > 0 and t["preprocess_s"] > 0 and t["training_s"] > 0
    r = fd.server.round_history[-1]
    assert r["aggregation_duration_s"] >= 0 and r["train_duration_s"] > 0
    rec, _ = fd.sample_record("enterprise-A")
    assert fd.detector.predict(rec)["inference_ms"] > 0


def test_phase1_demo_style_usage_still_works():
    """Backwards compatibility: Phase 1 call patterns (legacy imports/signatures)."""
    from data.generate_dataset import ATTACK_CLASSES, FEATURE_NAMES, load_or_generate, partition_non_iid  # noqa: F401
    from honeypot.controller import HoneypotController
    from honeypot.policies import decide_action, load_profiles, risk_level_from_score  # noqa: F401
    from threat_engine.event_processor import EventProcessor
    fd = make_fd()
    ep = EventProcessor(HoneypotController(), risk_threshold=0.55)
    rec, _ = fd.sample_record("enterprise-A", "BRUTE_FORCE")
    x = fd.scaler.transform(fd.schema.vectorize_record(rec).reshape(1, -1))[0]
    ev, _ = ep.process("enterprise-A", fd.server.get_global_model(), x, "10.0.0.1")
    assert ev["prediction"] == "BRUTE_FORCE"
