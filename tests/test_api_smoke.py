import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_status_and_clients(client):
    assert client.get("/api/health").json()["status"] == "ok"
    s = client.get("/api/status").json()
    assert s["dataset"] == "synthetic" and len(s["clients"]) == 3 and "SYNTHETIC" in s["provenance"]
    assert len(client.get("/api/clients").json()) == 3
    assert client.get("/api/attack_classes").json()[0] == "BENIGN"
    assert client.get("/api/privacy").json()["formal_guarantee"] is False


def test_detect_requires_trained_model_then_works(client):
    client.post("/api/reset")
    rec = client.get("/api/dataset/summary").json()
    body = {"client_id": "enterprise-A", "record": {"x": 1}}
    assert client.post("/api/detect", json=body).status_code in (409, 422)
    assert client.post("/api/events/replay", json={"client_id": "enterprise-A", "attack_category": "BRUTE_FORCE"}).status_code == 409
    assert client.get("/api/evaluation").status_code == 409
    r = client.post("/api/federated/run_rounds", json={"n_rounds": 3})
    assert r.status_code == 200 and r.json()["current_model_version"] == 4
    assert len(client.get("/api/federated/history").json()) == 3 and len(client.get("/api/model/registry").json()) == 4


def test_input_validation_and_errors(client):
    assert client.post("/api/federated/run_rounds", json={"n_rounds": 0}).status_code == 422
    assert client.post("/api/federated/run_rounds", json={"n_rounds": 999}).status_code == 422
    assert client.post("/api/events/replay", json={"client_id": "nope", "attack_category": "DOS"}).status_code == 404
    assert client.post("/api/events/replay", json={"client_id": "enterprise-A", "attack_category": "MALWARE"}).status_code == 422
    r = client.post("/api/detect", json={"client_id": "enterprise-A", "record": {"flow_duration": "abc"}})
    assert r.status_code == 422 and r.json()["detail"]["problems"]
    assert client.post("/api/detect", json={"client_id": "ghost", "record": {}}).status_code in (404, 422)
    assert client.post("/api/alerts/alrt-none/status", json={"status": "RESOLVED"}).status_code == 404
    assert client.post("/api/detect", json={"client_id": "enterprise-A", "record": {}, "data_origin": "MAGIC"}).status_code == 422


def test_workflow_through_the_api(client):
    client.post("/api/federated/run_rounds", json={"n_rounds": 1})
    for _ in range(6):
        r = client.post("/api/events/replay", json={"client_id": "enterprise-A", "attack_category": "BRUTE_FORCE"})
        assert r.status_code == 200
    j = r.json()
    assert j["event"]["prediction"] == j["true_label"] == "BRUTE_FORCE" and j["data_origin"] == "DATASET_REPLAY"
    assert client.get("/api/events").json() and client.get("/api/alerts").json()
    assert client.get("/api/honeypots").json()[0]["simulated"] is True
    assert client.get("/api/honeypots/transitions").json() and client.get("/api/honeypots/events").json()[0]["observation_type"] == "SIMULATED_INTERACTION"
    led = client.post("/api/honeypots/enrich_training", params={"client_id": "enterprise-A"}).json()
    assert led["summary"]["accepted"] >= 1
    a = client.get("/api/alerts").json()[0]
    assert client.post(f"/api/alerts/{a['alert_id']}/status", json={"status": "ACKNOWLEDGED"}).json()["status"] == "ACKNOWLEDGED"
    assert client.post(f"/api/alerts/{a['alert_id']}/status", json={"status": "OPEN"}).status_code == 422
    ev = client.get("/api/evaluation").json()
    assert 0 < ev["pooled_test"]["accuracy"] <= 1 and len(ev["pooled_test"]["confusion_matrix"]) == 5
    assert client.get("/api/feedback/ledger").json()
    assert client.post("/api/honeypots/enrich_training", params={"client_id": "zzz"}).status_code == 404
