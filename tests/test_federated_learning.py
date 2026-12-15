import numpy as np
import pytest

from helpers import make_fd
from clients.local_training import ModelUpdate
from server.federated_server import FederatedServer
from server.privacy import PrivacyConfig


def test_three_independent_clients_with_disjoint_data(fd_shared):
    ids = list(fd_shared.server.clients)
    assert ids == ["enterprise-A", "enterprise-B", "enterprise-C"]
    frames = fd_shared.partition_report["clients"]
    assert all(frames[c]["actual_total"] > 0 for c in ids)
    # every client keeps its own split objects (no shared arrays)
    s = [fd_shared.server.clients[c].split for c in ids]
    assert len({id(x.X_train) for x in s}) == 3


def test_rounds_increment_versions_and_record_history(fd_untrained):
    fd = fd_untrained
    assert fd.server.current_version() == 1 and not fd.server.is_trained()
    r = fd.train(3)
    assert [x["round_id"] for x in r] == [1, 2, 3]
    assert [x["model_version"] for x in r] == [2, 3, 4]
    assert fd.server.current_version() == 4 and fd.server.is_trained()
    for x in r:
        assert x["weights_sum"] == pytest.approx(1.0)
        assert set(x["participants"]) == set(fd.server.clients)
        assert x["payload_bytes_up"] > 0 and x["payload_bytes_down"] > 0
        assert x["aggregation_duration_s"] >= 0 and x["train_duration_s"] > 0


def test_global_model_learns(fd_untrained):
    fd = fd_untrained
    X = np.vstack([s.X_test for s in fd.splits.values()]); y = np.concatenate([s.y_test for s in fd.splits.values()])
    before = (fd.server.get_global_model().predict(X) == y).mean()
    fd.train(4)
    after = (fd.server.get_global_model().predict(X) == y).mean()
    assert after > before and after > 0.9


def test_local_updates_differ_between_clients_and_contain_no_raw_data(fd_untrained):
    fd = fd_untrained
    fd.server.run_round()
    reports = fd.server.round_history[0]["client_reports"]
    norms = [r["update_norm"] for r in reports.values()]
    assert len(set(round(n, 6) for n in norms)) == 3          # independent training -> different updates
    sub = [a for a in fd.server.audit_log if a["action"] == "SUBMIT_MODEL_UPDATE"]
    assert len(sub) == 3 and all(a["metadata"]["raw_records_transmitted"] == 0 for a in sub)
    assert all(isinstance(x, (np.ndarray,)) for x in fd.server.global_coefs)


def test_invalid_update_is_rejected_and_round_still_aggregates(fd_untrained):
    fd = fd_untrained
    node = fd.server.clients["enterprise-B"]
    orig = node.train_round

    def poisoned(*a, **k):
        u = orig(*a, **k)
        u.coefs[0][0, 0] = np.nan
        return u
    node.train_round = poisoned
    r = fd.server.run_round()
    assert r["rejected"] == {"enterprise-B": "NON_FINITE"}
    assert set(r["participants"]) == {"enterprise-A", "enterprise-C"}
    assert r["weights_sum"] == pytest.approx(1.0)
    assert node.status == "REJECTED"
    assert any(a["metadata"].get("status") == "REJECTED:NON_FINITE" for a in fd.server.audit_log)


def test_model_poisoning_by_huge_update_rejected(fd_untrained):
    fd = fd_untrained
    node = fd.server.clients["enterprise-A"]
    orig = node.train_round

    def boosted(*a, **k):
        u = orig(*a, **k)
        u.coefs = [c * 1000 for c in u.coefs]
        return u
    node.train_round = boosted
    assert fd.server.run_round()["rejected"] == {"enterprise-A": "ABNORMAL_NORM"}


def test_round_fails_when_too_few_valid_updates():
    fd = make_fd(train=False, federated={"min_clients_required": 3})
    node = fd.server.clients["enterprise-C"]
    orig = node.train_round
    node.train_round = lambda *a, **k: (lambda u: (u.intercepts.__setitem__(0, np.zeros(3)), u)[1])(orig(*a, **k))
    v = fd.server.current_version()
    assert fd.server.run_round() is None
    assert fd.server.current_version() == v and fd.server.failed_rounds[-1]["reason"] == "INSUFFICIENT_VALID_CLIENTS"


def test_missing_and_unselected_clients(fd_untrained):
    fd = fd_untrained
    r = fd.server.run_round(participating_clients=["enterprise-A", "enterprise-C", "ghost"])
    assert r["skipped"] == {"ghost": "UNKNOWN_CLIENT"}
    assert set(r["participants"]) == {"enterprise-A", "enterprise-C"}
    assert fd.server.clients["enterprise-B"].status == "NOT_SELECTED"
    assert r["weights_sum"] == pytest.approx(1.0)


def test_clipping_is_applied_to_updates():
    fd = make_fd(train=False, federated={"update_clip_norm": 0.05})
    r = fd.server.run_round()
    assert all(c["clipped"] for c in r["client_reports"].values())
    assert all(h["clipped"] for n in fd.server.clients.values() for h in n.history)


def test_client_history_status_and_metrics(fd):
    for c in fd.server.client_summaries():
        assert c["rounds_participated"] == 4 and c["status"] == "SUBMITTED"
    h = fd.server.clients["enterprise-A"].history[-1]
    assert {"train_metrics", "val_metrics", "test_metrics"} <= set(h)
    assert 0 <= h["test_metrics"]["accuracy"] <= 1


def test_payload_bytes_match_model_size(fd_untrained):
    fd = fd_untrained
    r = fd.server.run_round()
    expected = sum(c.nbytes for c in fd.server.global_coefs) + sum(b.nbytes for b in fd.server.global_intercepts)
    assert all(x["payload_bytes"] == expected for x in r["client_reports"].values())
    assert r["payload_bytes_up"] == 3 * expected


def test_gaussian_dp_mode_accounts_and_reports_limitations():
    fd = make_fd(train=False, federated={"dp": {"mode": "gaussian", "noise_multiplier": 0.5}})
    fd.train(3)
    p = fd.server.privacy_report()
    assert p["formal_guarantee"] and p["rounds_accounted"] == 3 and 0 < p["epsilon"] < float("inf")
    assert "limitations" in p and fd.server.round_history[-1]["privacy"]["rounds_accounted"] == 3


def test_experimental_noise_mode_is_labelled_not_dp():
    fd = make_fd(train=False, federated={"dp": {"mode": "experimental_noise", "noise_multiplier": 0.01}})
    fd.train(1)
    p = fd.server.privacy_report()
    assert not p["formal_guarantee"] and "epsilon" not in p


def test_gaussian_requires_clip_norm():
    fd = make_fd(train=False)
    with pytest.raises(ValueError):
        FederatedServer(fd.splits, clip_norm=None, privacy=PrivacyConfig("gaussian", 1.0))


def test_comparison_uses_real_models_and_all_three_approaches(fd_shared):
    c = fd_shared.comparison(rounds=3)
    assert set(c) >= {"local_only", "centralized_rf", "federated"}
    assert len(c["local_only"]) == 3
    for m in list(c["local_only"].values()) + [c["centralized_rf"], c["federated"]]:
        p = m["pooled_test"]
        assert 0 <= p["accuracy"] <= 1 and 0 <= p["f1"] <= 1 and m["training_duration_s"] > 0
        assert np.array(p["confusion_matrix"]).sum() == c["n_pooled_test"]
    assert c["federated"]["rounds_completed"] == 3 and c["federated"]["communication_payload_bytes"] > 0
    assert c["federated"]["raw_records_transmitted"] == 0
    assert c["centralized_rf"]["raw_data_centralized_bytes"] > 0
