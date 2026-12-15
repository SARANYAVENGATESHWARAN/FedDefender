import numpy as np
import pytest

from clients.local_training import ModelUpdate
from server.aggregation import add_dp_noise, clip_update, federated_average, update_norm, validate_update
from server.privacy import PrivacyConfig, RDPAccountant, describe

SHAPES = [(4, 3), (3, 2)]


def upd(val=0.0, n=100, cid="c"):
    return ModelUpdate(cid, 1, n, [np.full(s, val) for s in SHAPES], [np.full((s[1],), val) for s in SHAPES])


def glob(val=0.0):
    return [np.full(s, val) for s in SHAPES], [np.full((s[1],), val) for s in SHAPES]


def test_validation_uses_delta_when_reference_given():
    gc, gi = glob(100.0)                      # huge absolute weights, tiny update
    u = upd(100.01)
    assert validate_update(u, SHAPES, max_norm=1.0, global_coefs=gc, global_intercepts=gi)[0]
    assert validate_update(u, SHAPES, max_norm=1.0)[1] == "ABNORMAL_NORM"      # legacy absolute behaviour


def test_abnormal_delta_rejected():
    gc, gi = glob(0.0)
    assert validate_update(upd(50.0), SHAPES, 5.0, gc, gi) == (False, "ABNORMAL_NORM")


def test_intercept_shape_and_nonfinite_and_sample_count():
    u = upd(0.1); u.intercepts[0] = np.zeros(7)
    assert validate_update(u, SHAPES)[1] == "SHAPE_MISMATCH"
    u = upd(0.1); u.intercepts[1][0] = np.nan
    assert validate_update(u, SHAPES)[1] == "NON_FINITE"
    u = upd(0.1); u.coefs[0][0, 0] = np.inf
    assert validate_update(u, SHAPES)[1] == "NON_FINITE"
    assert validate_update(upd(0.1, n=0), SHAPES)[1] == "INVALID_SAMPLE_COUNT"


def test_clip_scales_the_delta_not_the_global_model():
    gc, gi = glob(3.0)
    u = upd(10.0)
    pre = update_norm(u, gc, gi)
    clip_update(u, clip_norm=1.0, global_coefs=gc, global_intercepts=gi)
    assert u.clipped and u.update_norm == pytest.approx(pre)
    assert update_norm(u, gc, gi) == pytest.approx(1.0)
    # still centred on the global model: direction preserved, all deltas positive
    assert all((c > 3.0).all() for c in u.coefs)


def test_clip_noop_when_below_norm():
    gc, gi = glob(0.0)
    u = upd(0.001)
    clip_update(u, 5.0, gc, gi)
    assert not u.clipped


def test_fedavg_is_sample_weighted_and_weights_sum_to_one():
    a, b = upd(1.0, n=100), upd(4.0, n=300)
    coefs, ints, w = federated_average([a, b])
    assert w == pytest.approx([0.25, 0.75]) and sum(w) == pytest.approx(1.0)
    assert coefs[0][0, 0] == pytest.approx(0.25 * 1 + 0.75 * 4)
    assert ints[1][0] == pytest.approx(3.25)


def test_fedavg_rejects_empty():
    with pytest.raises(ValueError):
        federated_average([])


def test_experimental_noise_changes_weights_and_zero_is_noop():
    u = add_dp_noise(upd(1.0), 0.0)
    assert (u.coefs[0] == 1.0).all()
    u = add_dp_noise(upd(1.0), 0.5, seed=1)
    assert not (u.coefs[0] == 1.0).all()


def test_accountant_monotonic_and_noise_dependent():
    a = RDPAccountant(1.0, 1e-5)
    assert a.epsilon() == 0.0
    a.step(); e1 = a.epsilon(); a.step(5); e6 = a.epsilon()
    assert 0 < e1 < e6
    b = RDPAccountant(4.0, 1e-5); b.step(6)
    assert b.epsilon() < e6                       # more noise -> smaller epsilon
    assert RDPAccountant(0.0).epsilon() == float("inf") or RDPAccountant(0.0).steps == 0


def test_privacy_labels_never_overclaim():
    off = describe(PrivacyConfig("off"))
    exp = describe(PrivacyConfig("experimental_noise", 0.1))
    gau = describe(PrivacyConfig("gaussian", 1.0), RDPAccountant(1.0))
    assert not off["formal_guarantee"] and not exp["formal_guarantee"]
    assert "NO_FORMAL_GUARANTEE" in exp["label"] and "epsilon" not in exp
    assert gau["formal_guarantee"] and gau["limitations"] and "UNDER_STATED_ASSUMPTIONS" in gau["label"]
