import numpy as np
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from server.aggregation import federated_average, validate_update, clip_update
from clients.local_training import ModelUpdate


def make_update(client_id, sample_count, coef_val):
    coefs = [np.full((3, 3), coef_val), np.full((3, 2), coef_val)]
    intercepts = [np.full((3,), coef_val), np.full((2,), coef_val)]
    return ModelUpdate(client_id=client_id, round_id=1, sample_count=sample_count,
                        coefs=coefs, intercepts=intercepts)


def test_federated_average_is_weighted_mean():
    u1 = make_update("A", sample_count=100, coef_val=1.0)
    u2 = make_update("B", sample_count=300, coef_val=3.0)
    agg_coefs, agg_intercepts, weights = federated_average([u1, u2])

    expected = (100 / 400) * 1.0 + (300 / 400) * 3.0
    assert np.allclose(agg_coefs[0], expected)
    assert np.isclose(sum(weights), 1.0)


def test_federated_average_equal_weight_when_equal_samples():
    u1 = make_update("A", 100, 2.0)
    u2 = make_update("B", 100, 4.0)
    agg_coefs, _, weights = federated_average([u1, u2])
    assert np.allclose(agg_coefs[0], 3.0)
    assert np.allclose(weights, [0.5, 0.5])


def test_validate_update_rejects_shape_mismatch():
    u = make_update("A", 100, 1.0)
    wrong_shapes = [(5, 5), (3, 2)]
    valid, reason = validate_update(u, wrong_shapes)
    assert not valid
    assert reason == "SHAPE_MISMATCH"


def test_validate_update_rejects_abnormal_norm():
    u = make_update("A", 100, 1000.0)
    shapes = [c.shape for c in u.coefs]
    valid, reason = validate_update(u, shapes, max_norm=10.0)
    assert not valid
    assert reason == "ABNORMAL_NORM"


def test_clip_update_reduces_norm():
    u = make_update("A", 100, 50.0)
    clipped = clip_update(u, clip_norm=1.0)
    norm = np.sqrt(sum(np.sum(c ** 2) for c in clipped.coefs))
    assert norm <= 1.0 + 1e-6
