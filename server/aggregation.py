"""
Federated Aggregation Module (Section 8.5).

FedAvg:  Global Parameters = sum_i ( n_i / sum_j n_j ) * Parameters_i

Phase 2 changes (audit B2): validation and clipping now operate on the UPDATE (delta from the current
global model, weights AND biases) whenever the global reference is supplied. Without a reference they fall
back to the original absolute-weight behaviour so existing callers/tests keep working.
"""
from __future__ import annotations

import numpy as np


def _flat_sq(arrays):
    return float(sum(np.sum(np.square(a, dtype=np.float64)) for a in arrays))


def update_norm(update, global_coefs=None, global_intercepts=None) -> float:
    """L2 norm of the update (delta) if a reference is given, else of the absolute parameters."""
    if global_coefs is not None:
        coefs = [c - g for c, g in zip(update.coefs, global_coefs)]
        ints = [b - g for b, g in zip(update.intercepts, global_intercepts)]
    else:
        coefs, ints = update.coefs, update.intercepts
    return float(np.sqrt(_flat_sq(coefs) + _flat_sq(ints)))


def validate_update(update, expected_layer_shapes, max_norm=50.0, global_coefs=None, global_intercepts=None):
    """
    Returns (ok, reason). Checks, in order:
      SHAPE_MISMATCH  - weight / bias shapes differ from the global architecture
      INVALID_SAMPLE_COUNT
      NON_FINITE      - NaN or +/-inf anywhere in the update
      ABNORMAL_NORM   - update norm above max_norm (proxy for poisoned / diverged contributions)
    """
    if len(update.coefs) != len(expected_layer_shapes) or len(update.intercepts) != len(expected_layer_shapes):
        return False, "SHAPE_MISMATCH"
    for c, b, shape in zip(update.coefs, update.intercepts, expected_layer_shapes):
        if tuple(c.shape) != tuple(shape) or tuple(b.shape) != (shape[1],):
            return False, "SHAPE_MISMATCH"
    n = getattr(update, "sample_count", 0)
    if not isinstance(n, (int, np.integer)) or n <= 0:
        return False, "INVALID_SAMPLE_COUNT"
    if not all(np.all(np.isfinite(a)) for a in list(update.coefs) + list(update.intercepts)):
        return False, "NON_FINITE"
    if update_norm(update, global_coefs, global_intercepts) > max_norm:
        return False, "ABNORMAL_NORM"
    return True, "OK"


def clip_update(update, clip_norm=10.0, global_coefs=None, global_intercepts=None):
    """
    Clip the update norm to clip_norm (in place). With a reference, the DELTA is scaled and re-added to the
    global parameters; without one, the absolute parameters are scaled (legacy behaviour).
    Sets update.update_norm (pre-clip) and update.clipped.
    """
    norm = update_norm(update, global_coefs, global_intercepts)
    update.update_norm = norm
    update.clipped = False
    if clip_norm is not None and norm > clip_norm and norm > 0:
        s = clip_norm / norm
        if global_coefs is not None:
            update.coefs = [g + (c - g) * s for c, g in zip(update.coefs, global_coefs)]
            update.intercepts = [g + (b - g) * s for b, g in zip(update.intercepts, global_intercepts)]
        else:
            update.coefs = [c * s for c in update.coefs]
            update.intercepts = [b * s for b in update.intercepts]
        update.clipped = True
    return update


def add_dp_noise(update, noise_multiplier=0.0, seed=None):
    """
    EXPERIMENTAL per-client Gaussian noise on absolute weights. NOT differential privacy: no sensitivity bound
    is tied to the noise and nothing accounts for the privacy loss. See server/privacy.py for the (clearly
    scoped) Gaussian mechanism with accounting. noise_multiplier=0 disables it.
    """
    if noise_multiplier <= 0:
        return update
    rng = np.random.default_rng(seed)
    update.coefs = [c + rng.normal(0, noise_multiplier, size=c.shape) for c in update.coefs]
    update.intercepts = [b + rng.normal(0, noise_multiplier, size=b.shape) for b in update.intercepts]
    return update


def federated_average(updates):
    """Sample-weighted FedAvg. Returns (coefs, intercepts, weights); weights are asserted to sum to 1."""
    if not updates:
        raise ValueError("No updates to aggregate")
    total = sum(u.sample_count for u in updates)
    weights = [u.sample_count / total for u in updates]
    if abs(sum(weights) - 1.0) > 1e-9:
        raise ValueError(f"aggregation weights must sum to 1 (got {sum(weights)})")
    n_layers = len(updates[0].coefs)
    agg_coefs = [np.zeros_like(updates[0].coefs[i], dtype=np.float64) for i in range(n_layers)]
    agg_intercepts = [np.zeros_like(updates[0].intercepts[i], dtype=np.float64) for i in range(n_layers)]
    for u, w in zip(updates, weights):
        for i in range(n_layers):
            agg_coefs[i] += w * u.coefs[i]
            agg_intercepts[i] += w * u.intercepts[i]
    return agg_coefs, agg_intercepts, weights
