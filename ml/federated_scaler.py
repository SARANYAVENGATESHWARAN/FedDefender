"""
Privacy-compatible feature standardisation (Phase 1 audit B9).

Old design: StandardScaler.fit() on the union of ALL client data -> central inspection of private records.
New design: each client computes (count, mean, M2) on its OWN TRAIN split only; the server combines those
aggregate statistics with Chan's parallel-variance formula. No raw record leaves a client. The shared
statistics (mean/variance per feature) still leak some aggregate information; this is documented, not hidden.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LocalStats:
    n: int
    mean: np.ndarray
    m2: np.ndarray            # sum of squared deviations from the mean

    def payload_bytes(self) -> int:
        return int(self.mean.nbytes + self.m2.nbytes + 8)


def local_stats(X: np.ndarray) -> LocalStats:
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if n == 0:
        d = X.shape[1] if X.ndim == 2 else 0
        return LocalStats(0, np.zeros(d), np.zeros(d))
    mean = X.mean(axis=0)
    return LocalStats(n, mean, ((X - mean) ** 2).sum(axis=0))


@dataclass
class ScalerParams:
    mean: np.ndarray
    scale: np.ndarray
    n_samples: int

    def transform(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return ((X - self.mean) / self.scale).astype(np.float32)

    def to_dict(self):
        return {"n_samples": self.n_samples, "n_features": int(len(self.mean))}


def combine_stats(stats_list) -> ScalerParams:
    stats = [s for s in stats_list if s.n > 0]
    if not stats:
        raise ValueError("no client statistics to combine")
    n, mean, m2 = stats[0].n, stats[0].mean.copy(), stats[0].m2.copy()
    for s in stats[1:]:
        tot = n + s.n
        delta = s.mean - mean
        m2 = m2 + s.m2 + delta ** 2 * n * s.n / tot
        mean = mean + delta * s.n / tot
        n = tot
    std = np.sqrt(m2 / n)
    std[std < 1e-8] = 1.0            # constant feature: leave unscaled
    return ScalerParams(mean=mean, scale=std, n_samples=int(n))
