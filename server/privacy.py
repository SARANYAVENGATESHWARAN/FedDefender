"""
Privacy configuration and accounting.

Modes
-----
off                  Plain FedAvg. No privacy mechanism. (default)
experimental_noise   Per-client Gaussian noise added to absolute weights. EXPERIMENTAL - provides NO formal
                     guarantee (noise is not calibrated to a sensitivity bound, nothing is accounted).
gaussian             Central Gaussian mechanism on the aggregated update:
                       1. every client UPDATE (delta from global) is clipped to L2 norm C,
                       2. updates are FedAvg-aggregated,
                       3. N(0, (z*C)^2) noise is added to the aggregated delta (server-side / central DP),
                       4. a Renyi-DP accountant composes the rounds and reports (epsilon, delta).
                     Assumptions & limitations (reported with every number, never hidden):
                       * Neighbouring datasets differ by ONE CLIENT (client-level DP), sensitivity bounded by C.
                       * Aggregation weights are treated as public constants (they are derived from sample
                         counts, which is itself data-dependent).
                       * No client sub-sampling is used (amplification NOT claimed).
                       * With only 3 clients the guarantee is of limited practical meaning and the noise hurts
                         accuracy; the mode exists to demonstrate the mechanism and its accounting.
                       * The trusted-server model applies: the server sees the individual (clipped) updates.
                       * Honeypot-enriched rows and the federated scaler statistics are OUTSIDE this accounting.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

ALPHAS = [1.25, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 32, 64, 128, 256]

LIMITATIONS = [
    "Client-level guarantee only; sensitivity bounded by the update clip norm.",
    "Aggregation weights treated as public constants.",
    "No client sub-sampling amplification is claimed.",
    "Central DP: the server is trusted and sees individual clipped updates.",
    "Scaler statistics and honeypot-enriched rows are not covered by this accounting.",
    "With 3 clients the guarantee has limited practical meaning; this is a demonstration of the mechanism.",
]


@dataclass
class PrivacyConfig:
    mode: str = "off"
    noise_multiplier: float = 1.0
    delta: float = 1e-5

    @classmethod
    def from_config(cls, cfg: dict):
        return cls(mode=cfg.get("mode", "off"), noise_multiplier=float(cfg.get("noise_multiplier", 1.0)),
                   delta=float(cfg.get("delta", 1e-5)))


class RDPAccountant:
    """Renyi-DP composition of T Gaussian mechanisms with noise multiplier z (no sub-sampling)."""

    def __init__(self, noise_multiplier: float, delta: float = 1e-5):
        self.z, self.delta, self.steps = float(noise_multiplier), float(delta), 0

    def step(self, n=1):
        self.steps += n

    def epsilon(self) -> float:
        if self.z <= 0:
            return math.inf
        if self.steps == 0:
            return 0.0
        return min(self.steps * a / (2 * self.z ** 2) + math.log(1 / self.delta) / (a - 1) for a in ALPHAS)


def describe(cfg: PrivacyConfig, accountant: RDPAccountant | None = None) -> dict:
    labels = {
        "off": "NO_PRIVACY_MECHANISM",
        "experimental_noise": "EXPERIMENTAL_NOISE_INJECTION__NO_FORMAL_GUARANTEE",
        "gaussian": "GAUSSIAN_MECHANISM_WITH_RDP_ACCOUNTING__UNDER_STATED_ASSUMPTIONS",
    }
    d = {"mode": cfg.mode, "label": labels[cfg.mode], "formal_guarantee": cfg.mode == "gaussian"}
    if cfg.mode == "gaussian" and accountant is not None:
        d.update({"noise_multiplier": cfg.noise_multiplier, "delta": cfg.delta, "rounds_accounted": accountant.steps,
                  "epsilon": accountant.epsilon(), "limitations": LIMITATIONS})
    elif cfg.mode == "experimental_noise":
        d.update({"noise_std": cfg.noise_multiplier, "limitations": ["Not differential privacy; do not report an epsilon."]})
    return d


def add_gaussian_noise_to_aggregate(agg_coefs, agg_intercepts, global_coefs, global_intercepts, sigma, rng):
    """new_global = old_global + (aggregated_delta + N(0, sigma^2))."""
    coefs = [a + rng.normal(0.0, sigma, size=a.shape) for a in agg_coefs]
    ints = [b + rng.normal(0.0, sigma, size=b.shape) for b in agg_intercepts]
    return coefs, ints
