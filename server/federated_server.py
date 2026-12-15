"""
Federated Aggregation Server (Section 8.5) orchestrating the full training workflow (Section 9.1).

Round = distribute global model -> independent local training on every ClientNode -> validate each update
(shape / finite / norm of the UPDATE) -> clip -> (optional privacy mechanism) -> FedAvg -> publish new version.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np

from clients.client_node import ClientNode
from ml.model import new_global_model, get_weights, set_weights, evaluate, payload_nbytes
from server.aggregation import validate_update, clip_update, add_dp_noise, federated_average
from server.model_registry import ModelRegistry
from server.privacy import (PrivacyConfig, RDPAccountant, add_gaussian_noise_to_aggregate, describe)


class FederatedServer:
    def __init__(self, client_splits: dict, epochs_per_round=3, dp_noise_multiplier=0.0, seed=42,
                 n_features=None, hidden_layers=(32, 16), learning_rate=0.01,
                 clip_norm=5.0, max_norm_reject=50.0, min_clients_required=1,
                 privacy: PrivacyConfig | None = None, client_meta: dict | None = None):
        self.client_splits = client_splits
        self.epochs_per_round = epochs_per_round
        self.seed = seed
        self.clip_norm = clip_norm
        self.max_norm_reject = max_norm_reject
        self.min_clients_required = min_clients_required
        if privacy is None:  # Phase 1 compatibility: dp_noise_multiplier>0 => experimental noise
            privacy = PrivacyConfig("experimental_noise", dp_noise_multiplier) if dp_noise_multiplier > 0 else PrivacyConfig()
        self.privacy = privacy
        if privacy.mode == "gaussian" and not clip_norm:
            raise ValueError("privacy.mode='gaussian' requires a clip norm (update_clip_norm)")
        self.accountant = RDPAccountant(privacy.noise_multiplier, privacy.delta) if privacy.mode == "gaussian" else None
        self.dp_noise_multiplier = privacy.noise_multiplier if privacy.mode == "experimental_noise" else 0.0

        meta = client_meta or {}
        self.clients = {cid: ClientNode(cid, split, meta.get(cid, {}).get("emphasis")) for cid, split in client_splits.items()}
        n_features = n_features or next(iter(client_splits.values())).X_train.shape[1]
        self.n_features = n_features
        self.registry = ModelRegistry()
        self.base_model = new_global_model(seed=seed, n_features=n_features, hidden_layers=hidden_layers,
                                           learning_rate=learning_rate)
        self.global_coefs, self.global_intercepts = get_weights(self.base_model)
        self.round_history, self.failed_rounds, self.audit_log = [], [], []
        self.rng = np.random.default_rng(seed)

        version = self.registry.register(self.base_model, metrics={}, round_id=0)
        self._audit("MODEL_REGISTRY", "INIT_GLOBAL_MODEL", {"version": version, "privacy": self.privacy.mode})

    # ------------------------------------------------------------------ helpers
    def _audit(self, actor, action, metadata=None):
        self.audit_log.append({"timestamp": datetime.now(timezone.utc).isoformat(), "actor": actor,
                               "action": action, "metadata": metadata or {}})

    def is_trained(self) -> bool:
        return len(self.round_history) > 0

    def next_round_id(self) -> int:
        return len(self.round_history) + 1

    def current_version(self) -> int:
        return self.registry.latest_version()

    def get_global_model(self):
        return self.base_model

    def privacy_report(self) -> dict:
        return describe(self.privacy, self.accountant)

    def client_summaries(self):
        return [n.summary() for n in self.clients.values()]

    # -------------------------------------------------------------------- round
    def run_round(self, round_id=None, participating_clients=None):
        round_id = round_id or self.next_round_id()
        requested = list(participating_clients) if participating_clients else list(self.clients)
        expected_shapes = [c.shape for c in self.global_coefs]
        updates, reports, rejected, skipped = [], {}, {}, {}
        t_round = time.perf_counter()
        train_time = 0.0

        for cid in self.clients:
            if cid not in requested:
                self.clients[cid].status = "NOT_SELECTED"
        for cid in requested:
            node = self.clients.get(cid)
            if node is None:                                   # missing client
                skipped[cid] = "UNKNOWN_CLIENT"
                self._audit("SERVER", "SKIP_UNKNOWN_CLIENT", {"round": round_id, "client": cid})
                continue
            if node.split.n_train == 0:
                node.status = "NO_DATA"
                skipped[cid] = "NO_DATA"
                self._audit(cid, "SKIP_ROUND_NO_DATA", {"round": round_id})
                continue

            update = node.train_round(round_id, self.base_model, self.global_coefs, self.global_intercepts,
                                      self.epochs_per_round, model_version=self.current_version())
            train_time += update.train_duration_s
            ok, reason = validate_update(update, expected_shapes, self.max_norm_reject,
                                         self.global_coefs, self.global_intercepts)
            update.validation_status = "VALID" if ok else f"REJECTED:{reason}"
            if ok:
                clip_update(update, self.clip_norm, self.global_coefs, self.global_intercepts)
                if self.privacy.mode == "experimental_noise":
                    add_dp_noise(update, self.dp_noise_multiplier, seed=self.seed + round_id)
            else:
                from server.aggregation import update_norm
                try:
                    update.update_norm = update_norm(update, self.global_coefs, self.global_intercepts) \
                        if reason != "SHAPE_MISMATCH" else 0.0
                except Exception:
                    update.update_norm = 0.0
            self._audit(cid, "SUBMIT_MODEL_UPDATE", {
                "round": round_id, "sample_count": update.sample_count, "status": update.validation_status,
                "update_norm": round(float(update.update_norm), 4) if np.isfinite(update.update_norm) else None,
                "clipped": update.clipped, "payload_bytes": update.payload_bytes,
                "raw_records_transmitted": 0})
            node.record_outcome(round_id, update, "SUBMITTED" if ok else "REJECTED", None if ok else reason)
            if not ok:
                rejected[cid] = reason
                continue
            updates.append(update)
            reports[cid] = {"sample_count": update.sample_count, "train_metrics": update.local_train_metrics,
                            "val_metrics": update.local_val_metrics, "test_metrics": update.local_test_metrics,
                            "update_norm": update.update_norm, "clipped": update.clipped,
                            "train_duration_s": update.train_duration_s, "payload_bytes": update.payload_bytes}

        if len(updates) < self.min_clients_required:
            reason = "NO_VALID_UPDATES" if not updates else "INSUFFICIENT_VALID_CLIENTS"
            self._audit("SERVER", f"ROUND_FAILED_{reason}", {"round": round_id, "valid": len(updates),
                                                              "required": self.min_clients_required})
            self.failed_rounds.append({"round_id": round_id, "reason": reason, "rejected": rejected, "skipped": skipped})
            return None

        t_agg = time.perf_counter()
        agg_coefs, agg_intercepts, weights = federated_average(updates)
        if self.privacy.mode == "gaussian":
            sigma = self.privacy.noise_multiplier * self.clip_norm
            agg_coefs, agg_intercepts = add_gaussian_noise_to_aggregate(
                agg_coefs, agg_intercepts, self.global_coefs, self.global_intercepts, sigma,
                np.random.default_rng(self.seed * 1000 + round_id))
            self.accountant.step()
        agg_duration = time.perf_counter() - t_agg
        self.global_coefs, self.global_intercepts = agg_coefs, agg_intercepts
        set_weights(self.base_model, agg_coefs, agg_intercepts)

        global_val, per_client_global = [], {}
        for cid in reports:
            s = self.clients[cid].split
            m = evaluate(self.base_model, s.X_val, s.y_val)
            per_client_global[cid] = {"val_accuracy": m["accuracy"]}
            if m["accuracy"] is not None:
                global_val.append(m["accuracy"])
        global_val_accuracy = sum(global_val) / len(global_val) if global_val else None

        version = self.registry.register(self.base_model, metrics={"global_val_accuracy": global_val_accuracy},
                                         round_id=round_id)
        self._audit("SERVER", "PUBLISH_GLOBAL_MODEL", {"round": round_id, "version": version,
                                                       "weights_sum": round(float(sum(weights)), 12)})
        down = payload_nbytes(self.global_coefs, self.global_intercepts) * len(updates)
        result = {
            "round_id": round_id, "participants": list(reports), "model_version": version,
            "global_val_accuracy": global_val_accuracy, "per_client_global": per_client_global,
            "client_reports": reports, "aggregation_weights": dict(zip(reports, weights)),
            "weights_sum": float(sum(weights)), "rejected": rejected, "skipped": skipped,
            "payload_bytes_up": int(sum(u.payload_bytes for u in updates)), "payload_bytes_down": int(down),
            "train_duration_s": train_time, "aggregation_duration_s": agg_duration,
            "round_duration_s": time.perf_counter() - t_round,
            "privacy": self.privacy_report(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.round_history.append(result)
        return result

    def run_rounds(self, n_rounds):
        results = []
        for _ in range(n_rounds):
            res = self.run_round()
            if res:
                results.append(res)
        return results

