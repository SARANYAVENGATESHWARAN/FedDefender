"""
FedDefender integration layer: wires dataset -> clients -> federated server -> detector -> risk engine ->
honeypot controller -> telemetry feedback -> retraining into ONE object. Every step calls the real module
functions; nothing here returns canned results.
"""
from __future__ import annotations

import time

import numpy as np

from core.settings import load_config, resolve_path
from data.classes import ATTACK_CLASSES
from data.dataset_loader import load_dataset
from data.dataset_partitioner import partition_clients
from honeypot.controller import HoneypotController
from honeypot.feedback import FeedbackManager
from honeypot.policies import load_profiles
from ml.comparison import run_comparison
from ml.detector import IntrusionDetector, ModelNotReadyError  # noqa: F401
from ml.evaluation import detailed_report
from ml.preprocessing import build_encoders, build_federated_splits
from server.federated_server import FederatedServer
from server.privacy import PrivacyConfig
from threat_engine.event_processor import EventProcessor


class FedDefender:
    def __init__(self, config=None, overrides=None):
        self.cfg = config if isinstance(config, dict) else load_config(config, overrides)
        self.timings = {}
        self.ready = False

    # ------------------------------------------------------------------ setup (workflow steps 1-5)
    def setup(self):
        cfg, seed = self.cfg, self.cfg["experiment"]["seed"]
        d, pc = cfg["dataset"], cfg["partition"]
        t = time.perf_counter()
        self.bundle = load_dataset(d["name"], d["paths"], seed=seed, n_total=d["synthetic_n_total"],
                                   max_rows_per_class=d["max_rows_per_class"])
        self.timings["dataset_load_s"] = time.perf_counter() - t
        self.schema, self.encoder = self.bundle.schema, build_encoders()

        parts, self.partition_report = partition_clients(
            self.bundle.df, pc["clients"], seed, pc["n_per_client"], pc["emphasis_share"], pc["benign_share"], pc["mode"])
        t = time.perf_counter()
        self.splits, self.scaler, self.raw_test, self.preprocess_info = build_federated_splits(
            parts, self.schema, self.encoder, seed, pc["val_fraction"], pc["test_fraction"],
            cfg["preprocessing"]["federated_scaler"])
        self.timings["preprocess_s"] = time.perf_counter() - t

        fl, m = cfg["federated"], cfg["model"]
        meta = {c["id"]: {"emphasis": c.get("emphasis", [])} for c in pc["clients"]}
        self.server = FederatedServer(
            self.splits, epochs_per_round=fl["epochs_per_round"], seed=seed, n_features=self.schema.n_features,
            hidden_layers=tuple(m["hidden_layers"]), learning_rate=m["learning_rate_init"],
            clip_norm=fl["update_clip_norm"], max_norm_reject=fl["update_max_norm_reject"],
            min_clients_required=fl["min_clients_required"], privacy=PrivacyConfig.from_config(fl["dp"]), client_meta=meta)
        self.detector = IntrusionDetector(self.schema, self.scaler, self._model_provider)

        hp, rk = cfg["honeypot"], cfg["risk_engine"]
        self.controller = HoneypotController(
            profiles=load_profiles(resolve_path(hp["profiles_path"])), repeated_offender_threshold=hp["repeated_offender_threshold"],
            max_rotations=hp["max_rotations"], idle_ttl_seconds=hp["idle_ttl_seconds"], risk_thresholds=rk["thresholds"],
            seed=seed, mode=hp["mode"])
        self.processor = EventProcessor(self.controller, config=rk)
        self.feedback = FeedbackManager(self.server.clients, self.schema, self.encoder, self.scaler, cfg["feedback"])
        self._rng = np.random.default_rng(seed)
        self.ready = True
        return self

    def _model_provider(self):
        return self.server.get_global_model(), self.server.current_version(), self.server.is_trained()

    # ------------------------------------------------------------------ federated training (6-10, 23-24)
    def train(self, rounds=None):
        rounds = rounds or self.cfg["federated"]["total_rounds"]
        t = time.perf_counter()
        res = self.server.run_rounds(rounds)
        self.timings["training_s"] = self.timings.get("training_s", 0.0) + time.perf_counter() - t
        return res

    # ------------------------------------------------------------------ detection -> risk -> honeypot (11-20)
    def detect(self, record, client_id, source_indicator="unknown", data_origin="SIMULATED", model_version_check=True):
        """record = raw flow dict. Raises DataValidationError / ModelNotReadyError / KeyError(client)."""
        if client_id not in self.server.clients:
            raise KeyError(client_id)
        pred = self.detector.predict(record)
        flow = self.schema.validate_record(record)
        event, hp = self.processor.process_prediction(client_id, pred, source_indicator, flow_features=flow,
                                                      data_origin=data_origin, model_version=pred["model_version"])
        event["inference_ms"] = pred["inference_ms"]
        return event, hp

    def sample_record(self, client_id, category=None, index=None):
        """A held-out TEST row of the client (raw features) with its true label - used for replay/simulation."""
        df = self.raw_test[client_id]
        if category == "ATTACK":
            df = df[df["label"] != "BENIGN"]
        elif category:
            df = df[df["label"] == category]
        if df.empty:
            raise LookupError(f"client {client_id} has no held-out test rows for category {category}")
        row = df.iloc[int(self._rng.integers(len(df))) if index is None else index]
        return {k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in self.schema.raw_features}, row["label"]

    # ------------------------------------------------------------------ feedback (19-24)
    def enrich(self, client_id=None):
        return self.feedback.enrich_pending(self.controller, client_id)

    def retrain(self, rounds=None):
        return self.train(rounds or self.cfg["feedback"]["retrain_rounds"])

    # ------------------------------------------------------------------ evaluation
    def evaluate(self):
        model = self.server.get_global_model()
        X = np.vstack([s.X_test for s in self.splits.values()])
        y = np.concatenate([s.y_test for s in self.splits.values()])
        out = {"pooled_test": detailed_report(y, model.predict(X), ATTACK_CLASSES), "per_client": {},
               "model_version": self.server.current_version(), "dataset": self.bundle.provenance}
        for cid, s in self.splits.items():
            out["per_client"][cid] = detailed_report(s.y_test, model.predict(s.X_test), ATTACK_CLASSES)
        return out

    def comparison(self, rounds=None):
        fl = self.cfg["federated"]
        return run_comparison(self.splits, rounds or fl["total_rounds"], fl["epochs_per_round"], self.cfg["experiment"]["seed"],
                              self.schema.n_features, tuple(self.cfg["model"]["hidden_layers"]), self.cfg["model"]["learning_rate_init"],
                              fl["update_clip_norm"], self.bundle.name)

    def status(self):
        return {"dataset": self.bundle.name, "provenance": self.bundle.provenance, "clients": self.server.client_summaries(),
                "model_version": self.server.current_version(), "trained": self.server.is_trained(),
                "rounds": len(self.server.round_history), "privacy": self.server.privacy_report(),
                "honeypots": self.controller.lifecycle_summary(), "alerts": self.processor.alert_manager.counts(),
                "events": len(self.processor.events_log), "feedback": self.feedback.summary()}

    # ------------------------------------------------------------------ the 25-step workflow
    def run_workflow(self, client_id=None, attack=None, n_events=6, source="198.51.100.23"):
        """Executes the complete end-to-end workflow using the real modules. Returns a step-by-step report."""
        steps = []

        def step(n, name, **details):
            steps.append({"step": n, "name": name, "status": "OK", "details": details})

        if not self.ready:
            self.setup()
        b = self.bundle
        step(1, "Load selected dataset", dataset=b.name, provenance=b.provenance, records=b.stats["total_records"])
        step(2, "Validate dataset", classes=b.stats["classes_available"], duplicates_removed=b.stats.get("duplicates_removed"),
             unmapped_excluded=b.stats.get("unmapped_rows_excluded"))
        step(3, "Preprocess data", n_model_features=self.schema.n_features, scaler=self.preprocess_info)
        step(4, "Create enterprise clients", clients=[c["client_id"] for c in self.server.client_summaries()])
        step(5, "Partition non-IID data", report={k: v["actual_per_class"] for k, v in self.partition_report["clients"].items()})
        v0 = self.server.current_version()
        res = self.train()
        step(6, "Train local MLP models", per_client={c: r["train_duration_s"] for c, r in res[-1]["client_reports"].items()})
        step(7, "Submit model updates", rounds=len(res), payload_bytes_up=sum(r["payload_bytes_up"] for r in res))
        step(8, "Validate updates", rejected=[r["rejected"] for r in res if r["rejected"]], clipped=[c for r in res for c, x in r["client_reports"].items() if x["clipped"]])
        step(9, "Aggregate with FedAvg", weights_sum=res[-1]["weights_sum"], weights=res[-1]["aggregation_weights"])
        step(10, "Publish global model", version_before=v0, version_after=self.server.current_version(), val_accuracy=res[-1]["global_val_accuracy"])

        client_id = client_id or next(iter(self.server.clients))
        emph = self.server.clients[client_id].emphasis
        attack = attack or next((a for a in emph if a in self.raw_test[client_id]["label"].unique()), "ATTACK")
        events, correct = [], 0
        for _ in range(n_events):
            rec, true_label = self.sample_record(client_id, attack)
            ev, hp = self.detect(rec, client_id, source, data_origin="DATASET_REPLAY")
            correct += ev["prediction"] == true_label
            events.append(ev)
        e0 = events[0]
        step(11, "Receive network-flow record", client=client_id, source=source, n_records=n_events, origin="DATASET_REPLAY (held-out test rows)")
        step(12, "Perform intrusion detection", model_version=e0["model_version"], inference_ms=e0["inference_ms"])
        step(13, "Predict attack category", predictions=[e["prediction"] for e in events], matches_ground_truth=f"{correct}/{n_events}")
        step(14, "Calculate threat risk", scores=[e["risk_score"] for e in events], levels=[e["risk_level"] for e in events], explanation=e0["risk_factors"]["explanation"])
        step(15, "Generate security events", event_ids=[e["event_id"] for e in events])
        alerts = [e["alert_id"] for e in events if e["alert_id"]]
        step(16, "Generate alerts when required", alerts=alerts)
        step(17, "Select honeypot policy", actions=[e["honeypot_action"] for e in events])
        hs = self.controller.lifecycle_summary()
        step(18, "Prepare or activate honeypot", by_state=hs["by_state"], transitions=[(t["from_state"], t["to_state"]) for t in self.controller.transitions])
        step(19, "Simulate interaction / rotation", rotations=self.controller.rotation_history())
        step(20, "Collect telemetry", telemetry_events=len(self.controller.telemetry), observation_type="SIMULATED_INTERACTION")
        pre_eval = self.evaluate()
        n0 = self.server.clients[client_id].split.n_train
        ledger = self.enrich(client_id)
        acc = [e for e in ledger if e["status"] == "ACCEPTED"]
        step(21, "Extract eligible features", eligible=len(acc), rejected={e["reason"]: 1 for e in ledger if e["status"] == "REJECTED"})
        step(22, "Enrich local dataset", client=client_id, n_train_before=n0, n_train_after=self.server.clients[client_id].split.n_train)
        v1 = self.server.current_version()
        res2 = self.retrain()
        step(23, "Perform another federated round", round_id=res2[-1]["round_id"] if res2 else None, participants=res2[-1]["participants"] if res2 else None)
        post_eval = self.evaluate()
        step(24, "Publish new global model", version_before=v1, version_after=self.server.current_version())
        step(25, "Record workflow results", events=len(self.processor.events_log), alerts=len(self.processor.alerts), enrichment=self.feedback.summary())
        return {"steps": steps, "events": events, "enrichment_ledger": ledger, "status": self.status(), "timings": self.timings,
                "pre_enrichment_eval": pre_eval, "post_enrichment_eval": post_eval, "client_id": client_id, "attack": attack}
