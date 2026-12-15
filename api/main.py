"""
FedDefender API (Phase 2 integration surface). Thin layer over core.framework.FedDefender.
NOTE: state is still in memory; database persistence (Phase 3), routers/auth/CORS hardening (Phases 4 & 7)
come later and are NOT claimed here. /api/reset is still unauthenticated until Phase 7.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from core.framework import FedDefender
from data.classes import ATTACK_CLASSES
from data.dataset_validator import DatasetNotFoundError
from data.schema import DataValidationError
from ml.detector import ModelNotReadyError

log = logging.getLogger("feddefender.api")
STATE: Dict[str, Optional[FedDefender]] = {"fd": None}


def _boot():
    STATE["fd"] = FedDefender().setup()
    return STATE["fd"]


@asynccontextmanager
async def lifespan(app):
    try:
        _boot()
    except (DatasetNotFoundError, DataValidationError) as e:   # misconfigured real dataset: fail loudly, no fallback
        log.error("startup failed: %s", e)
        raise
    yield


app = FastAPI(title="FedDefender API", version="0.2.0-phase2", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
                   allow_methods=["GET", "POST"], allow_headers=["*"])


def fd() -> FedDefender:
    if STATE["fd"] is None:
        raise HTTPException(503, "framework not initialised")
    return STATE["fd"]


class RunRoundsRequest(BaseModel):
    n_rounds: int = Field(1, ge=1, le=50)
    participating_clients: Optional[list[str]] = None


class DetectRequest(BaseModel):
    client_id: str
    record: dict
    source_indicator: str = "unknown"
    data_origin: str = Field("SIMULATED", pattern="^(SIMULATED|DATASET_REPLAY|OBSERVED)$")


class ReplayRequest(BaseModel):
    client_id: str
    attack_category: str = "ATTACK"
    source_indicator: str = "198.51.100.23"


class AlertStatusRequest(BaseModel):
    status: str


@app.get("/api/health")
def health():
    return {"status": "ok", "initialised": STATE["fd"] is not None}


@app.get("/api/status")
def status():
    s = fd().status()
    return {"initialized": True, "clients": [c["client_id"] for c in s["clients"]], "current_model_version": s["model_version"],
            "rounds_completed": s["rounds"], "trained": s["trained"], "dataset": s["dataset"], "provenance": s["provenance"],
            "privacy": s["privacy"], "honeypots": s["honeypots"], "alerts": s["alerts"], "feedback": s["feedback"]}


@app.get("/api/clients")
def list_clients():
    return fd().server.client_summaries()


@app.post("/api/federated/run_rounds")
def run_rounds(req: RunRoundsRequest):
    f = fd()
    if req.participating_clients:
        out = [f.server.run_round(participating_clients=req.participating_clients) for _ in range(req.n_rounds)]
        out = [r for r in out if r]
    else:
        out = f.train(req.n_rounds)
    if not out:
        raise HTTPException(422, {"error": "no round could be aggregated", "failed_rounds": f.server.failed_rounds[-req.n_rounds:]})
    return {"results": out, "current_model_version": f.server.current_version()}


@app.get("/api/federated/history")
def federated_history():
    return fd().server.round_history


@app.get("/api/federated/audit_log")
def audit_log(limit: int = 200):
    return fd().server.audit_log[-limit:]


@app.get("/api/model/registry")
def model_registry():
    return fd().server.registry.history()


@app.get("/api/privacy")
def privacy():
    return fd().server.privacy_report()


@app.post("/api/detect")
def detect(req: DetectRequest):
    try:
        event, hp = fd().detect(req.record, req.client_id, req.source_indicator, req.data_origin)
    except DataValidationError as e:
        raise HTTPException(422, {"error": "invalid flow record", "problems": e.problems})
    except ModelNotReadyError as e:
        raise HTTPException(409, str(e))
    except KeyError:
        raise HTTPException(404, f"unknown client {req.client_id}")
    return {"event": event, "honeypot": hp}


@app.post("/api/events/replay")
def replay_event(req: ReplayRequest):
    f = fd()
    if req.client_id not in f.server.clients:
        raise HTTPException(404, f"unknown client {req.client_id}")
    if req.attack_category not in ATTACK_CLASSES + ["ATTACK"]:
        raise HTTPException(422, f"attack_category must be one of {ATTACK_CLASSES + ['ATTACK']}")
    try:
        rec, true_label = f.sample_record(req.client_id, req.attack_category)
        event, hp = f.detect(rec, req.client_id, req.source_indicator, "DATASET_REPLAY")
    except LookupError as e:
        raise HTTPException(404, str(e))
    except ModelNotReadyError as e:
        raise HTTPException(409, str(e))
    return {"event": event, "true_label": true_label, "honeypot": hp, "data_origin": "DATASET_REPLAY"}


@app.get("/api/events")
def list_events(limit: int = 50):
    return fd().processor.events_log[-limit:]


@app.get("/api/alerts")
def list_alerts(limit: int = 50, status: Optional[str] = None, client_id: Optional[str] = None):
    return fd().processor.alert_manager.list(status=status, client_id=client_id, limit=limit)


@app.post("/api/alerts/{alert_id}/status")
def set_alert_status(alert_id: str, req: AlertStatusRequest):
    try:
        return fd().processor.alert_manager.update_status(alert_id, req.status)
    except KeyError:
        raise HTTPException(404, "unknown alert")
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/api/honeypots")
def list_honeypots():
    return fd().controller.list_honeypots()


@app.get("/api/honeypots/events")
def list_honeypot_events(limit: int = 50):
    return fd().controller.list_events(limit)


@app.get("/api/honeypots/transitions")
def honeypot_transitions(limit: int = 200):
    return fd().controller.list_transitions(limit)


@app.get("/api/honeypots/rotations")
def honeypot_rotations():
    return fd().controller.rotation_history()


@app.post("/api/honeypots/enrich_training")
def enrich_training(client_id: Optional[str] = None):
    f = fd()
    if client_id and client_id not in f.server.clients:
        raise HTTPException(404, f"unknown client {client_id}")
    return {"ledger": f.enrich(client_id), "summary": f.feedback.summary()}


@app.get("/api/feedback/ledger")
def feedback_ledger():
    return fd().feedback.ledger


@app.get("/api/evaluation")
def evaluation():
    f = fd()
    if not f.server.is_trained():
        raise HTTPException(409, "no trained model yet")
    return f.evaluate()


@app.post("/api/evaluation/comparison")
def comparison(rounds: int = Query(5, ge=1, le=20)):
    return fd().comparison(rounds)


@app.get("/api/dataset/summary")
def dataset_summary():
    f = fd()
    return {"dataset": f.bundle.name, "provenance": f.bundle.provenance, "stats": f.bundle.stats,
            "partition": f.partition_report, "mapping": f.bundle.mapping_report, "preprocessing": f.preprocess_info}


@app.get("/api/attack_classes")
def attack_classes():
    return ATTACK_CLASSES


@app.post("/api/reset")
def reset():
    _boot()
    return {"status": "reset"}
