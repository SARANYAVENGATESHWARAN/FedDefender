# FedDefender - Federated Learning-Based Adaptive Cyber Defense Framework

Privacy-preserving, collaborative intrusion detection across simulated enterprise clients, combined with an
adaptive (simulated) dynamic-honeypot layer that feeds validated telemetry back into local model training.

**Status: Phase 2 (core modules) complete. Phases 3-10 (database, full API, live dashboard, simulator,
security hardening, Windows scripts/guides, cloud plan, final docs) are NOT done yet.**
See `docs/PHASE2_IMPLEMENTATION_REPORT.md` for exactly what exists and what does not, and
`docs/PHASE2_TEST_REPORT.md` for the actual test results.

## What works now

| Module | Implementation |
|---|---|
| 1 Federated learning | 3 independent `ClientNode`s, local MLP training, delta-based validation + clipping, sample-weighted FedAvg (weights asserted = 1), versioned registry, per-round audit log, local-only vs centralized-RF vs federated comparison, configurable privacy modes (see limits below) |
| 2 Intrusion detection | Schema-validated flow records -> federated scaler -> global MLP -> class + confidence + benign/malicious; per-class P/R/F1, confusion matrix, plots |
| 3 Datasets | `synthetic` (default), `cicids2017`, `unsw_nb15`, `ton_iot` loaders with column validation, cleaning, label mapping, non-IID partitioning. Real files are **never downloaded automatically and never silently replaced by synthetic data** |
| 4 Risk engine | Configurable weighted score, LOW/MEDIUM/HIGH, per-factor explanation, suspicious-only sliding-window frequency, alert manager (ids, status lifecycle, no duplicates) |
| 5 Honeypots | Simulated only. Validated state machine MONITOR -> PREPARE -> ACTIVATE -> ROTATE, 6 profiles, rotation history, telemetry, idle expiry |
| 6 Feedback loop | Telemetry -> eligibility rules -> validated flow features -> owning client's training set -> retrain -> new global version, with an auditable ledger |

## Quick start (generic; Windows scripts and guide arrive in Phase 8)

```
python -m venv venv
venv\Scripts\activate            (Windows cmd)   |   source venv/bin/activate   (Linux/macOS)
pip install -r requirements.txt
python run_demo.py                 # full 25-step workflow on the synthetic dataset, ~2 s
python -m pytest tests -q          # 129 tests
uvicorn api.main:app --port 8000   # API docs at http://127.0.0.1:8000/docs
python dashboard/build_dashboard.py  # rebuild the static dashboard from the last demo run
```
> Verified on Linux (Python 3.12) only. The commands above have not yet been executed on Windows.

## Choosing a dataset

```
python run_demo.py                                   # synthetic (default)
python run_demo.py --dataset ton_iot --paths C:\data\Train_Test_Network.csv
python run_demo.py --dataset cicids2017 --paths C:\data\MachineLearningCVE\
python run_demo.py --dataset unsw_nb15 --paths C:\data\UNSW_NB15_training-set.csv --n-per-client 2000
```
or set `dataset.name` / `dataset.paths` in `configs/config.yaml` (env: `FEDDEFENDER_DATASET`,
`FEDDEFENDER_DATASET_PATHS`, `FEDDEFENDER_SEED`). `data/samples/` holds tiny **format-only** stand-ins so you can try
the loaders; they are not real benchmark data. The loaders are verified against those fixtures only - not against the
genuine benchmark files, which were not available. Check `docs/PHASE2_ARCHITECTURE.md` for column lists and label maps.

## Honest limitations

* **Synthetic results prove the pipeline, not real-world detection.** Classes are separable by construction
  (centralized RF = 100%, federated ~99.8%, local-only ~99.1% on the held-out pooled test set).
* **Differential privacy:** default is `off`. `gaussian` mode applies update clipping + Gaussian noise + an RDP accountant
  under stated assumptions (client-level, trusted server, weights treated as public, no subsampling) and is only a
  demonstration with 3 clients. `experimental_noise` is **not** DP.
* **Honeypots are simulated.** Telemetry is tagged `SIMULATED_INTERACTION`; flows are tagged `DATASET_REPLAY`/`SIMULATED`.
  No real traffic is observed or generated. Because the confirmation is simulated, the feedback loop demonstrates the
  mechanism - it does not prove that honeypot data improves real detection.
* State is in memory until Phase 3; `/api/reset` is unauthenticated until Phase 7; Docker files are still the Phase 1
  versions (known broken, see audit B12).

## Project structure

```
core/         settings.py (config loader), framework.py (integration layer + 25-step workflow)
data/         dataset_loader/validator/mapper/partitioner, synthetic_dataset, schema, loaders/{cicids2017,unsw_nb15,ton_iot}, samples/
ml/           model, preprocessing, federated_scaler, detector, evaluation, comparison
clients/      client_node, local_training, inference
server/       aggregation, privacy, federated_server, model_registry
threat_engine/ risk_score, alerts, event_processor
honeypot/     policies, lifecycle, controller, feedback, profiles/profiles.json
api/          main.py (Phase 2 integration surface)
database/     SQLAlchemy models (not yet connected - Phase 3)
dashboard/    static dashboard (Phase 1 design, rebuilt from demo data; live version in Phase 5)
tests/        129 tests (see docs/PHASE2_TEST_REPORT.md)
docs/         PROGRESS, IMPLEMENTATION_AUDIT, PHASE2_* reports, figures/
```
