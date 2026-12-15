# FedDefender - Phase 2 Test Report

All results below were produced by commands executed in the development sandbox (Linux, Python 3.12.3).
**No test was run on Windows.** Re-run `python -m pytest tests -q` on your PC and report differences.

## 1. Results

| Environment | numpy / pandas / scikit-learn | Passed | Failed | Skipped |
|---|---|---|---|---|
| A (latest) | 2.5.4 / 3.0.6 / 1.9.1 | **129** | 0 | 0 |
| B (clean venv, older pins) | 1.26.4 / 2.1.4 / 1.4.2 | **129** | 0 | 0 |

Wall time ~11-18 s. One warning (Starlette's `httpx` TestClient deprecation notice) - harmless.

| File | Tests | Covers |
|---|---|---|
| test_aggregation.py, test_honeypot_policy.py, test_risk_score.py | 5 + 7 + 4 | Phase 1 tests (one assertion updated: CRITICAL -> HIGH) |
| test_label_consistency.py | 3 | Phase 1 class-order regression |
| test_aggregation_phase2.py | 10 | delta validation/clipping, FedAvg weights, noise, accountant, privacy labelling |
| test_federated_learning.py | 15 | 3 clients, versions, learning, poisoning/NaN rejection, failed round, missing clients, clipping, payload, DP modes, 3-way comparison |
| test_dataset_layer.py | 23 | 3 loaders, mapping, cleaning, errors/no-fallback, schema validation, categoricals, partitioning, leakage, federated scaler, small-dataset failure |
| test_detection.py | 19 | predictions from the model, every class, invalid inputs (10 cases), not-ready model, metrics vs independent sklearn computation, plots |
| test_risk_engine.py | 9 | formula == explanation, configurability, config validation, windowed frequency, alerts, lifecycle |
| test_honeypot_phase2.py | 12 | state machine, policy matrix, profile selection, rotation/cap, telemetry fields, expiry, history validity |
| test_feedback_loop.py | 8 | enrichment, duplicates, rejection rules, cap, retrain integration |
| test_integration_workflow.py | 10 | module chains, 25-step workflow, determinism, e2e on all 3 benchmark-format files, no-fallback, env config, timings, Phase 1 compatibility |
| test_api_smoke.py | 4 | health, 409/422/404 handling, full workflow via HTTP |
| **Total** | **129** | |

Defects found by this testing and fixed during Phase 2: small datasets exhausted class pools and crashed with an obscure
scikit-learn error (now an actionable `DataValidationError`); three tests had wrong assumptions and were corrected
(duplicate rows with excluded labels, telemetry risk level is authoritative, WEB_ATTACK needs ~5 repeats to reach HIGH).

## 2. End-to-end demo (`python run_demo.py`, synthetic dataset, seed 42)

25/25 workflow steps OK. Global model v7 on the pooled held-out test set (n = 452): accuracy 0.9978, macro-P 0.9985, macro-R 0.9965, macro-F1 0.9975.
Six replayed BRUTE_FORCE flows -> 6/6 correct, actions PREPARE, PREPARE, ACTIVATE, ACTIVATE, ROTATE, ROTATE; 4 alerts; 4 simulated interactions -> 4 enrichment rows accepted into enterprise-A (700 -> 704); retrain -> v7.

## 3. Local-only vs centralized RF vs federated (same pooled test set, 5 rounds x 3 epochs)

Single run (seed 42):

| Model | Accuracy | Macro-F1 | Train s | Payload bytes |
|---|---|---|---|---|
| local-only A / B / C | 0.9912 / 0.9934 / 0.9889 | 0.9915 / 0.9932 / 0.9906 | ~0.04 | 0 |
| centralized RF (pools raw data) | 1.0000 | 1.0000 | 0.28 | 185,152 raw-data bytes centralized |
| federated MLP | 0.9978 | 0.9975 | 0.34 | 308,400 (updates up+down, 5 rounds) |

Five seeds (1-5), pooled test accuracy: local-only mean of clients 0.9941 (sd 0.0020; worst client 0.9907), centralized RF 1.0000, federated 0.9996 (sd 0.0009).

**Interpretation:** on this synthetic data every approach is near ceiling. Federated is slightly better than local-only (~0.5 pt) and
slightly below the centralized RF, which uses a different model family and pools all raw data. The data cannot demonstrate a meaningful
federated advantage and **none is claimed**. Enriching enterprise-A with 4 rows changed its test accuracy by 0.0000 (0.9934 -> 0.9934).

## 4. Performance (synthetic, 2,104 training rows, this sandbox)

| Metric | Value |
|---|---|
| Dataset load / preprocess | 0.02 s / 0.02 s |
| Federated training, 6 rounds (3 clients) | ~0.46 s |
| Aggregation per round | < 0.1 ms |
| Mean inference | ~0.6-0.7 ms per record (300 records) |
| Update payload | 10,280 B per client per round (30,840 B up + 30,840 B down per round) |
| Total demo | ~1.7 s |

Real benchmark files are far larger; loader chunking and `max_rows_per_class` exist but large-file timings were **not** measured.

## 5. Not verified (be aware)
* Windows 10/11 execution; Python 3.10/3.11.
* Genuine CICIDS2017 / UNSW-NB15 / TON_IoT files (only format fixtures; column names from public documentation).
* Docker build; browser rendering of the regenerated static dashboard; behaviour under concurrent API calls (not thread-safe yet).
* Gaussian-DP epsilon values are computed by a hand-written RDP accountant checked only for monotonicity/behaviour, not against an independent library.
