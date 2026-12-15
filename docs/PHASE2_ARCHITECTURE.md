# FedDefender - Phase 2 Architecture

## 1. Component map

```
                      configs/config.yaml  (+ env overrides)  --> core/settings.py
                                                   |
   data/dataset_loader ---> DatasetBundle --> data/dataset_partitioner --> per-client DataFrames
   (synthetic | cicids2017 | unsw_nb15 | ton_iot)                              |
          |  validator + mapper (+ original_label kept)                         v
          |                                       ml/preprocessing.build_federated_splits
          |                       split train/val/test FIRST -> client-local stats -> federated scaler
          v                                                                      |
   data/schema.FeatureSchema  <-- same vectorisation for training, replay and API --+
                                                                                 v
                    clients/ClientNode x3 (own split, status, history)  <--- server/FederatedServer
                           local MLP training -> ModelUpdate (weights only)     validate(delta) -> clip -> [privacy] -> FedAvg -> registry vN
                                                                                 |
   record --> ml/IntrusionDetector --(global model vN)--> prediction ------------+
                                                             |
                                          threat_engine/EventProcessor (risk + explanation + alert)
                                                             |
                                          honeypot/HoneypotController (policy + state machine + simulated telemetry)
                                                             |
                                          honeypot/FeedbackManager (eligibility -> validated flow row -> ClientNode.add_training_sample)
                                                             |
                                          FederatedServer.run_round()  -> registry vN+1
```
`core/framework.py::FedDefender` owns one instance of each box and exposes `setup()`, `train()`, `detect()`, `enrich()`,
`retrain()`, `evaluate()`, `comparison()`, `run_workflow()`. `api/main.py` is a thin wrapper over it.

## 2. Key design decisions (and why)

| Decision | Reason |
|---|---|
| **Class order pinned to `data.classes.ATTACK_CLASSES`** via `ClassEncoder` | Phase 1 audit B1: alphabetical `LabelEncoder` vs `ATTACK_CLASSES` order mislabelled attacks |
| **Schema-driven features** (`FeatureSchema`) | Real datasets have different columns. One object validates records, one-hot encodes categoricals with a fixed public vocabulary, applies the optional signed-log transform, and fixes feature order |
| **Federated scaler** | No central pass over private rows. Each client sends (n, mean, M2) of its TRAIN split; the server combines them (Chan's formula). Split happens before any statistic. Residual leakage: per-feature mean/variance are shared |
| **Validation/clipping on the update (delta)** | Absolute-weight norms grow with training and make thresholds meaningless (audit B2). Biases included |
| **Round fails if < `min_clients_required` valid updates** | A single surviving (possibly poisoned) update must not become the global model silently |
| **Feedback adds the *flagged flow's own features*, not telemetry statistics** | Simulated session statistics (bytes, seconds) are not in the units of the IDS feature space; injecting them (Phase 1) corrupts data. The honeypot interaction acts as label confirmation |
| **Honeypot lifecycle as a validated state machine** | `None -> PREPARED -> ACTIVE <-> ROTATED -> DEACTIVATED`; ROTATE only from ACTIVE; every transition logged with reason and trigger event |
| **3 risk levels** (CRITICAL merged into HIGH) | Requirement; thresholds configurable and validated |
| **No real honeypot code path** | `honeypot.mode` other than `simulated` is refused at config validation and at controller construction |

## 3. Risk formula (unchanged from Phase 1)

```
risk = 0.35*confidence + 0.20*frequency + 0.30*severity + 0.15*honeypot_evidence        (weights configurable, must sum to 1)
confidence = model confidence (0 for BENIGN)     frequency = min(suspicious events from source in window, cap) / cap
severity   = DOS .9, BRUTE_FORCE .7, WEB_ATTACK .6, PROBE .4                              honeypot_evidence = 1 if the source already interacted with a decoy
LOW < 0.35 <= MEDIUM < 0.60 <= HIGH             (configurable)
```
Every event carries `risk_factors.contributions` (their sum equals `raw_total`), the weights, thresholds and a text explanation.
Frequency counts only suspicious predictions (Phase 1 counted benign traffic too) inside a sliding window (default 600 s).

## 4. Honeypot lifecycle

```
risk LOW  -> MONITOR  (nothing created)
risk MED  -> PREPARE  (None -> PREPARED; profile chosen by category + risk suitability + priority)
risk HIGH -> ACTIVATE (PREPARED -> ACTIVE, simulated interaction + telemetry)
risk HIGH and source already had >= 2 interactions and honeypot ACTIVE and rotations < max
          -> ROTATE   (ACTIVE -> ROTATED -> ACTIVE; alternate profile, or re-keyed port if none)
```
Profile fields: service, banner, port, trigger_categories, risk_suitability, activation_policy(prepare_at/activate_at),
priority, enabled, simulated=true.

## 5. Dataset support (mappings; unmapped labels are excluded and reported, never forced)

| Source label | Category | Notes |
|---|---|---|
| CICIDS2017: BENIGN / DoS Hulk, GoldenEye, slowloris, Slowhttptest, DDoS / PortScan / FTP-Patator, SSH-Patator / Web Attack (Brute Force, XSS, Sql Injection) | BENIGN / DOS / PROBE / BRUTE_FORCE / WEB_ATTACK | Bot, Infiltration, Heartbleed excluded |
| UNSW-NB15 `attack_cat`: Normal / DoS / Reconnaissance | BENIGN / DOS / PROBE | No brute-force or web category exists; Analysis, Fuzzers, Exploits, Generic, Backdoor, Shellcode, Worms excluded |
| TON_IoT `type`: normal / dos, ddos / scanning / password / injection, xss | BENIGN / DOS / PROBE / BRUTE_FORCE / WEB_ATTACK | backdoor, mitm, ransomware excluded; `injection` is a judgement call (SQL/command injection -> WEB_ATTACK) |

Loader behaviour: normalised column names (`" Flow Duration"` -> `flow_duration`), required-column check with a list of
what is missing, numeric coercion, +/-inf -> NaN -> 0.0 (counted in stats), categorical lower-casing + fixed vocabulary
with an `__other__` bucket, de-duplication, per-class cap (`max_rows_per_class`), chunked reading. Original label kept in
`original_label`. Partitioning draws rows without replacement (clients disjoint); unavailable emphasis classes are replaced
by a documented rotation over the available attack classes; shortfalls are reported; a client with < 40 rows aborts with
an actionable message.

**Verification caveat:** column names come from public documentation. They were verified only against fixtures that
reproduce the documented layout, not against the genuine files.

## 6. Privacy modes (`federated.dp.mode`)

| Mode | What it does | Claim |
|---|---|---|
| `off` (default) | plain FedAvg with update validation + clipping | none |
| `experimental_noise` | Gaussian noise on each client's absolute weights | **none** - not DP |
| `gaussian` | clip delta to C -> FedAvg -> add N(0,(zC)^2) to the aggregate -> RDP accountant -> (epsilon, delta) | client-level DP **under stated assumptions**: sensitivity bounded by C, aggregation weights treated as public constants, no subsampling amplification, trusted server, scaler statistics and enriched rows outside the accounting. With 3 clients this is a demonstration |

## 7. Data-origin labelling

| Field | Values |
|---|---|
| event.`data_origin` / telemetry.`flow_origin` | `DATASET_REPLAY` (held-out dataset rows), `SIMULATED`, `OBSERVED` (reserved; nothing produces it yet) |
| telemetry.`observation_type` | always `SIMULATED_INTERACTION` |
| dataset provenance | `SYNTHETIC (...)` or `USER-SUPPLIED <name> CSV FILE(S)` |
