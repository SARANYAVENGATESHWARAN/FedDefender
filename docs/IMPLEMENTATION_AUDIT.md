# FedDefender — Phase 1 Implementation Audit

Scope: every Python, config, dashboard, Docker and test file in the uploaded
`cyber-defense-framework.zip` (≈1,750 lines of Python, 10 packages).

**How to read the evidence tags**

- **[RAN]** — I executed it in my sandbox (Linux, Python 3.12.3, numpy 2.5.4,
  pandas 3.0.6, scikit-learn 1.9.1). These results are *not* from your Windows PC.
- **[READ]** — established by reading the code only; not executed.
- **[NOT BUILT]** — Docker is not available in my sandbox, so Docker findings are by inspection.

---

## 1. Existing architecture

```
 data/generate_dataset.py ──► ml/preprocessing.py ──► clients/local_training.py
   (synthetic, 20 features,      (clean, scale,          (local MLP training,
    5 classes, non-IID split)     70/15/15 split)         returns weights only)
                                                              │ ModelUpdate
                                                              ▼
 api/main.py ◄────────────────────────────────────  server/federated_server.py
   (FastAPI, in-memory STATE)                          validate → clip → (DP) → FedAvg
        │                                              server/model_registry.py (pickle, RAM)
        ▼
 threat_engine/event_processor.py ─► clients/inference.py ─► threat_engine/risk_score.py
        │
        ▼
 honeypot/controller.py ◄── honeypot/policies.py ◄── honeypot/profiles/profiles.json
   (simulated, in-process)

 database/models.py + database/db.py   ← defined, NEVER IMPORTED by the app
 dashboard/index.html                  ← static snapshot generated from run_demo.py output
 configs/config.yaml                   ← NEVER READ by any code
```

## 2. Module status

| # | Module | Verdict | Evidence |
|---|---|---|---|
| 1 | Federated learning | **Partial** | FedAvg, validation, clipping, model versions work and are unit-tested. Missing: persistent rounds/updates, formal centralized-vs-local-vs-federated comparison, configurable DP with documented limits, correct update-norm semantics (see B2/B3). |
| 2 | Intrusion detection | **Partial** | 5-class MLP works (99.6 % pooled test accuracy on synthetic data [RAN]). Missing: per-class precision/recall, confusion matrix exposed by API, flow-submission endpoint with validation. **Class-name bug found and fixed (B1).** |
| 3 | Real dataset integration | **Missing** | Only the synthetic generator. No CSV upload, column validation, label mapping, categorical handling or dataset stats. |
| 4 | Risk engine | **Partial** | Weighted formula + factor breakdown exist and match the documented formula. Weights/threshold are hard-coded, not read from config; 4 levels (incl. CRITICAL) vs 3 requested; no alert lifecycle. |
| 5 | Dynamic honeypots | **Partial** | Simulated controller, 4 profiles, policy engine. Lifecycle is incomplete (B6): no state history, no rotation history, no TTL/deactivation. |
| 6 | Telemetry feedback loop | **Partial** | Works in `run_demo.py` and one API call, but enrichment is a single averaged synthetic row and labels come from the model's own prediction (B7). No validation step, no provenance flag. |
| 7 | Database integration | **Not wired** | 8 ORM models exist; **nothing imports them** [RAN: grep]. Nothing persists across restart. Schema also lacks a model-version table and several needed columns (§5). |
| 8 | FastAPI backend | **Partial** | 15 endpoints, all in one 243-line file over in-memory state. No auth, no `/health`, no DELETE/PUT, unvalidated inputs, deprecated startup hook, permissive CORS. |
| 9 | Dashboard | **Not live** | Static HTML with data baked in at build time; **zero `fetch` calls** [RAN: grep]. Needs internet for React/Babel/fonts from CDNs. |
| 10 | Event simulation | **Missing** | Only `run_demo.py` (one scripted run) and `/api/events/replay`. No start/pause/stop, no benign/suspicious generators. |
| 11 | Security | **Minimal** | No auth, no secrets handling, `pickle` registry, open CORS, unauthenticated `/api/reset`. |
| 12 | Testing | **Partial** | 16 original unit tests, all passing [RAN]. None for API, DB, ML pipeline, telemetry, feedback loop, errors or end-to-end. |
| — | Windows deployment | **Missing** | README uses `source venv/bin/activate`; no `.bat` scripts. |
| — | Documentation | **1 of 10** | Only README.md (+ PROGRESS.md). Nine required documents don't exist. |

## 3. Verified bugs and defects

### B1 — Attack classes reported under the wrong names — **CRITICAL, FIXED**
`LabelEncoder` sorts alphabetically (`BENIGN, BRUTE_FORCE, DOS, PROBE, WEB_ATTACK`);
`clients/inference.py` maps model output back through `ATTACK_CLASSES`
(`BENIGN, DOS, PROBE, BRUTE_FORCE, WEB_ATTACK`). [RAN] On the original code,
true DOS was reported as PROBE, true PROBE as BRUTE_FORCE, and true BRUTE_FORCE
as DOS (100/100 samples each). Consequences: wrong honeypot profile and severity
weight, mislabeled enrichment data, and a dashboard/`demo_results.json` that
displayed wrong attack names. The demo even had a workaround that silently fell
back when it couldn't find the "BRUTE_FORCE" prediction it expected.

*Fix:* `ml/preprocessing.py` now has a `ClassEncoder` pinned to `ATTACK_CLASSES`
(same `.transform/.inverse_transform` interface). Regression tests in
`tests/test_label_consistency.py`; [RAN] 2 of 3 fail on the original code and
all pass on the fixed code. `demo_results.json` and `index.html` were regenerated.

### B2 — Clipping/validation act on absolute weights, not the update [READ]
`validate_update` and `clip_update` measure the norm of the client's full weight
tensors, not the delta from the global model. For FL robustness and any DP claim
the quantity bounded must be the *update* (Δw). Also, `clip_update` excludes
intercepts when computing the norm but scales them. Absolute-weight norms grow as
the model trains, so the fixed thresholds (10 / 50) are not meaningful.
*Plan:* switch to Δw (including biases), keep the existing function names/tests.

### B3 — Differential privacy is not wired and not meaningful as written [READ]
`add_dp_noise` adds Gaussian noise with a bare `noise_multiplier`; there is no
sensitivity bound tied to clipping, no accountant, no ε/δ. The API constructs
`FederatedServer` without reading `dp_noise_multiplier` from config at all.
*Plan:* configurable noise calibrated to the clip norm, documented as
"noise-injection with no formal (ε, δ) guarantee" unless an accountant is added.

### B4 — `config.yaml` is decorative [RAN: grep found zero uses]
Client definitions, round count, epochs, risk weights, activation threshold and
repeated-offender threshold are duplicated as literals in `api/main.py`,
`run_demo.py`, `controller.py` (`>= 2`) and `risk_score.py`.

### B5 — Partitions are smaller than requested [RAN]
Config asks for 1,400 records per client; actual: A=1,110, B=790, C=1,190.
The WEB_ATTACK pool (300 rows) and others are exhausted. Client B trains on 553 rows.

### B6 — Honeypot lifecycle gaps [RAN + READ]
After the fix, the demo sequence is MEDIUM → MEDIUM → HIGH, and the third event
goes **PREPARE → ROTATE without ever ACTIVATE**, because "repeated offender"
counts *all* prior events from the source, not prior *activations*. Also: `ROTATED`
state is set and immediately overwritten with `ACTIVE`; no transition history;
no cap on rotations; honeypots never deactivate.

### B7 — Feedback loop weaknesses [READ]
- Training label = the model's own predicted class (self-labeling): errors or an
  attacker steering predictions get reinforced. Needs eligibility rules
  (min confidence, min honeypot interactions, dedup) and a provenance flag.
- Features absent from telemetry are filled with raw `0.0` then scaled, which is
  not a neutral value for real datasets.
- `run_demo.py` repeats one row ×15, which just overweights it.

### B8 — Unbounded, never-decaying in-memory state [READ]
`events_log`, `alerts`, `telemetry`, `recent_event_counts` grow forever. "Frequency"
counts benign events too, so it is not a measure of *suspicious* repetition.

### B9 — Scaler fitted on the union of all data before partitioning [READ]
`StandardScaler.fit(full df)` means every "independent" client is normalized with
global statistics. The code comment calls this "not a privacy leak"; it is in fact
a centralization step. *Plan:* federated scaler (clients send mean/var/count,
server combines) or document as a limitation.

### B10 — API weaknesses [RAN]
- `POST /api/reset` works with no authentication (200).
- CORS: an `Origin: http://evil.com` preflight was echoed back with credentials allowed.
- `n_rounds` is unvalidated (−5 → silent no-op; a huge value → long blocking call).
- `@app.on_event("startup")` is deprecated; enrichment takes query params, not a body.

### B11 — `pickle` model registry [READ]
Fine in RAM; unsafe the moment models are persisted or loaded from a file. *Plan:*
store weights as `.npz` + JSON metadata (no pickle).

### B12 — Docker files would not work [NOT BUILT, by inspection]
`COPY ../requirements.txt` escapes the build context; `Dockerfile.dashboard` runs
`dashboard/app.py` (doesn't exist) via Streamlit (not used); `Dockerfile.honeypot`
runs `python -m honeypot.controller`, which has no `__main__` and exits;
`requirements.txt` lists unused `streamlit`/`plotly` and is unpinned.

### B13 — Misc
`run_demo.py` writes `dashboard/demo_results.json` relative to the current
directory (breaks if run from elsewhere). README commands are Linux-only.

## 4. Interpretation caution on current accuracy numbers

The data is synthetic with class-specific mean shifts, so ~99–100 % accuracy
(MLP 99.6 %, centralized RF 100 % [RAN]) demonstrates the *pipeline*, not
real-world detection ability. Every result must stay labelled "synthetic" until a
real benchmark is loaded. A first, unpolished probe [RAN, one seed, 30 epochs] of
local-only MLPs on the pooled test set gave A 0.996 / B 0.843 / C 0.746 versus
0.996 for the federated model — so the federated advantage is visible for B and C
but not A. I will measure this properly (multiple seeds) in Module 1 rather than
quote these.

## 5. Database limitations (Module 7)

Models are unused; additionally: no `ModelVersion` table (versions live in RAM);
`SecurityEvent` lacks source indicator, risk level/factors, honeypot action;
`Alert` has no timestamp or ack/resolve fields; `HoneypotEvent` lacks client and
session stats; `FederatedRound` lacks model version and per-client metrics;
`ModelUpdateRecord` lacks metrics; no honeypot state-transition table; no
indexes; no migrations; `datetime` columns but code passes ISO strings.

## 6. Dashboard limitations (Module 9)

Static snapshot; no polling or WebSockets; no loading/empty/error states; CDN
dependency (needs internet); in-browser Babel compile; no confusion matrix,
detection history, DB/audit view or system-health panel; no simulation controls.

## 7. Security limitations (Module 11)

No authentication or roles; no audit persistence; open CORS; unauthenticated
destructive endpoint; no rate or resource limits; pickle; no secrets/env handling
(`DATABASE_URL` is the only env var); no input schema for flow records.

## 8. Deployment limitations

No Windows scripts; unpinned dependencies (I ran on very new library versions —
your PC may differ); relative SQLite path depends on the working directory;
Docker files broken (B12).

## 9. Development roadmap

| Phase | Work | Exit gate |
|---|---|---|
| **1** ✔ | Audit; fix B1; regenerate demo outputs | 19/19 tests pass [RAN] |
| **2** | Central `config` loader (B4); dataset module + CSV loader/validator + label mapping (Mod 3); FL fixes B2/B3/B5/B9 + centralized/local/federated comparison (Mod 1); per-class metrics (Mod 2); risk config + levels (Mod 4); honeypot lifecycle B6 + history (Mod 5); eligibility-gated feedback B7 (Mod 6) | New unit tests per fix; full suite green |
| **3** | Revised SQLAlchemy schema, repository layer, Alembic (or `create_all` + versioned schema), safe model storage (B11) | Persistence-after-restart test |
| **4** | Split `api/main.py` into routers; auth (API key), validation, `/health`, CORS from env, pagination; DELETE/PUT where meaningful | API tests via `TestClient`, error-path tests |
| **5** | Dashboard served by FastAPI, vendored JS (offline), polling, all 7 sections, loading/empty/error states | Manual + automated smoke test of every endpoint the UI calls |
| **6** | Simulator (start/pause/stop/benign/suspicious/select client), all 22 workflow steps | End-to-end pytest of the full workflow |
| **7** | Security hardening, resource limits, audit trail, full pytest report | Complete suite, honest pass/fail/skip counts |
| **8** | `start_project.bat`, `stop_project.bat`, `run_tests.bat`, `initialize_database.bat`; Windows guides | You run them on your PC and report back |
| **9** | Optional cloud plan (docs only until local works) | — |
| **10** | Full workflow verification, the 9 remaining documents, final ZIP | — |

## 10. Expected final folder structure

```
cyber-defense-framework/
  api/            main.py, deps.py (auth, db session), routers/{health,datasets,clients,
                  federated,models,detection,threat,events,alerts,honeypots,
                  telemetry,enrichment,simulation,dashboard,audit}.py, schemas.py
  core/           settings.py (config.yaml + env), logging_setup.py, security.py
  data/           generate_dataset.py, loaders.py, label_maps.py, validation.py, uploads/ (gitignored)
  ml/             model.py, preprocessing.py, evaluation.py, comparison.py
  server/         aggregation.py, federated_server.py, model_registry.py
  clients/        local_training.py, inference.py
  threat_engine/  risk_score.py, event_processor.py
  honeypot/       controller.py, policies.py, lifecycle.py, profiles/
  simulation/     generator.py, runner.py
  database/       models.py, db.py, repositories.py, migrations/
  dashboard/      index.html, app.js, vendor/, styles.css   (served at /dashboard)
  scripts/        windows/*.bat
  tests/          unit/, api/, db/, integration/, e2e/
  docs/           the 10 required documents + IMPLEMENTATION_AUDIT.md
  configs/        config.yaml, .env.example
  docker/         (repaired, optional)
```

## 11. Changes already made in Phase 1

| File | Change |
|---|---|
| `ml/preprocessing.py` | `LabelEncoder` → `ClassEncoder` pinned to `ATTACK_CLASSES` (fixes B1) |
| `tests/test_label_consistency.py` | New: 3 regression tests |
| `dashboard/demo_results.json`, `dashboard/index.html` | Regenerated with correct class names |
| `docs/IMPLEMENTATION_AUDIT.md` | This document |

Nothing else was modified or deleted.


---

## 12. Phase 2 status of the findings above (updated 2026-12-15)

| ID | Finding | Status | How |
|---|---|---|---|
| B1 | Class names mis-mapped | Fixed (Phase 1) | `ClassEncoder` |
| B2 | Clip/validate on absolute weights | **Fixed** | delta-based, includes biases (`server/aggregation.py`) |
| B3 | Meaningless DP | **Fixed / relabelled** | `server/privacy.py`: off / experimental_noise (no claim) / gaussian + RDP accountant with listed assumptions |
| B4 | `config.yaml` unused | **Mostly fixed** | `core/settings.py`; `model.type`, `api.*`, `database.url` still unread (documented in the file) |
| B5 | Partitions smaller than requested | **Fixed** | larger synthetic pool; shortfalls reported; <40-row clients abort with guidance |
| B6 | Honeypot lifecycle gaps | **Fixed** | state machine, ROTATE only from ACTIVE, rotation history, cap, expiry |
| B7 | Feedback-loop weaknesses | **Mitigated** | eligibility rules, flow-feature rows, dedup, cap, ledger, provenance. Residual: self-labelling with simulated confirmation |
| B8 | Unbounded in-memory state | **Partially fixed** | events/alerts bounded; frequency windowed and suspicious-only. Telemetry/transition lists still unbounded until Phase 3 |
| B9 | Central scaler | **Fixed** | federated scaler (residual: mean/variance shared) |
| B10 | API weaknesses | **Partly fixed** | n_rounds validated, CORS restricted to localhost, lifespan instead of `on_event`, body validation. `/api/reset` still unauthenticated (Phase 7) |
| B11 | pickle registry | Open (Phase 3) | |
| B12 | Docker files | Open (Phases 8-9) | |
| B13 | Misc | **Partly fixed** | `run_demo.py` uses project-root paths; README commands updated (Windows scripts in Phase 8) |
