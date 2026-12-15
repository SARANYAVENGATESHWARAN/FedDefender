"""
End-to-end FedDefender demo (Phase 2). Runs the real 25-step workflow through the integrated framework and
writes dashboard/demo_results.json (consumed by dashboard/build_dashboard.py) plus figures in docs/figures/.

    python run_demo.py                       # synthetic dataset (default quick start)
    python run_demo.py --dataset ton_iot --paths path\\to\\Train_Test_Network.csv

Every number printed or saved is produced by models trained and evaluated in this run.
"""
import argparse
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.framework import FedDefender                                   # noqa: E402
from data.classes import ATTACK_CLASSES                                   # noqa: E402
from ml.evaluation import plot_comparison_bars, plot_confusion_matrix, plot_round_accuracy   # noqa: E402
from ml.comparison import summarize                                       # noqa: E402
from data.dataset_validator import DatasetNotFoundError                   # noqa: E402
from data.schema import DataValidationError                               # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None, help="synthetic | cicids2017 | unsw_nb15 | ton_iot")
    ap.add_argument("--paths", nargs="*", default=None, help="CSV file(s)/folder(s) for a real benchmark")
    ap.add_argument("--n-per-client", type=int, default=None, help="rows per enterprise client (lower it for small CSV files)")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    ov = {}
    if a.dataset:
        ov["dataset"] = {"name": a.dataset, "paths": a.paths or []}

    if a.n_per_client:
        ov["partition"] = {"n_per_client": a.n_per_client}
    t0 = time.perf_counter()
    try:
        fd = FedDefender(overrides=ov).setup()
    except (DatasetNotFoundError, DataValidationError) as e:
        print(f"\nDATASET ERROR: {e}", file=sys.stderr)
        sys.exit(2)
    print(f"Dataset      : {fd.bundle.name}  [{fd.bundle.provenance}]")
    print(f"Records      : {fd.bundle.stats['total_records']}   classes: {fd.bundle.stats['class_distribution']}")
    for cid, r in fd.partition_report["clients"].items():
        print(f"  {cid}: n={r['actual_total']} emphasis={r['emphasis']} {r['actual_per_class']} {('shortfall ' + str(r['shortfall'])) if r['shortfall'] else ''}")

    rep = fd.run_workflow(n_events=6)
    print("\n=== 25-step workflow ===")
    for s in rep["steps"]:
        print(f"  {s['step']:>2}. {s['name']:<38} {s['status']}")
    ev = fd.evaluate()
    p = ev["pooled_test"]
    print(f"\nGlobal model v{ev['model_version']} on pooled held-out test set: acc={p['accuracy']:.4f} macro-P={p['precision']:.4f} "
          f"macro-R={p['recall']:.4f} macro-F1={p['f1']:.4f}  (n={p['n_samples']})")
    print(p["classification_report"])

    print("Running local-only vs centralized-RF vs federated comparison (fresh models)...")
    cmp_ = fd.comparison()
    print(f"{'model':<26}{'acc':>8}{'prec':>8}{'rec':>8}{'f1':>8}{'train_s':>9}{'payload_B':>12}")
    for r in summarize(cmp_):
        print(f"{r['model']:<26}{r['accuracy']:>8.4f}{r['precision']:>8.4f}{r['recall']:>8.4f}{r['f1']:>8.4f}{r['train_s']:>9}{str(r['payload_bytes']):>12}")

    # perf: inference throughput on real held-out rows
    recs = [fd.sample_record(c)[0] for c in fd.server.clients for _ in range(100)]
    t = time.perf_counter(); [fd.detector.predict(r) for r in recs]; inf = (time.perf_counter() - t) / len(recs) * 1000
    perf = {"dataset_load_s": fd.timings["dataset_load_s"], "preprocess_s": fd.timings["preprocess_s"],
            "federated_training_s_total": fd.timings["training_s"], "mean_inference_ms": inf, "records_scored": len(recs),
            "samples_processed_training": sum(c["n_train"] for c in fd.server.client_summaries()),
            "round_payload_up_bytes": fd.server.round_history[-1]["payload_bytes_up"],
            "round_payload_down_bytes": fd.server.round_history[-1]["payload_bytes_down"],
            "mean_aggregation_s": sum(r["aggregation_duration_s"] for r in fd.server.round_history) / len(fd.server.round_history),
            "total_demo_s": time.perf_counter() - t0}
    print("\nPerformance:", json.dumps({k: round(v, 5) for k, v in perf.items()}))

    clients = {}
    for c in fd.server.client_summaries():
        r = fd.partition_report["clients"][c["client_id"]]
        clients[c["client_id"]] = {"n_train": c["n_train"], "n_val": c["n_val"], "n_test": c["n_test"],
                                   "class_distribution": r["actual_per_class"], "status": c["status"], "n_enriched": c["n_enriched"]}
    pre = {c: {k: v for k, v in m.items() if k in ("accuracy", "precision", "recall", "f1", "confusion_matrix")} for c, m in rep["pre_enrichment_eval"]["per_client"].items()}
    post = {c: {k: v for k, v in m.items() if k in ("accuracy", "precision", "recall", "f1", "confusion_matrix")} for c, m in rep["post_enrichment_eval"]["per_client"].items()}
    ledger = fd.feedback.summary()
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(), "seed": fd.cfg["experiment"]["seed"],
        "dataset_summary": {"total_records": fd.bundle.stats["total_records"], "class_distribution": fd.bundle.stats["class_distribution"],
                            "dataset": fd.bundle.name, "provenance": fd.bundle.provenance},
        "clients": clients,
        "baseline_centralized_metrics": {k: cmp_["centralized_rf"]["pooled_test"][k] for k in ("accuracy", "precision", "recall", "f1", "confusion_matrix")},
        "federated_round_history": fd.server.round_history, "audit_log": fd.server.audit_log,
        "pre_enrichment_client_test_metrics": pre, "post_enrichment_client_test_metrics": post,
        "replayed_events": rep["events"], "honeypots": fd.controller.list_honeypots(), "honeypot_telemetry": fd.controller.telemetry,
        "alerts": fd.processor.alerts, "attack_classes": ATTACK_CLASSES,
        "enrichment_status": f"ENRICHED {rep['steps'][21]['details']['n_train_before']} -> {rep['steps'][21]['details']['n_train_after']} ({rep['client_id']}); ledger={ledger['accepted']} accepted/{ledger['rejected']} rejected",
        "model_registry_history": fd.server.registry.history(),
        # ---- Phase 2 additions
        "workflow_steps": rep["steps"], "evaluation": ev, "comparison": cmp_, "privacy": fd.server.privacy_report(),
        "honeypot_transitions": fd.controller.transitions, "honeypot_rotations": fd.controller.rotation_history(),
        "enrichment_ledger": fd.feedback.ledger, "partition_report": fd.partition_report, "performance": perf,
        "data_origin_note": "Flows are DATASET_REPLAY of held-out rows; honeypot interactions are SIMULATED. No real network traffic was observed.",
    }
    (ROOT / "dashboard").mkdir(exist_ok=True)
    (ROOT / "dashboard" / "demo_results.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("\nWrote dashboard/demo_results.json")
    if not a.no_figures:
        figs = ROOT / "docs" / "figures"; figs.mkdir(parents=True, exist_ok=True)
        plot_confusion_matrix(p["confusion_matrix"], ATTACK_CLASSES, figs / "confusion_matrix_federated.png", f"Federated global model v{ev['model_version']} ({fd.bundle.name})")
        plot_round_accuracy(fd.server.round_history, figs / "federated_convergence.png", cmp_["centralized_rf"]["pooled_test"]["accuracy"])
        plot_comparison_bars(cmp_, figs / "comparison.png")
        print("Wrote figures to docs/figures/")


if __name__ == "__main__":
    main()
