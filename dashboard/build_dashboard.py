"""
Rebuilds dashboard/index.html by slimming dashboard/demo_results.json
(produced by running `python run_demo.py` from the project root) and
injecting it into the dashboard/index_template.html shell.

Usage:
    python run_demo.py            # regenerate dashboard/demo_results.json
    python dashboard/build_dashboard.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def slim(d):
    return {
        "generated_at": d["generated_at"],
        "seed": d["seed"],
        "dataset_summary": d["dataset_summary"],
        "clients": d["clients"],
        "baseline_centralized_metrics": {
            k: d["baseline_centralized_metrics"][k] for k in ["accuracy", "precision", "recall", "f1"]
        },
        "federated_round_history": [
            {
                "round_id": r["round_id"],
                "participants": r["participants"],
                "model_version": r["model_version"],
                "global_val_accuracy": r["global_val_accuracy"],
                "client_val_acc": {cid: cr["val_metrics"]["accuracy"] for cid, cr in r["client_reports"].items()},
            } for r in d["federated_round_history"]
        ],
        "pre_enrichment_client_test_metrics": d["pre_enrichment_client_test_metrics"],
        "post_enrichment_client_test_metrics": d["post_enrichment_client_test_metrics"],
        "replayed_events": [
            {k: e[k] for k in [
                "event_id", "client_id", "timestamp", "source_indicator", "prediction",
                "confidence", "risk_score", "risk_level", "risk_factors", "honeypot_action",
            ] if k in e}
            for e in d["replayed_events"]
        ],
        "honeypots": d["honeypots"],
        "honeypot_telemetry": d["honeypot_telemetry"],
        "alerts": d["alerts"],
        "attack_classes": d["attack_classes"],
        "enrichment_status": d["enrichment_status"],
        "audit_log_tail": d["audit_log"][-25:],
    }


def main():
    results_path = os.path.join(HERE, "demo_results.json")
    template_path = os.path.join(HERE, "index_template.html")
    out_path = os.path.join(HERE, "index.html")

    with open(results_path) as f:
        full = json.load(f)
    slim_data = slim(full)

    with open(template_path) as f:
        tmpl = f.read()

    out = tmpl.replace("__DASHBOARD_DATA__", json.dumps(slim_data))
    with open(out_path, "w") as f:
        f.write(out)
    print(f"Wrote {out_path} ({len(out)} bytes)")


if __name__ == "__main__":
    main()
