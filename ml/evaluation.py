"""
Evaluation utilities for detection + federated metrics (Section 20.1, 20.2).
"""
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)


def per_client_metrics(client_results):
    """client_results: dict[client_id] -> metrics dict from ml.model.evaluate"""
    return client_results


def convergence_round(history, target_acc=0.85):
    """
    Return the first round index at which global validation accuracy
    reaches target_acc, or None if it never does (Section 20.2).
    """
    for i, entry in enumerate(history):
        if entry["global_val_accuracy"] is not None and entry["global_val_accuracy"] >= target_acc:
            return i + 1
    return None


def summarize_iid_vs_noniid(iid_history, noniid_history):
    """Compare final-round global accuracy between IID and non-IID partitions (Section 20.2)."""
    return {
        "iid_final_accuracy": iid_history[-1]["global_val_accuracy"] if iid_history else None,
        "non_iid_final_accuracy": noniid_history[-1]["global_val_accuracy"] if noniid_history else None,
    }


def detailed_report(y_true, y_pred, class_names):
    """
    Full metrics from ACTUAL predictions: accuracy, macro/weighted P/R/F1 (over classes that occur),
    per-class P/R/F1/support, the confusion matrix over ALL class slots, and a text classification report.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(class_names)
    if len(y_true) == 0:
        return {"n_samples": 0, "accuracy": None}
    present = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    p, r, f, sup = precision_recall_fscore_support(y_true, y_pred, labels=list(range(n)), zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(y_true, y_pred, labels=present, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_true, y_pred, labels=present, average="weighted", zero_division=0)
    return {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(pm), "recall": float(rm), "f1": float(fm),
        "weighted": {"precision": float(pw), "recall": float(rw), "f1": float(fw)},
        "per_class": {class_names[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                                       "support": int(sup[i])} for i in range(n)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(n))).tolist(),
        "class_names": list(class_names),
        "classification_report": classification_report(y_true, y_pred, labels=present,
                                                       target_names=[class_names[i] for i in present],
                                                       zero_division=0, digits=3),
    }


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_confusion_matrix(cm, class_names, path, title="Confusion matrix"):
    plt = _plt()
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.colorbar(im, fraction=0.046); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    return path


def plot_round_accuracy(history, path, baseline=None):
    plt = _plt()
    xs = [h["round_id"] for h in history]
    ys = [h["global_val_accuracy"] for h in history]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(xs, ys, marker="o", label="Federated global model (mean client val acc)")
    if baseline is not None:
        ax.axhline(baseline, color="gray", ls="--", label="Centralized RF (pooled test acc)")
    ax.set_xlabel("Federated round"); ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1.02); ax.legend(fontsize=8)
    ax.set_title("Convergence"); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    return path


def plot_comparison_bars(comparison, path):
    plt = _plt()
    names, accs, f1s = [], [], []
    for cid, m in comparison["local_only"].items():
        names.append(f"local-only\n{cid.split('-')[-1]}"); accs.append(m["pooled_test"]["accuracy"]); f1s.append(m["pooled_test"]["f1"])
    names += ["centralized\nRF", "federated\nMLP"]
    accs += [comparison["centralized_rf"]["pooled_test"]["accuracy"], comparison["federated"]["pooled_test"]["accuracy"]]
    f1s += [comparison["centralized_rf"]["pooled_test"]["f1"], comparison["federated"]["pooled_test"]["f1"]]
    x = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.bar(x - w / 2, accs, w, label="accuracy"); ax.bar(x + w / 2, f1s, w, label="macro F1")
    ax.set_xticks(x, names, fontsize=8); ax.set_ylim(0, 1.05); ax.legend(fontsize=8)
    ax.set_title("Pooled held-out test set (dataset: %s)" % comparison.get("dataset", "?"), fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    return path
