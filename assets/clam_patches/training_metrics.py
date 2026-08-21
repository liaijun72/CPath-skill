"""Extended training metrics and curve plotting for CLAM training.

Provides per-epoch metric computation (accuracy, balanced accuracy, AUC,
precision/recall/F1, specificity), JSON history serialization, and
matplotlib figures for learning-rate and metric curves (per fold and
aggregated across folds).
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
)


def compute_metrics(labels, probs, n_classes):
    """Compute an extended metric set from true labels and class probabilities.

    Args:
        labels: 1-D array of true class labels.
        probs: (n_samples, n_classes) array of class probabilities.
        n_classes: number of classes.

    Returns:
        dict with accuracy, balanced_accuracy, auc, macro/weighted
        precision/recall/F1, and macro specificity.
    """
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    preds = probs.argmax(axis=1)
    classes = list(range(n_classes))

    metrics = {}
    metrics["accuracy"] = float((preds == labels).mean())
    try:
        metrics["balanced_accuracy"] = float(balanced_accuracy_score(labels, preds))
    except ValueError:
        metrics["balanced_accuracy"] = float("nan")

    if n_classes == 2:
        try:
            metrics["auc"] = float(roc_auc_score(labels, probs[:, 1]))
        except ValueError:
            metrics["auc"] = float("nan")
    else:
        try:
            metrics["auc"] = float(roc_auc_score(labels, probs, multi_class="ovr"))
        except ValueError:
            metrics["auc"] = float("nan")

    metrics["precision_macro"] = float(precision_score(labels, preds, labels=classes,
                                                       average="macro", zero_division=0))
    metrics["recall_macro"] = float(recall_score(labels, preds, labels=classes,
                                                 average="macro", zero_division=0))
    metrics["f1_macro"] = float(f1_score(labels, preds, labels=classes,
                                         average="macro", zero_division=0))
    metrics["precision_weighted"] = float(precision_score(labels, preds, labels=classes,
                                                          average="weighted", zero_division=0))
    metrics["recall_weighted"] = float(recall_score(labels, preds, labels=classes,
                                                    average="weighted", zero_division=0))
    metrics["f1_weighted"] = float(f1_score(labels, preds, labels=classes,
                                            average="weighted", zero_division=0))

    cm = confusion_matrix(labels, preds, labels=classes)
    specificity = []
    for c in classes:
        tn = cm.sum() - cm[c, :].sum() - cm[:, c].sum() + cm[c, c]
        fp = cm[:, c].sum() - cm[c, c]
        specificity.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
    metrics["specificity_macro"] = float(np.mean(specificity))
    return metrics


def _epochs_of(history):
    return history.get("epochs") or list(range(1, len(history.get("train_loss", [])) + 1))


def _save_curve(out_path, epochs, curves, title, ylabel):
    """Save a single metric curve as a publication-grade PNG (300 dpi)."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    has_legend = False
    for c in curves:
        values = c.get("values") or []
        if not values:
            continue
        values = np.asarray(values, dtype=float)
        ax.plot(epochs, values, label=c.get("label"), color=c.get("color"),
                linewidth=1.8, alpha=c.get("alpha", 1.0))
        if c.get("std") is not None:
            std = np.asarray(c["std"], dtype=float)
            ax.fill_between(epochs, values - std, values + std, alpha=0.25, color=c["color"])
        if c.get("label"):
            has_legend = True
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.tick_params(labelsize=11)
    if has_legend:
        ax.legend(fontsize=11, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fold_history(history, save_path):
    """Save per-fold training curves, one metric per publication-grade PNG."""
    epochs = _epochs_of(history)
    if not epochs:
        return

    out_dir = os.path.dirname(save_path) or "."
    train_acc = [1 - e for e in history.get("train_error", [])]
    val_acc = [1 - e for e in history.get("val_error", [])]

    specs = [
        ("train_val_loss.png", "Training / Validation Loss", "Loss", [
            {"values": history.get("train_loss"), "label": "Train Loss", "color": "b"},
            {"values": history.get("val_loss"), "label": "Val Loss", "color": "r"},
        ]),
        ("train_val_accuracy.png", "Training / Validation Accuracy", "Accuracy", [
            {"values": train_acc, "label": "Train Acc", "color": "b"},
            {"values": val_acc, "label": "Val Acc", "color": "r"},
        ]),
        ("val_auc.png", "Validation AUC", "AUC", [
            {"values": history.get("val_auc"), "label": "Val AUC", "color": "g"},
        ]),
        ("val_precision.png", "Validation Precision (macro)", "Precision", [
            {"values": history.get("val_precision_macro"), "label": "Precision", "color": "g"},
        ]),
        ("val_recall.png", "Validation Recall (macro)", "Recall", [
            {"values": history.get("val_recall_macro"), "label": "Recall", "color": "m"},
        ]),
        ("val_f1.png", "Validation F1 (macro)", "F1", [
            {"values": history.get("val_f1_macro"), "label": "F1", "color": "c"},
        ]),
        ("val_balanced_accuracy.png", "Validation Balanced Accuracy", "Balanced Accuracy", [
            {"values": history.get("val_balanced_accuracy"), "label": "Balanced Acc", "color": "orange"},
        ]),
        ("val_specificity.png", "Validation Specificity (macro)", "Specificity", [
            {"values": history.get("val_specificity_macro"), "label": "Specificity", "color": "purple"},
        ]),
        ("learning_rate.png", "Learning Rate", "Learning Rate", [
            {"values": history.get("lr"), "label": "LR", "color": "k"},
        ]),
    ]

    saved = []
    for filename, title, ylabel, curves in specs:
        _save_curve(os.path.join(out_dir, filename), epochs, curves, title, ylabel)
        saved.append(filename)
    print("Saved per-fold curves -> {}".format(", ".join(saved)))


def plot_summary(histories, save_dir):
    """Save mean +/- std curves across folds, one metric per PNG."""
    if not histories:
        return
    epochs = _epochs_of(histories[0])
    if not epochs:
        return

    def mean_std(key):
        vals = [h[key] for h in histories if len(h.get(key, [])) == len(epochs)]
        if not vals:
            return None, None
        arr = np.asarray(vals, dtype=float)
        return arr.mean(axis=0), arr.std(axis=0)

    for h in histories:
        h.setdefault("_train_acc", [1 - e for e in h.get("train_error", [])])
        h.setdefault("_val_acc", [1 - e for e in h.get("val_error", [])])

    def curve(key, label, color, alpha=1.0):
        mean, std = mean_std(key)
        if mean is None:
            return {"values": [], "label": label, "color": color, "std": None, "alpha": alpha}
        return {"values": list(mean), "label": label, "color": color, "std": list(std), "alpha": alpha}

    specs = [
        ("train_val_loss_summary.png", "Loss (mean +/- std across folds)", "Loss", [
            curve("train_loss", "Train Loss", "b"),
            curve("val_loss", "Val Loss", "r"),
        ]),
        ("train_val_accuracy_summary.png", "Accuracy (mean +/- std across folds)", "Accuracy", [
            curve("_train_acc", "Train Acc", "b"),
            curve("_val_acc", "Val Acc", "r"),
        ]),
        ("val_auc_summary.png", "Validation AUC (mean +/- std across folds)", "AUC", [
            curve("val_auc", "Val AUC", "g"),
        ]),
        ("val_precision_summary.png", "Validation Precision (mean +/- std across folds)", "Precision", [
            curve("val_precision_macro", "Precision", "g"),
        ]),
        ("val_recall_summary.png", "Validation Recall (mean +/- std across folds)", "Recall", [
            curve("val_recall_macro", "Recall", "m"),
        ]),
        ("val_f1_summary.png", "Validation F1 (mean +/- std across folds)", "F1", [
            curve("val_f1_macro", "F1", "c"),
        ]),
        ("val_balanced_accuracy_summary.png", "Validation Balanced Accuracy (mean +/- std across folds)", "Balanced Accuracy", [
            curve("val_balanced_accuracy", "Balanced Acc", "orange"),
        ]),
        ("val_specificity_summary.png", "Validation Specificity (mean +/- std across folds)", "Specificity", [
            curve("val_specificity_macro", "Specificity", "purple"),
        ]),
    ]

    saved = []
    for filename, title, ylabel, curves in specs:
        _save_curve(os.path.join(save_dir, filename), epochs, curves, title, ylabel)
        saved.append(filename)

    lr_curves = []
    for i, h in enumerate(histories):
        lr = h.get("lr", [])
        if len(lr) == len(epochs):
            lr_curves.append({
                "values": lr,
                "label": "Fold {}".format(i) if len(histories) <= 8 else None,
                "color": "gray",
                "alpha": 0.5,
            })
    mean_lr, _ = mean_std("lr")
    if mean_lr is not None:
        lr_curves.append({"values": list(mean_lr), "label": "Mean", "color": "k", "alpha": 1.0})
    _save_curve(os.path.join(save_dir, "learning_rate_summary.png"), epochs, lr_curves,
                "Learning Rate (all folds)", "Learning Rate")
    saved.append("learning_rate_summary.png")
    print("Saved summary curves -> {}".format(", ".join(saved)))


def save_history_json(history, path):
    """Serialize a history dict (with numpy values) to JSON."""
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError("Object of type {} is not JSON serializable".format(type(o).__name__))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, default=default)
    print("Saved training history -> {}".format(path))
