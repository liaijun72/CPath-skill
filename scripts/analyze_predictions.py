#!/usr/bin/env python3
"""Analyze CLAM prediction CSVs (heatmap or eval) and produce metrics + plots.

Supports binary and multiclass tasks, and both output schemas:

  * heatmap results CSV: ``label`` / ``Pred_*`` / ``p_*`` columns
  * eval fold CSV:       ``Y`` / ``Y_hat`` / ``p_*`` columns

The ``p_*`` columns are per-class probabilities in both cases. Use ``--splits``
to merge a boolean split CSV (index = slide_id, columns train/val/test) so the
analysis can report train/val/test separately.

Usage:
    python analyze_predictions.py --predictions results.csv --splits splits_1_bool.csv --out_dir analysis

Optional:
    --label_mapping 'Tumor=0,Normal=1'        # MUST match the label_dict used in CLAM training
    --positive_class 1                        # positive class for binary DCA (default 1)

The class indices in ``p_*`` come from the CLAM ``label_dict`` used during
training/evaluation. Always pass ``--label_mapping`` that mirrors that
``label_dict``; the automatic mapping (sorted unique label strings) is only a
fallback and may not match.

Important
---------
This is a convenience utility, not a substitute for manual review. It can
produce incorrect figures or metrics if the input schema, label mapping, or
split columns differ from what it expects. Always:

  * confirm the ``slide_id`` merge aligns with the splits CSV;
  * confirm the label mapping matches the task (especially for heatmap CSVs
    with string labels);
  * visually inspect the output figures and cross-check ``metrics_summary.csv``
    against the training/evaluation summary before trusting the results.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    auc,
)
from sklearn.calibration import calibration_curve


def parse_label_mapping(raw):
    if not raw:
        return None
    raw = raw.strip()
    if raw.startswith("{"):
        d = json.loads(raw)
        return {str(k): int(v) for k, v in d.items()}
    mapping = {}
    for item in raw.split(","):
        if not item:
            continue
        k, v = item.split("=")
        mapping[k.strip()] = int(v)
    return mapping


def detect_input(df):
    """Return 'eval' or 'heatmap' based on column signatures."""
    if "Y" in df.columns and "Y_hat" in df.columns:
        return "eval"
    if any(c.startswith("Pred_") for c in df.columns):
        return "heatmap"
    raise ValueError("Unrecognized prediction CSV: neither eval (Y/Y_hat) nor heatmap (Pred_*) columns found")


def prob_columns(df):
    cols = [c for c in df.columns if c.startswith("p_")]
    return sorted(cols, key=lambda c: int(c.split("_")[-1]))


def normalize(df, kind, label_mapping):
    prob_cols = prob_columns(df)
    n_classes = len(prob_cols)
    if n_classes == 0:
        raise ValueError("No p_* probability columns found")

    probs = df[prob_cols].to_numpy(dtype=float)

    if kind == "eval":
        y_true = df["Y"].to_numpy(dtype=int)
        y_pred = df["Y_hat"].to_numpy(dtype=int)
        class_names = [str(i) for i in range(n_classes)]
    else:  # heatmap
        pred_cols = sorted([c for c in df.columns if c.startswith("Pred_")],
                           key=lambda c: int(c.split("_")[-1]))
        if label_mapping is None:
            if "label" in df.columns:
                classes = sorted(df["label"].dropna().unique().tolist())
                label_mapping = {c: i for i, c in enumerate(classes)}
            else:
                classes = sorted(set(df[pred_cols].astype(str).values.ravel().tolist()))
                label_mapping = {c: i for i, c in enumerate(classes)}
            print("[WARN] --label_mapping not provided; using auto-inferred sorted mapping. "
                  "Verify it matches the CLAM training label_dict.")
        else:
            classes = sorted(label_mapping, key=label_mapping.get)
        class_names = [str(c) for c in classes]
        y_true = df["label"].map(label_mapping).to_numpy(dtype=int)
        y_pred = df[pred_cols[0]].map(label_mapping).to_numpy(dtype=int)

    return y_true, y_pred, probs, class_names


def net_benefit(thresh_group, y_prob, y_true):
    out = []
    for t in thresh_group:
        pred = (y_prob > t).astype(int)
        cm = confusion_matrix(y_true, pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        n = len(y_true)
        out.append((tp / n) - (fp / n) * (t / (1 - t)) if t < 1 else 0.0)
    return np.array(out)


def net_benefit_treat_all(thresh_group, y_true):
    pos = float(np.sum(y_true))
    n = float(len(y_true))
    neg = n - pos
    out = []
    for t in thresh_group:
        if t < 1:
            out.append(pos / n - (neg / n) * (t / (1 - t)))
        else:
            out.append(pos / n)
    return np.array(out)


def _save_fig(fig, path, dpi=300):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_curves(y_true, y_pred, probs, class_names, split_name, out_dir, positive_class):
    n_classes = len(class_names)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(f"{split_name} Confusion Matrix")
    ax.set_xticks(range(n_classes)); ax.set_xticklabels(class_names, rotation=45)
    ax.set_yticks(range(n_classes)); ax.set_yticklabels(class_names)
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    _save_fig(fig, os.path.join(out_dir, f"confusion_matrix_{split_name}.png"))

    # ROC / PR (one-vs-rest for multiclass; single for binary)
    fig, ax = plt.subplots(figsize=(7, 6))
    fig2, ax2 = plt.subplots(figsize=(7, 6))
    classes_to_plot = list(range(n_classes)) if n_classes > 2 else [positive_class]
    for c in classes_to_plot:
        y_bin = (y_true == c).astype(int)
        if len(np.unique(y_bin)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin, probs[:, c])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{class_names[c]} (AUC={roc_auc:.3f})")
        prec, rec, _ = precision_recall_curve(y_bin, probs[:, c])
        pr_auc = auc(rec, prec)
        ax2.plot(rec, prec, label=f"{class_names[c]} (AUC={pr_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{split_name} ROC"); ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision")
    ax2.set_title(f"{split_name} PR"); ax2.legend(loc="lower left"); ax2.grid(alpha=0.3)
    _save_fig(fig, os.path.join(out_dir, f"roc_{split_name}.png"))
    _save_fig(fig2, os.path.join(out_dir, f"pr_{split_name}.png"))

    # Calibration curves
    fig, ax = plt.subplots(figsize=(7, 6))
    for c in classes_to_plot:
        y_bin = (y_true == c).astype(int)
        if len(np.unique(y_bin)) < 2:
            continue
        try:
            frac_pos, mean_pred = calibration_curve(y_bin, probs[:, c], n_bins=10)
        except ValueError:
            continue
        ax.plot(mean_pred, frac_pos, marker="o", label=class_names[c])
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Fraction of positives")
    ax.set_title(f"{split_name} Calibration"); ax.legend(); ax.grid(alpha=0.3)
    _save_fig(fig, os.path.join(out_dir, f"calibration_{split_name}.png"))

    # DCA (one-vs-rest)
    thresh = np.arange(0, 1, 0.01)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot((0, 1), (0, 0), "k--", label="Treat none")
    plotted_treat_all = False
    for c in classes_to_plot:
        y_bin = (y_true == c).astype(int)
        nb = net_benefit(thresh, probs[:, c], y_bin)
        ax.plot(thresh, nb, label=f"{class_names[c]}")
        if not plotted_treat_all:
            nb_all = net_benefit_treat_all(thresh, y_bin)
            ax.plot(thresh, nb_all, "k-", label="Treat all")
            plotted_treat_all = True
    ax.set_xlim(0, 1)
    ax.set_xlabel("Threshold Probability"); ax.set_ylabel("Net Benefit")
    ax.set_title(f"{split_name} Decision Curve"); ax.legend(loc="upper right"); ax.grid(alpha=0.3)
    _save_fig(fig, os.path.join(out_dir, f"dca_{split_name}.png"))


def analyze(predictions_path, splits_path, out_dir, label_mapping, positive_class):
    df = pd.read_csv(predictions_path)
    kind = detect_input(df)
    y_true, y_pred, probs, class_names = normalize(df, kind, label_mapping)
    n_classes = len(class_names)

    if splits_path:
        splits = pd.read_csv(splits_path, index_col=0)
        df = df.reset_index(drop=True)
        # align by slide_id if present
        if "slide_id" in df.columns:
            split_idx = splits.index.astype(str)
            df["_sid"] = df["slide_id"].astype(str)
            merged = df.merge(splits.reset_index(), left_on="_sid", right_on=splits.index.name or "index", how="left")
        else:
            merged = df.join(splits, how="left")
        split_mask = merged[[c for c in ("train", "val", "test") if c in merged.columns]]
    else:
        split_mask = None

    os.makedirs(out_dir, exist_ok=True)
    summary_rows = []

    if split_mask is None:
        subsets = [("all", y_true, y_pred, probs)]
    else:
        subsets = []
        for c in ("train", "val", "test"):
            if c in split_mask.columns:
                m = split_mask[c].fillna(False).astype(bool).to_numpy()
                subsets.append((c, y_true[m], y_pred[m], probs[m]))

    for split_name, yt, yp, pr in subsets:
        if len(yt) == 0:
            continue
        acc = accuracy_score(yt, yp)
        report = classification_report(yt, yp, labels=list(range(n_classes)),
                                       target_names=class_names, output_dict=True, zero_division=0)
        if n_classes == 2:
            try:
                auc_score = roc_auc_score(yt, pr[:, 1])
            except ValueError:
                auc_score = float("nan")
        else:
            try:
                auc_score = roc_auc_score(yt, pr, multi_class="ovr", average="macro")
            except ValueError:
                auc_score = float("nan")
        summary_rows.append({
            "split": split_name,
            "n": int(len(yt)),
            "accuracy": float(acc),
            "auc": float(auc_score),
            "macro_precision": float(report["macro avg"]["precision"]),
            "macro_recall": float(report["macro avg"]["recall"]),
            "macro_f1": float(report["macro avg"]["f1-score"]),
            "weighted_f1": float(report["weighted avg"]["f1-score"]),
        })
        print(f"[{split_name}] acc={acc:.4f} auc={auc_score:.4f}")
        plot_curves(yt, yp, pr, class_names, split_name, out_dir, positive_class)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False)
    print(f"Saved metrics summary -> {os.path.join(out_dir, 'metrics_summary.csv')}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, help="Heatmap results CSV or eval fold CSV")
    parser.add_argument("--splits", default=None, help="Boolean split CSV (index=slide_id, cols train/val/test)")
    parser.add_argument("--out_dir", default="analysis", help="Output directory for metrics and figures")
    parser.add_argument("--label_mapping", default=None, help="String labels -> ints, e.g. 'LowRisk=0,HighRisk=1'")
    parser.add_argument("--positive_class", type=int, default=1, help="Positive class index for binary DCA")
    args = parser.parse_args()
    analyze(args.predictions, args.splits, args.out_dir,
            parse_label_mapping(args.label_mapping), args.positive_class)


if __name__ == "__main__":
    main()
