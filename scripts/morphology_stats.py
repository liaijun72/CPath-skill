#!/usr/bin/env python3
"""Statistical tests and plots for aggregated HoverNet morphology data.

Compares morphological features across groups for each cell type. Defaults to
non-parametric tests (Kruskal-Wallis for >=3 groups, Mann-Whitney U for 2
groups; pairwise Mann-Whitney U). ``--test_method auto`` checks normality and
variance homogeneity and falls back to parametric tests only when suitable.

Violin plots are annotated with the actual p-value (plus significance stars) for
significant pairwise comparisons. Plot titles use the cell type name, not just
the numeric ``type`` id.

Dependencies: pandas numpy scipy matplotlib seaborn pyarrow (for Parquet)

Environment: use a dedicated environment (not the CLAM/TRIDENT env).

Usage:
    python morphology_stats.py --input all_predictions.parquet --group_col group --out_dir stats --percentile_range 1,99
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


FEATURES = ["area", "major_axis_length", "minor_axis_length", "roughness"]
PALETTE = "Set2"

sns.set_theme(style="whitegrid")

CELL_TYPE_MAP = {
    0: "Background",
    1: "Neoplastic Epithelial",
    2: "Inflammatory",
    3: "Connective",
    4: "Dead",
    5: "Non-neoplastic Epithelial",
}


def cell_type_name(cell_type):
    try:
        i = int(cell_type)
    except (TypeError, ValueError):
        return str(cell_type)
    return CELL_TYPE_MAP.get(i, f"Type {i}")


def sig_stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def choose_method(groups):
    normal = []
    for g in groups:
        if len(g) < 3:
            normal.append(False)
            continue
        _, p = stats.shapiro(g)
        normal.append(p > 0.05)
    _, lev_p = stats.levene(*groups) if len(groups) >= 2 else (np.nan, 1.0)
    if all(normal) and lev_p > 0.05:
        return "parametric"
    return "nonparametric"


def run_test(groups, method):
    if method == "nonparametric":
        if len(groups) == 2:
            stat, p = stats.mannwhitneyu(*groups, alternative="two-sided")
            return "mannwhitneyu", stat, p
        stat, p = stats.kruskal(*groups)
        return "kruskal", stat, p
    if len(groups) == 2:
        stat, p = stats.ttest_ind(*groups, equal_var=False)
        return "welch_t", stat, p
    stat, p = stats.f_oneway(*groups)
    return "anova", stat, p


def pairwise_tests(groups, labels, method):
    out = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if method == "nonparametric":
                stat, p = stats.mannwhitneyu(groups[i], groups[j], alternative="two-sided")
                out.append((labels[i], labels[j], i, j, "mannwhitneyu", stat, p))
            else:
                stat, p = stats.ttest_ind(groups[i], groups[j], equal_var=False)
                out.append((labels[i], labels[j], i, j, "welch_t", stat, p))
    return out


def annotate_significance(ax, sig_pairs, data):
    if not sig_pairs:
        return
    finite = [v for g in data for v in g if np.isfinite(v)]
    if not finite:
        return
    ymax = max(finite)
    ymin = min(finite)
    span = (ymax - ymin) or 1.0
    level = 0
    for i, j, p in sorted(sig_pairs, key=lambda x: x[2]):
        y = ymax + span * (0.05 + 0.10 * level)
        h = span * 0.02
        x1, x2 = i + 1, j + 1
        ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1, color="black")
        ax.text((x1 + x2) / 2, y + h, f"p={p:.3f} {sig_stars(p)}",
                ha="center", va="bottom", fontsize=8)
        level += 1


def analyze(df, group_col, test_method, out_dir, percentile_range):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    annotations = {}

    for cell_type in sorted(df["type"].dropna().unique()):
        sub = df[df["type"] == cell_type]
        for feature in FEATURES:
            if feature not in df.columns:
                continue
            labels = sorted(sub[group_col].dropna().unique())
            groups = [sub[sub[group_col] == lab][feature].dropna().values for lab in labels]
            pairs = [(lab, g) for lab, g in zip(labels, groups) if len(g) > 0]
            labels = [lab for lab, _ in pairs]
            valid = [g for _, g in pairs]
            if len(valid) < 2:
                continue

            method = test_method
            if method == "auto":
                method = choose_method(valid)
            name, stat, p = run_test(valid, method)
            rows.append({
                "cell_type": cell_type,
                "feature": feature,
                "method": name,
                "statistic": stat,
                "p_value": p,
                "significant": bool(p < 0.05),
                "n_groups": len(valid),
                "sample_sizes": ";".join(f"{l}:{len(g)}" for l, g in pairs),
            })

            sig_pairs = []
            for lab_i, lab_j, i, j, pt_name, pt_stat, pt_p in pairwise_tests(valid, labels, method):
                rows.append({
                    "cell_type": cell_type,
                    "feature": feature,
                    "method": pt_name,
                    "comparison": f"{lab_i} vs {lab_j}",
                    "statistic": pt_stat,
                    "p_value": pt_p,
                    "significant": bool(pt_p < 0.05),
                })
                if pt_p < 0.05:
                    sig_pairs.append((i, j, pt_p))
            annotations[(cell_type, feature)] = sig_pairs

    report = pd.DataFrame(rows)
    report.to_csv(os.path.join(out_dir, "statistical_results.csv"), index=False)
    plot_violins(df, group_col, out_dir, annotations)
    plot_density(df, group_col, out_dir, percentile_range)
    return report


def plot_violins(df, group_col, out_dir, annotations):
    for cell_type in sorted(df["type"].dropna().unique()):
        name = cell_type_name(cell_type)
        sub = df[df["type"] == cell_type]
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flat
        for ax, feature in zip(axes, FEATURES):
            if feature not in df.columns:
                continue
            labels = sorted(sub[group_col].dropna().unique())
            pairs = [(g, sub[sub[group_col] == g][feature].dropna().values) for g in labels]
            pairs = [(g, d) for g, d in pairs if len(d) > 0]
            labels = [g for g, _ in pairs]
            data = [d for _, d in pairs]
            if data:
                colors = sns.color_palette(PALETTE, len(data))
                parts = ax.violinplot(data, showmeans=True, showmedians=True)
                for body, c in zip(parts["bodies"], colors):
                    body.set_facecolor(c)
                    body.set_alpha(0.75)
                    body.set_edgecolor("#2b2b2b")
                    body.set_linewidth(0.6)
                parts["cmedians"].set_color("#111111")
                parts["cmedians"].set_linewidth(1.4)
                parts["cmeans"].set_color("white")
                parts["cmeans"].set_edgecolor("#111111")
                parts["cmeans"].set_linewidth(0.6)
                ax.set_xticks(range(1, len(labels) + 1))
                ax.set_xticklabels(labels, rotation=45, ha="right")
                ax.set_ylabel(feature.replace("_", " ").title())
                ax.set_title(feature.replace("_", " ").title())
                ax.grid(axis="y", linestyle="--", alpha=0.4)
                annotate_significance(ax, annotations.get((cell_type, feature), []), data)
        fig.suptitle(f"Cell type {cell_type} ({name})")
        fig.tight_layout()
        safe_name = name.replace(" ", "_").replace("/", "_")
        fig.savefig(os.path.join(out_dir, f"violin_cell_type_{cell_type}_{safe_name}.png"),
                    dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_density(df, group_col, out_dir, percentile_range):
    lo, hi = percentile_range
    for cell_type in sorted(df["type"].dropna().unique()):
        name = cell_type_name(cell_type)
        sub = df[df["type"] == cell_type]
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flat
        for ax, feature in zip(axes, FEATURES):
            if feature not in df.columns:
                continue
            all_vals = sub[feature].dropna()
            if len(all_vals) == 0:
                continue
            xlo, xhi = np.percentile(all_vals, [lo, hi])
            group_labels = sorted(sub[group_col].dropna().unique())
            colors = sns.color_palette(PALETTE, len(group_labels))
            for idx, g in enumerate(group_labels):
                vals = sub[sub[group_col] == g][feature].dropna().values
                if len(vals):
                    sns.kdeplot(vals, ax=ax, label=f"{g} (n={len(vals)})",
                                color=colors[idx], linewidth=2, fill=True, alpha=0.25)
            ax.set_xlim(xlo, xhi)
            ax.set_xlabel(feature.replace("_", " ").title())
            ax.set_ylabel("Density")
            ax.set_title(feature.replace("_", " ").title())
            ax.legend(fontsize=8, frameon=False)
            ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.suptitle(f"Cell type {cell_type} ({name}) - KDE (trimmed {lo}-{hi}%)")
        fig.tight_layout()
        safe_name = name.replace(" ", "_").replace("/", "_")
        fig.savefig(os.path.join(out_dir, f"kde_cell_type_{cell_type}_{safe_name}.png"),
                    dpi=300, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Parquet/CSV from aggregate_hovernet.py")
    parser.add_argument("--group_col", default="group")
    parser.add_argument("--out_dir", default="morphology_stats")
    parser.add_argument("--test_method", choices=["nonparametric", "parametric", "auto"], default="nonparametric")
    parser.add_argument("--percentile_range", default="1,99",
                        help="Percentile range for plotting x-axis trimming, e.g. 1,99")
    args = parser.parse_args()
    lo, hi = [float(x) for x in args.percentile_range.split(",")]
    df = pd.read_parquet(args.input) if args.input.endswith(".parquet") else pd.read_csv(args.input)
    report = analyze(df, args.group_col, args.test_method, args.out_dir, (lo, hi))
    print(f"Saved {os.path.join(args.out_dir, 'statistical_results.csv')}")
    print(report.head())


if __name__ == "__main__":
    main()
