"""
Visualize Forecast Score Results (ROI-based)
=============================================
Creates publication-ready plots for Phase 2 & Phase 3 results.

Usage:
    python analysis/plot_forecast_roi.py --task pieman
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import sem

warnings.filterwarnings("ignore")

# Configuration (umgebungsvariable basierend für Portabilität)
_BASE_DIR = os.environ.get("PSYCH_GPT_DATA_ROOT", "/data/PSYCH-GPT/narrative-dataset")
ANALYSIS_DIR = os.environ.get("PSYCH_GPT_ANALYSIS", os.path.join(_BASE_DIR, "analysis"))

# ROI configuration
ROI_GROUPS = {
    "dopaminergic":   ["vta", "accumbens", "caudate", "putamen", "amygdala"],
    "memory_emotion": ["hippocampus", "acc", "mpfc"],
    "language":       ["heschl", "stg", "ifg", "supramarginal"],
    "control":        ["precentral", "v1"],
}

GROUP_COLORS = {
    "dopaminergic":   "#e07b54",
    "memory_emotion": "#9b59b6",
    "language":       "#5b8db8",
    "control":        "#7dba84"
}

ROI_NAMES_ALL = [
    "vta", "accumbens", "caudate", "putamen", "amygdala",
    "hippocampus", "acc", "mpfc",
    "heschl", "stg", "ifg", "supramarginal", "precentral", "v1",
]


def get_roi_group(roi):
    """Get the group name for a ROI."""
    for group, rois in ROI_GROUPS.items():
        if roi in rois:
            return group
    return "unknown"


def get_roi_color(roi):
    """Get color for a ROI based on its group."""
    group = get_roi_group(roi)
    return GROUP_COLORS.get(group, "#999999")


def plot_forecast_score_vs_lag(data, task, layer, output_path):
    """Plot F(d) vs. d for all ROIs."""
    forecast_scores = data["forecast_scores"]
    d_values = forecast_scores[list(forecast_scores.keys())[0]]["d_values"]

    fig, ax = plt.subplots(figsize=(14, 8))

    # Plot each ROI
    for roi in ROI_NAMES_ALL:
        if roi not in forecast_scores:
            continue

        scores = forecast_scores[roi]
        mean_f = np.array(scores["mean_score"])
        se_f = np.array(scores["se_score"])

        color = get_roi_color(roi)
        group = get_roi_group(roi)

        ax.plot(
            d_values, mean_f, 'o-', color=color, label=roi.upper(),
            linewidth=2, markersize=4, alpha=0.8
        )
        ax.fill_between(
            d_values, mean_f - se_f, mean_f + se_f,
            color=color, alpha=0.15
        )

    ax.axhline(0, color='k', linestyle='--', linewidth=0.8, alpha=0.3)
    ax.axvline(0, color='k', linestyle='--', linewidth=0.8, alpha=0.3)

    ax.set_xlabel("Forecast Distance (words)", fontsize=14, fontweight='bold')
    ax.set_ylabel("Forecast Score F(d)", fontsize=14, fontweight='bold')
    ax.set_title(f"Forecast Distance Analysis — {task.upper()} (GPT-2 Layer {layer})",
                 fontsize=16, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10, ncol=1)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def plot_d_star_by_group(data, task, layer, output_path):
    """Plot optimal lags (d*) as bar chart, grouped by functional region."""
    forecast_scores = data["forecast_scores"]

    # Organize by group
    group_data = {}
    for group in ROI_GROUPS.keys():
        group_data[group] = {"rois": [], "d_stars": []}

    for roi in ROI_NAMES_ALL:
        if roi not in forecast_scores:
            continue

        group = get_roi_group(roi)
        d_star = forecast_scores[roi]["d_star"]

        group_data[group]["rois"].append(roi.upper())
        group_data[group]["d_stars"].append(d_star)

    # Create grouped bar plot
    fig, ax = plt.subplots(figsize=(12, 6))

    x_pos = 0
    xticks = []
    xticklabels = []

    for group in ["dopaminergic", "memory_emotion", "language", "control"]:
        if not group_data[group]["rois"]:
            continue

        rois = group_data[group]["rois"]
        d_stars = group_data[group]["d_stars"]
        color = GROUP_COLORS[group]

        for i, (roi, d_star) in enumerate(zip(rois, d_stars)):
            ax.bar(x_pos, d_star, color=color, alpha=0.8, width=0.6)

            # Add value on bar
            y_pos = d_star + (1 if d_star > 0 else -1.5)
            ax.text(x_pos, y_pos, f"{d_star:+d}", ha='center', fontsize=10, fontweight='bold')

            xticks.append(x_pos)
            xticklabels.append(roi)
            x_pos += 1

        # Group separator
        x_pos += 0.5

    ax.axhline(0, color='k', linestyle='-', linewidth=1)
    ax.set_ylabel("Optimal Forecast Distance d* (words)", fontsize=13, fontweight='bold')
    ax.set_xlabel("Brain Region", fontsize=13, fontweight='bold')
    ax.set_title(f"Optimal Prediction Lags by Region — {task.upper()}",
                 fontsize=15, fontweight='bold')
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels, rotation=45, ha='right')
    ax.set_ylim([-8, 12])
    ax.grid(True, axis='y', alpha=0.3)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=GROUP_COLORS[group], alpha=0.8, label=group.replace('_', ' ').title())
        for group in ["dopaminergic", "memory_emotion", "language", "control"]
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=11)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def plot_d_star_heatmap(data, task, layer, output_path):
    """Heatmap: ROIs × functional groups."""
    forecast_scores = data["forecast_scores"]

    groups = ["dopaminergic", "memory_emotion", "language", "control"]
    rois_by_group = {g: [] for g in groups}
    d_stars_by_group = {g: [] for g in groups}

    for group in groups:
        for roi in ROI_GROUPS[group]:
            if roi in forecast_scores:
                rois_by_group[group].append(roi.upper())
                d_stars_by_group[group].append(forecast_scores[roi]["d_star"])

    # Create heatmap
    fig, ax = plt.subplots(figsize=(12, 5))

    y_pos = 0
    yticks = []
    yticklabels = []
    all_d_stars = []
    all_colors = []

    for group in groups:
        if not rois_by_group[group]:
            continue

        for roi, d_star in zip(rois_by_group[group], d_stars_by_group[group]):
            all_d_stars.append(d_star)
            all_colors.append(GROUP_COLORS[group])
            yticks.append(y_pos)
            yticklabels.append(roi)
            y_pos += 1

        y_pos += 0.3  # Separator

    # Colormap from red (negative) to green (positive)
    vmin = min(all_d_stars) - 1
    vmax = max(all_d_stars) + 1

    bars = ax.barh(range(len(all_d_stars)), all_d_stars, color=all_colors, alpha=0.8)

    # Color code by sign
    for i, (bar, d_star) in enumerate(zip(bars, all_d_stars)):
        if d_star > 0:
            bar.set_color(plt.cm.Greens(0.5 + 0.3 * (d_star / vmax)))
        elif d_star < 0:
            bar.set_color(plt.cm.Reds(0.5 - 0.3 * (d_star / vmin)))
        else:
            bar.set_color('gray')

    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, fontsize=11)
    ax.set_xlabel("Optimal Lag d* (words)", fontsize=13, fontweight='bold')
    ax.set_title(f"Forecast Distance Heatmap — {task.upper()}", fontsize=15, fontweight='bold')
    ax.axvline(0, color='k', linestyle='-', linewidth=1.5)
    ax.grid(True, axis='x', alpha=0.3)

    # Add value labels
    for i, (bar, d_star) in enumerate(zip(bars, all_d_stars)):
        ax.text(d_star + 0.3, i, f"{d_star:+d}", va='center', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot Forecast Score Results")
    parser.add_argument("--task", type=str, default="pieman")
    parser.add_argument("--model", type=str, default="gpt2")
    parser.add_argument("--layer", type=int, default=8)

    args = parser.parse_args()

    # Load Phase 2 results
    phase2_json = os.path.join(
        ANALYSIS_DIR,
        f"{args.task}_forecast_score_roi_model-{args.model}_layer-{args.layer}.json"
    )

    if not os.path.exists(phase2_json):
        print(f"[ERROR] File not found: {phase2_json}")
        return

    with open(phase2_json) as f:
        data = json.load(f)

    print(f"\n{'='*80}")
    print(f"PLOTTING FORECAST SCORE RESULTS")
    print(f"{'='*80}")
    print(f"Task: {args.task}")
    print(f"Model: {args.model}, Layer: {args.layer}")
    print(f"Subjects: {data['n_subjects']}")

    # Create plots
    plots = [
        ("forecast_score_vs_lag", plot_forecast_score_vs_lag,
         f"{args.task}_forecast_score_vs_lag_model-{args.model}_layer-{args.layer}.png"),
        ("d_star_by_group", plot_d_star_by_group,
         f"{args.task}_d_star_by_group_model-{args.model}_layer-{args.layer}.png"),
        ("d_star_heatmap", plot_d_star_heatmap,
         f"{args.task}_d_star_heatmap_model-{args.model}_layer-{args.layer}.png"),
    ]

    print(f"\n[*] Creating visualizations...\n")

    for plot_name, plot_func, output_fn in plots:
        output_path = os.path.join(ANALYSIS_DIR, output_fn)
        print(f"[{plot_name}]")
        plot_func(data, args.task, args.layer, output_path)

    print(f"\n{'='*80}")
    print(f"✅ All plots saved to {ANALYSIS_DIR}/")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
