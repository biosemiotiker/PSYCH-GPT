"""
Visualisierung: Encoder-Modelle vs. GPT-2 Layer 8
==================================================

Erstellt vergleichende Visualisierungen für AAL3-Encoding-Ergebnisse:
1. Heatmap: Brain Scores (ROIs × Modelle)
2. Bar-Plot: Δ Brain Score (Encoder − GPT-2) für Top-20 ROIs
3. Scatter: E5 vs. GPT-2 Brain Scores (jeder Punkt = eine ROI)
4. Brain Map: AAL3-Atlas Projection der Modelldifferenzen

Input: analysis/{task}_aal3_brainscores_*.json
Output: analysis/encoder_comparison_{task}_*.png

Usage:
    python analysis/plot_encoder_comparison.py --task pieman
"""

import argparse
import json
import os
import sys
import warnings
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)

ANALYSIS_DIR = "/data/PSYCH-GPT/narrative-dataset/analysis"
AAL3_LABELS = "/data/PSYCH-GPT/narrative-dataset/rois/aal3/aal3_labels.txt"

MODEL_NAMES = {
    "e5": "Multilingual-E5-large",
    "xlmr": "XLM-R-large",
    "gpt2": "GPT-2-XL-L8",
}
MODEL_COLORS = {
    "e5": "#2E86AB",    # Blau
    "xlmr": "#A23B72",  # Purpur
    "gpt2": "#F18F01",  # Orange
}


def load_all_results(task: str) -> dict:
    """Lade alle verfügbaren Modell-Ergebnisse für eine Task."""
    results = {}

    for model_key, model_name in MODEL_NAMES.items():
        fname = f"{task}_aal3_brainscores_{model_name.lower().replace(' ', '_').replace('-', '_')}.json"
        fpath = os.path.join(ANALYSIS_DIR, fname)

        if os.path.exists(fpath):
            with open(fpath, 'r') as f:
                data = json.load(f)
            results[model_key] = data
            print(f"[Geladen] {model_key}: {len(data.get('roi_brainscores', {}))} ROIs")
        else:
            print(f"[Nicht gefunden] {fname}")

    return results


def plot_heatmap(task: str, results: dict, output_path: str):
    """
    Heatmap: Brain Scores für alle ROIs × alle Modelle.
    """
    print(f"\n[1] Erstelle Heatmap...")

    # Gemeinsame ROIs finden
    common_rois = None
    for model_key, data in results.items():
        roi_set = set(data.get("roi_brainscores", {}).keys())
        if common_rois is None:
            common_rois = roi_set
        else:
            common_rois = common_rois & roi_set

    common_rois = sorted(list(common_rois))
    models = list(results.keys())

    if len(models) < 2 or len(common_rois) < 10:
        print(f"    [SKIP] Zu wenig gemeinsame ROIs ({len(common_rois)})")
        return

    # Score-Matrix erstellen
    score_matrix = np.zeros((len(common_rois), len(models)))

    for i, roi in enumerate(common_rois):
        for j, model in enumerate(models):
            score = results[model]["roi_brainscores"].get(roi, {}).get("mean_r", 0)
            score_matrix[i, j] = score

    # Nach durchschnittlichem Score sortieren
    mean_scores = score_matrix.mean(axis=1)
    sort_idx = np.argsort(mean_scores)[::-1]

    common_rois_sorted = [common_rois[i] for i in sort_idx]
    score_matrix_sorted = score_matrix[sort_idx]

    # Heatmap plotten
    fig, ax = plt.subplots(figsize=(10, max(12, len(common_rois_sorted) * 0.15)))

    im = ax.imshow(score_matrix_sorted, aspect='auto', cmap='RdYlBu_r',
                   vmin=0, vmax=0.5)

    # Labels
    ax.set_yticks(np.arange(len(common_rois_sorted)))
    ax.set_yticklabels(common_rois_sorted, fontsize=7)
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels([MODEL_NAMES[m].split('-')[0] if '-' in MODEL_NAMES[m] else MODEL_NAMES[m]
                        for m in models], fontsize=9)
    ax.set_xlabel('Modell')
    ax.set_ylabel('AAL3 ROI')
    ax.set_title(f'Encoding Model Brain Scores\n{task} Dataset')

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, label='Brain Score (Pearson r)')

    # Werte einzeichnen
    for i in range(len(common_rois_sorted)):
        for j in range(len(models)):
            val = score_matrix_sorted[i, j]
            if val > 0.25:
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                       color='white', fontsize=6)
            else:
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                       color='black', fontsize=6)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"    Gespeichert: {output_path}")
    plt.close()


def plot_delta_bar(task: str, results: dict, output_path: str,
                   encoder: str = "e5", baseline: str = "gpt2",
                   top_n: int = 20):
    """
    Bar-Plot: Δ Brain Score (Encoder - Baseline) für Top-ROIs.
    """
    print(f"\n[2] Erstelle Delta-Bar-Plot ({encoder} vs {baseline})...")

    if encoder not in results or baseline not in results:
        print(f"    [SKIP] Fehlende Modelle")
        return

    scores_enc = results[encoder].get("roi_brainscores", {})
    scores_base = results[baseline].get("roi_brainscores", {})

    # Delta für alle ROIs
    deltas = {}
    for roi in scores_enc.keys():
        if roi in scores_base:
            delta = scores_enc[roi].get("mean_r", 0) - scores_base[roi].get("mean_r", 0)
            deltas[roi] = delta

    # Nach Delta sortieren
    sorted_rois = sorted(deltas.keys(), key=lambda r: deltas[r], reverse=True)
    sorted_deltas = [deltas[r] for r in sorted_rois]

    # Top-N (positive und negative)
    top_positive = sorted_rois[:top_n]
    top_negative = sorted_rois[-top_n:] if len(sorted_rois) > top_n * 2 else []

    # Combined: top positive + top negative
    combined = list(set(top_positive) | set(top_negative))
    combined_sorted = sorted(combined, key=lambda r: deltas[r], reverse=True)
    combined_deltas = [deltas[r] for r in combined_sorted]

    # Plot
    fig, ax = plt.subplots(figsize=(10, max(8, len(combined_sorted) * 0.4)))

    y_pos = np.arange(len(combined_sorted))
    colors = ['green' if d > 0 else 'red' if d < 0 else 'gray'
              for d in combined_deltas]

    bars = ax.barh(y_pos, combined_deltas, color=colors, alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(combined_sorted, fontsize=9)
    ax.set_xlabel(f'Δ Brain Score ({MODEL_NAMES[encoder].split("-")[0]} - {MODEL_NAMES[baseline].split("-")[0]})')
    ax.set_title(f'Top ROIs mit größtem Unterschied\n{task}')
    ax.axvline(x=0, color='gray', linewidth=1)

    # Werte labeln
    for i, (roi, delta) in enumerate(zip(combined_sorted, combined_deltas)):
        sign = '+' if delta > 0 else ''
        ax.text(delta + (0.02 if delta >= 0 else -0.05), i,
               f'{sign}{delta:.3f}', va='center', fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"    Gespeichert: {output_path}")
    plt.close()


def plot_scatter(task: str, results: dict, output_path: str,
                 model1: str = "e5", model2: str = "gpt2"):
    """
    Scatter: Model 1 vs. Model 2 Brain Scores (jeder Punkt = ROI).
    """
    print(f"\n[3] Erstelle Scatter-Plot ({model1} vs {model2})...")

    if model1 not in results or model2 not in results:
        print(f"    [SKIP] Fehlende Modelle")
        return

    scores1 = results[model1].get("roi_brainscores", {})
    scores2 = results[model2].get("roi_brainscores", {})

    x_vals = []
    y_vals = []
    roi_names = []

    for roi in scores1.keys():
        if roi in scores2:
            x_vals.append(scores1[roi].get("mean_r", 0))
            y_vals.append(scores2[roi].get("mean_r", 0))
            roi_names.append(roi)

    x = np.array(x_vals)
    y = np.array(y_vals)

    # Korrelation
    if len(x) > 10:
        corr = np.corrcoef(x, y)[0, 1]
    else:
        corr = np.nan

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))

    scatter = ax.scatter(x, y, alpha=0.6, c='steelblue', s=50)

    # Diagonale
    min_val = min(x.min(), y.min())
    max_val = max(x.max(), y.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.5,
            label='Identität')

    # Top-10 ROIs labeln
    # Nach Abstand von Diagonale sortieren (stärkste Abweichungen)
    deviations = np.abs(x - y)
    top_idx = np.argsort(deviations)[-10:][::-1]

    for idx in top_idx:
        ax.annotate(roi_names[idx], (x[idx], y[idx]),
                   fontsize=7, alpha=0.7,
                   xytext=(5, 5), textcoords='offset points')

    ax.set_xlabel(f'{MODEL_NAMES[model1].split("-")[0]} Brain Score')
    ax.set_ylabel(f'{MODEL_NAMES[model2].split("-")[0]} Brain Score')
    ax.set_title(f'Modellvergleich: Scatter Plot\n{task} (n={len(x)} ROIs)\n'
                f'Korrelation: r={corr:.3f}')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"    Gespeichert: {output_path}")
    plt.close()


def plot_brain_map_projection(task: str, results: dict, output_path: str,
                               encoder: str = "e5", baseline: str = "gpt2"):
    """
    Brain Map: AAL3-Atlas Projection der Modelldifferenzen.

    Hinweis: Dies ist eine vereinfachte 1D-Projektion entlang des Atlas.
    Für echte räumliche Visualisierung würde nilearn benötigt werden.
    """
    print(f"\n[4] Erstelle Atlas-Projektion ({encoder} vs {baseline})...")

    if encoder not in results or baseline not in results:
        print(f"    [SKIP] Fehlende Modelle")
        return

    scores_enc = results[encoder].get("roi_brainscores", {})
    scores_base = results[baseline].get("roi_brainscores", {})

    # AAL3 Labels laden (in Reihenfolge)
    roi_order = []
    with open(AAL3_LABELS, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                roi_order.append(line)

    # Deltas in Atlas-Reihenfolge
    deltas = []
    valid_rois = []

    for roi in roi_order:
        if roi in scores_enc and roi in scores_base:
            delta = scores_enc[roi].get("mean_r", 0) - scores_base[roi].get("mean_r", 0)
            deltas.append(delta)
            valid_rois.append(roi)

    if len(deltas) < 10:
        print(f"    [SKIP] Zu wenig ROIs ({len(deltas)})")
        return

    # Kategorien für Färbung
    anatomical_groups = {
        'Subkortikal': ['N_Acc', 'Caudate', 'Putamen', 'Pallidum', 'Thal_',
                        'VTA', 'Amygdala', 'Hippocampus'],
        'Frontal': ['Frontal_', 'OFC', 'ACC'],
        'Temporal': ['Temporal_', 'Heschl'],
        'Parietal': ['Parietal_', 'Angular', 'SupraMarginal', 'Precuneus'],
        'Occipital': ['Occipital_', 'Calcarine', 'Cuneus', 'Lingual'],
        'Cingulate': ['Cingulate_'],
        'Cerebellum': ['Cerebellum_'],
    }

    # Plot
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # 1. Delta über Atlas-Position
    ax = axes[0]
    x_pos = np.arange(len(valid_rois))

    colors = ['green' if d > 0.02 else 'red' if d < -0.02 else 'gray'
              for d in deltas]

    ax.bar(x_pos, deltas, color=colors, alpha=0.7)
    ax.set_xlabel('AAL3 ROI Index')
    ax.set_ylabel(f'Δ Brain Score ({encoder} - {baseline})')
    ax.set_title(f'Modellunterschied über AAL3-Atlas\n{task}')
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.axhline(y=0.05, color='green', linewidth=0.5, linestyle='--', alpha=0.5)
    ax.axhline(y=-0.05, color='red', linewidth=0.5, linestyle='--', alpha=0.5)

    # 2. Heatmap mit anatomischen Gruppen
    ax = axes[1]

    # ROIs nach Gruppe färben
    group_colors = {
        'Subkortikal': '#e07b54',
        'Frontal': '#5b8db8',
        'Temporal': '#9b59b6',
        'Parietal': '#7dba84',
        'Occipital': '#d4a574',
        'Cingulate': '#a8a8a8',
        'Cerebellum': '#8fbc8f',
    }

    for roi, delta in zip(valid_rois, deltas):
        group_found = None
        for group, prefixes in anatomical_groups.items():
            if any(roi.startswith(p) for p in prefixes):
                group_found = group
                break

        if group_found is None:
            group_found = 'Cerebellum'  # Default für Cerebellum-ROIs ohne "Cerebellum_" Prefix

        color = group_colors.get(group_found, 'gray')
        ax.scatter(valid_rois.index(roi), delta, color=color, s=100, alpha=0.7)

    # Legende
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=g) for g, c in group_colors.items()]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8)
    ax.set_xlabel('AAL3 ROI Index')
    ax.set_ylabel(f'Δ Brain Score ({encoder} - {baseline})')
    ax.set_title('Anatomische Gruppierung')
    ax.axhline(y=0, color='black', linewidth=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"    Gespeichert: {output_path}")
    plt.close()


def create_summary_figure(task: str, results: dict, output_path: str):
    """
    Combined Summary Figure mit allen Vergleichen.
    """
    print(f"\n[5] Erstelle Summary-Figure...")

    if len(results) < 2:
        print(f"    [SKIP] Mindestens 2 Modelle benötigt")
        return

    models = list(results.keys())
    common_rois = None
    for m in models:
        roi_set = set(results[m].get("roi_brainscores", {}).keys())
        if common_rois is None:
            common_rois = roi_set
        else:
            common_rois = common_rois & roi_set

    common_rois = list(common_rois)

    if len(common_rois) < 10:
        print(f"    [SKIP] Zu wenig ROIs")
        return

    fig = plt.figure(figsize=(16, 12))

    # 1. Bar-Vergleich der Modelle (Top-15 ROIs)
    ax1 = fig.add_subplot(2, 2, 1)

    # Top-15 nach Durchschnitt
    mean_scores = {}
    for roi in common_rois:
        mean_scores[roi] = np.mean([
            results[m]["roi_brainscores"].get(roi, {}).get("mean_r", 0)
            for m in models
        ])

    top_rois = sorted(common_rois, key=lambda r: mean_scores[r], reverse=True)[:15]

    x = np.arange(len(top_rois))
    width = 0.25

    for i, model in enumerate(models):
        scores = [results[model]["roi_brainscores"].get(r, {}).get("mean_r", 0)
                  for r in top_rois]
        ax1.bar(x + i * width, scores, width, label=MODEL_NAMES[model].split('-')[0],
               color=MODEL_COLORS[model])

    ax1.set_xlabel('ROI')
    ax1.set_ylabel('Brain Score (Pearson r)')
    ax1.set_title(f'Top-15 ROIs nach Modell\n{task}')
    ax1.set_xticks(x + width)
    ax1.set_xticklabels(top_rois, rotation=45, ha='right', fontsize=8)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    # 2. Box-Plot der Score-Verteilung
    ax2 = fig.add_subplot(2, 2, 2)

    scores_by_model = []
    for model in models:
        roi_scores = []
        for roi in common_rois:
            score = results[model]["roi_brainscores"].get(roi, {}).get("mean_r", 0)
            if score > 0:
                roi_scores.append(score)
        scores_by_model.append(roi_scores)

    bp = ax2.boxplot(scores_by_model, labels=[MODEL_NAMES[m].split('-')[0] for m in models],
                    patch_artist=True)

    for patch, model in zip(bp['boxes'], models):
        patch.set_facecolor(MODEL_COLORS[model])
        patch.set_alpha(0.7)

    ax2.set_ylabel('Brain Score (Pearson r)')
    ax2.set_title('Verteilung über alle ROIs')
    ax2.grid(True, alpha=0.3, axis='y')

    # 3. Heatmap (alle ROIs × Modelle)
    ax3 = fig.add_subplot(2, 2, 3)

    score_matrix = np.zeros((len(common_rois), len(models)))
    for i, roi in enumerate(common_rois):
        for j, model in enumerate(models):
            score_matrix[i, j] = results[model]["roi_brainscores"].get(roi, {}).get("mean_r", 0)

    # Sortieren
    sort_idx = np.argsort(score_matrix.mean(axis=1))[::-1]
    score_matrix_sorted = score_matrix[sort_idx]
    common_rois_sorted = [common_rois[i] for i in sort_idx]

    im = ax3.imshow(score_matrix_sorted, aspect='auto', cmap='RdYlBu_r', vmin=0, vmax=0.5)
    ax3.set_yticks(np.arange(len(common_rois_sorted))[::max(1, len(common_rois_sorted)//20)])
    ax3.set_yticklabels([common_rois_sorted[i] for i in range(0, len(common_rois_sorted),
                                                              max(1, len(common_rois_sorted)//20))],
                       fontsize=7)
    ax3.set_xticks(np.arange(len(models)))
    ax3.set_xticklabels([MODEL_NAMES[m].split('-')[0] for m in models])
    ax3.set_xlabel('Modell')
    ax3.set_ylabel('ROI (nach Score sortiert)')
    ax3.set_title(f'Brain Score Heatmap\n{task}')

    plt.colorbar(im, ax=ax3, label='Brain Score')

    # 4.Delta-Bar-Plot (e5 - gpt2 falls verfügbar)
    if 'e5' in results and 'gpt2' in results:
        ax4 = fig.add_subplot(2, 2, 4)

        deltas = []
        for roi in common_rois:
            d = (results['e5']['roi_brainscores'].get(roi, {}).get('mean_r', 0) -
                 results['gpt2']['roi_brainscores'].get(roi, {}).get('mean_r', 0))
            deltas.append(d)

        sort_idx = np.argsort(deltas)[::-1][:20]
        sorted_deltas = [deltas[i] for i in sort_idx]
        sorted_rois = [common_rois[i] for i in sort_idx]

        colors = ['green' if d > 0 else 'red' if d < 0 else 'gray' for d in sorted_deltas]
        x = np.arange(len(sorted_deltas))

        ax4.barh(x, sorted_deltas, color=colors)
        ax4.set_yticks(x)
        ax4.set_yticklabels(sorted_rois, fontsize=8)
        ax4.set_xlabel('Δ Brain Score (E5 - GPT-2)')
        ax4.set_title(f'Top-20 Unterschiede\n{task}')
        ax4.axvline(x=0, color='gray', linewidth=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"    Gespeichert: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Visualisierung: Encoder-Modelle vs. GPT-2"
    )
    parser.add_argument("--task", type=str, default="pieman",
                       help="Task/Story name")
    parser.add_argument("--encoder", type=str, default="e5",
                       choices=["e5", "xlmr"],
                       help="Encoder-Modell für Vergleiche")
    parser.add_argument("--baseline", type=str, default="gpt2",
                       help="Baseline-Modell")
    parser.add_argument("--all", action="store_true",
                       help="Alle Visualisierungen erstellen")

    args = parser.parse_args()

    # Ergebnisse laden
    print(f"Lade Ergebnisse für Task: {args.task}")
    results = load_all_results(args.task)

    if len(results) < 2:
        print(f"[FEHLER] Mindestens 2 Modelle benötigt für Vergleich")
        return

    # Basis-Output-Pfad
    output_base = os.path.join(ANALYSIS_DIR, f"encoder_comparison_{args.task}")

    # Einzelne Plots
    plot_heatmap(args.task, results, f"{output_base}_heatmap.png")
    plot_delta_bar(args.task, results, f"{output_base}_delta_bar.png",
                   encoder=args.encoder, baseline=args.baseline)
    plot_scatter(args.task, results, f"{output_base}_scatter_{args.encoder}_vs_{args.baseline}.png",
                 model1=args.encoder, model2=args.baseline)
    plot_brain_map_projection(args.task, results,
                              f"{output_base}_atlas_projection_{args.encoder}_vs_{args.baseline}.png",
                              encoder=args.encoder, baseline=args.baseline)

    # Summary-Figure
    create_summary_figure(args.task, results, f"{output_base}_summary.png")

    print(f"\n[Fertig] Alle Visualisierungen gespeichert unter {ANALYSIS_DIR}")


if __name__ == "__main__":
    main()
