#!/usr/bin/env python3
"""
Extended AAL3 Forecast Score visualization with all subcortical + brainstem regions.

Creates 4-panel figure showing:
- Panel A: Subcortical structures (aseg striatum/limbic)
- Panel B: Thalamic nuclei (Thalamus_Nuclei_HCP)
- Panel C: Cerebellar lobules (SUIT)
- Panel D: Brainstem nuclei (dotplot)
"""

import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import matplotlib
matplotlib.use('Agg')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import subcortex_visualization as sv
import warnings
warnings.filterwarnings('ignore')

# Configuration (umgebungsvariable basierend für Portabilität)
_BASE_DIR = os.environ.get("PSYCH_GPT_DATA_ROOT", "/data/PSYCH-GPT/narrative-dataset")
ANALYSIS_DIR = os.environ.get("PSYCH_GPT_ANALYSIS", os.path.join(_BASE_DIR, "analysis"))

RESULTS_CSV = os.path.join(ANALYSIS_DIR, "aal3_results_full.csv")
MAPPING_CSV = os.path.join(ANALYSIS_DIR, "aal3_to_toolbox_mapping.csv")
BRAINSTEM_CSV = os.path.join(ANALYSIS_DIR, "aal3_results_brainstem.csv")
OUTPUT_DIR = ANALYSIS_DIR

def load_data():
    """Load AAL3 results and mapping."""
    results = pd.read_csv(RESULTS_CSV)
    mapping = pd.read_csv(MAPPING_CSV)
    return results, mapping

def get_data_for_atlas(results, mapping, atlas_name):
    """Extract data for a specific toolbox atlas."""
    subset = mapping[mapping['toolbox_atlas'] == atlas_name].copy()

    # Merge with results
    merged = pd.merge(
        subset,
        results,
        left_on='aal3_roi',
        right_on='roi',
        how='left'
    )

    # Prepare for plotting with correct format
    plot_data = merged[['toolbox_region', 'hemisphere', 'mean_score']].copy()
    plot_data.columns = ['region', 'Hemisphere', 'value']
    plot_data['Hemisphere'] = plot_data['Hemisphere'].str.upper()
    plot_data = plot_data.dropna(subset=['region', 'value'])

    return plot_data

def plot_aseg_panel(results, mapping, ax):
    """Panel A: Subcortical structures (aseg) - left hemisphere."""
    data = get_data_for_atlas(results, mapping, 'aseg')

    if len(data) == 0:
        ax.text(0.5, 0.5, 'No data for aseg atlas', ha='center', va='center', transform=ax.transAxes)
        return

    data_L = data[data['Hemisphere'] == 'L'].copy()
    if len(data_L) == 0:
        ax.text(0.5, 0.5, 'No left hemisphere data', ha='center', va='center', transform=ax.transAxes)
        return

    try:
        sv.plot_subcortical_data(
            data_L,
            atlas='aseg',
            hemisphere='L',
            value_column='value',
            fill_title='Forecast Score',
            cmap='coolwarm',
            vmin=-0.005,
            vmax=0.04,
            midpoint=0,
            ax=ax,
            show_figure=False,
            show_legend=True,
            fontsize=8
        )
        ax.set_title('A. Striatum & Limbic (aseg, L)', fontsize=11, fontweight='bold', loc='left', pad=10)
    except Exception as e:
        print(f"Warning: aseg plotting failed: {e}")
        ax.text(0.5, 0.5, f'Error: {str(e)[:40]}', ha='center', va='center', transform=ax.transAxes)

def plot_thalamus_panel(results, mapping, ax):
    """Panel B: Thalamic nuclei (Thalamus_Nuclei_HCP) - left hemisphere."""
    data = get_data_for_atlas(results, mapping, 'Thalamus_Nuclei_HCP')

    if len(data) == 0:
        ax.text(0.5, 0.5, 'No data for Thalamus', ha='center', va='center', transform=ax.transAxes)
        return

    data_L = data[data['Hemisphere'] == 'L'].copy()
    if len(data_L) == 0:
        ax.text(0.5, 0.5, 'No left hemisphere data', ha='center', va='center', transform=ax.transAxes)
        return

    try:
        sv.plot_subcortical_data(
            data_L,
            atlas='Thalamus_Nuclei_HCP',
            hemisphere='L',
            value_column='value',
            fill_title='Forecast Score',
            cmap='coolwarm',
            vmin=-0.005,
            vmax=0.025,
            midpoint=0,
            ax=ax,
            show_figure=False,
            show_legend=True,
            fontsize=8
        )
        ax.set_title('B. Thalamic Nuclei (HCP, L)', fontsize=11, fontweight='bold', loc='left', pad=10)
    except Exception as e:
        print(f"Warning: thalamus plotting failed: {e}")
        ax.text(0.5, 0.5, f'Error: {str(e)[:40]}', ha='center', va='center', transform=ax.transAxes)

def plot_cerebellum_panel(results, mapping, ax):
    """Panel C: Cerebellar lobules (SUIT) - bilateral."""
    data = get_data_for_atlas(results, mapping, 'SUIT_cerebellar_lobule')

    if len(data) == 0:
        ax.text(0.5, 0.5, 'No data for cerebellum', ha='center', va='center', transform=ax.transAxes)
        return

    try:
        sv.plot_subcortical_data(
            data,
            atlas='SUIT_cerebellar_lobule',
            hemisphere='both',
            value_column='value',
            fill_title='Forecast Score',
            cmap='coolwarm',
            vmin=-0.005,
            vmax=0.035,
            midpoint=0,
            ax=ax,
            show_figure=False,
            show_legend=True,
            fontsize=8
        )
        ax.set_title('C. Cerebellar Lobules (SUIT, bilateral)', fontsize=11, fontweight='bold', loc='left', pad=10)
    except Exception as e:
        print(f"Warning: cerebellum plotting failed: {e}")
        ax.text(0.5, 0.5, f'Error: {str(e)[:40]}', ha='center', va='center', transform=ax.transAxes)

def plot_brainstem_panel(results, ax):
    """Panel D: Brainstem nuclei (dotplot)."""
    # Load brainstem-specific results
    try:
        brainstem = pd.read_csv(BRAINSTEM_CSV).sort_values('mean_score', ascending=True)
    except FileNotFoundError:
        brainstem = results[results['roi'].str.contains('VTA|SN_|Raphe|LC|Red_N', na=False)].sort_values('mean_score', ascending=True)

    if len(brainstem) == 0:
        ax.text(0.5, 0.5, 'No brainstem data', ha='center', va='center', transform=ax.transAxes)
        return

    # Create dotplot
    y_pos = np.arange(len(brainstem))
    colors = ['#d62728' if sig else '#cccccc' for sig in brainstem['fdr_significant']]

    ax.scatter(brainstem['mean_score'], y_pos, s=120, c=colors, alpha=0.8, edgecolors='black', linewidth=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(brainstem['roi'], fontsize=9)
    ax.set_xlabel('Mean Forecast Score', fontsize=10, fontweight='bold')
    ax.set_title('D. Brainstem Nuclei', fontsize=11, fontweight='bold', loc='left', pad=10)
    ax.grid(True, axis='x', alpha=0.3, linestyle='--')
    ax.axvline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)

    # Legend
    red_patch = mpatches.Patch(color='#d62728', label='FDR-significant', alpha=0.8)
    gray_patch = mpatches.Patch(color='#cccccc', label='Not significant', alpha=0.8)
    ax.legend(handles=[red_patch, gray_patch], loc='lower right', fontsize=9, framealpha=0.95)

    # Add min/max text
    ax.text(0.98, 0.02, f'n={len(brainstem)}',
            transform=ax.transAxes, fontsize=8,
            ha='right', va='bottom', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

def main():
    print("Loading AAL3 results and mapping...")
    results, mapping = load_data()

    print(f"Total AAL3 regions: {len(results)}")
    print(f"Regions with mapping: {mapping['has_mapping'].sum()}")

    # Create figure with 2x2 subplots
    fig = plt.figure(figsize=(14, 12))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.35)

    print("\nCreating visualization panels...")

    # Panel A: aseg (subcortical)
    ax_a = fig.add_subplot(gs[0, 0])
    print("  Plotting Panel A (aseg/subcortical)...")
    plot_aseg_panel(results, mapping, ax_a)

    # Panel B: Thalamus_Nuclei_HCP
    ax_b = fig.add_subplot(gs[0, 1])
    print("  Plotting Panel B (thalamus)...")
    plot_thalamus_panel(results, mapping, ax_b)

    # Panel C: SUIT (cerebellum)
    ax_c = fig.add_subplot(gs[1, 0])
    print("  Plotting Panel C (cerebellum)...")
    plot_cerebellum_panel(results, mapping, ax_c)

    # Panel D: Brainstem dotplot
    ax_d = fig.add_subplot(gs[1, 1])
    print("  Plotting Panel D (brainstem)...")
    plot_brainstem_panel(results, ax_d)

    # Main title
    fig.suptitle('AAL-3 Forecast Score Visualization (pieman task, n=75)',
                 fontsize=14, fontweight='bold', y=0.995)

    # Save
    output_file = f'{OUTPUT_DIR}/aal3_subcortex_visualization_extended.png'
    print(f"\nSaving figure to {output_file}...")
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Saved: {output_file}")

    # Also save as PDF
    output_pdf = f'{OUTPUT_DIR}/aal3_subcortex_visualization_extended.pdf'
    plt.savefig(output_pdf, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Saved: {output_pdf}")

    plt.close()
    print("\nDone!")

if __name__ == '__main__':
    main()
