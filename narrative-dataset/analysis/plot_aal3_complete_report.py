#!/usr/bin/env python3
"""
Complete AAL-3 Forecast Score Report for any task/layer combination.

Generates all visualizations (cortical + subcortical) from pieman_forecast_score_roi_*.json.
Can be parameterized for different tasks, models, and layers.
"""

import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import matplotlib
matplotlib.use('Agg')

import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import nibabel as nib
from nilearn import plotting
import warnings
warnings.filterwarnings('ignore')

# Configuration (umgebungsvariable basierend für Portabilität)
_BASE_DIR = os.environ.get("PSYCH_GPT_DATA_ROOT", "/data/PSYCH-GPT/narrative-dataset")
ANALYSIS_DIR = os.environ.get("PSYCH_GPT_ANALYSIS", os.path.join(_BASE_DIR, "analysis"))
ROI_DIR = os.environ.get("PSYCH_GPT_ROIS", os.path.join(_BASE_DIR, "rois"))

DEFAULT_TASK = 'pieman'
DEFAULT_MODEL = 'gpt2'
DEFAULT_LAYER = 8
OUTPUT_DIR = ANALYSIS_DIR
AAL3_ATLAS = os.path.join(ROI_DIR, "aal3", "aal3_combined.nii.gz")

class AAL3Reporter:
    def __init__(self, task=DEFAULT_TASK, model=DEFAULT_MODEL, layer=DEFAULT_LAYER):
        self.task = task
        self.model = model
        self.layer = layer
        self.json_file = os.path.join(OUTPUT_DIR, f'{task}_forecast_score_roi_model-{model}_layer-{layer}_atlas-aal3_aggregated.json')
        self.results_df = None
        self.load_data()

    def load_data(self):
        """Load forecast scores from JSON."""
        print(f"Loading {self.json_file}...")
        try:
            with open(self.json_file, 'r') as f:
                data = json.load(f)
        except FileNotFoundError:
            print(f"✗ File not found: {self.json_file}")
            sys.exit(1)

        # Extract mean scores per ROI
        roi_data = []
        for roi, roi_info in data.get('forecast_scores', {}).items():
            # Get mean score across all lags (or at optimal lag d_star)
            d_star = roi_info.get('d_star', 0)
            mean_scores = roi_info.get('mean_score', [])

            if mean_scores:
                # Use mean score at d_star lag if available
                try:
                    d_values = roi_info.get('d_values', [])
                    d_star_idx = d_values.index(d_star)
                    score_at_d_star = mean_scores[d_star_idx]
                except (ValueError, IndexError):
                    # Fallback: use overall mean
                    score_at_d_star = np.mean(mean_scores)
            else:
                score_at_d_star = 0

            roi_data.append({
                'roi': roi,
                'mean_score': score_at_d_star,
                'd_star': d_star,
                'n_scores': len(mean_scores)
            })

        self.results_df = pd.DataFrame(roi_data)
        print(f"✓ Loaded {len(self.results_df)} regions")
        print(f"  Task: {self.task}")
        print(f"  Model: {self.model}")
        print(f"  Layer: {self.layer}")
        return self.results_df

    def get_cortical_data(self):
        """Extract cortical regions."""
        # Load mapping
        mapping = pd.read_csv('analysis/aal3_to_toolbox_mapping.csv')
        cortical = mapping[mapping['region_type'] == 'cortical'].copy()
        merged = pd.merge(cortical, self.results_df, left_on='aal3_roi', right_on='roi', how='left')
        return merged[['aal3_roi', 'mean_score']].dropna()

    def get_subcortical_data(self):
        """Extract subcortical regions."""
        mapping = pd.read_csv('analysis/aal3_to_toolbox_mapping.csv')
        subcortical = mapping[mapping['region_type'] != 'cortical'].copy()
        merged = pd.merge(subcortical, self.results_df, left_on='aal3_roi', right_on='roi', how='left')
        return merged[['aal3_roi', 'mean_score', 'region_type']].dropna()

    def plot_cortex_summary(self, output_file):
        """Create cortical summary figure."""
        print("\nGenerating cortical summary...")
        cortical_data = self.get_cortical_data()

        if len(cortical_data) == 0:
            print("  No cortical data")
            return

        fig = plt.figure(figsize=(14, 10))
        gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

        # Prepare cortical data
        cortical_full = cortical_data.copy()
        cortical_full['hemi'] = cortical_full['aal3_roi'].str.extract(r'(_L|_R)$')[0]

        # Panel A: Sorted regions
        ax_a = fig.add_subplot(gs[0, 0])
        top_10 = cortical_full.nlargest(10, 'mean_score').sort_values('mean_score', ascending=True)
        ax_a.barh(range(len(top_10)), top_10['mean_score'].values, color='steelblue', alpha=0.7)
        ax_a.set_yticks(range(len(top_10)))
        ax_a.set_yticklabels(top_10['aal3_roi'].values, fontsize=9)
        ax_a.set_xlabel('Forecast Score', fontweight='bold')
        ax_a.set_title('A. Top 10 Cortical Regions', fontweight='bold', loc='left')
        ax_a.grid(True, axis='x', alpha=0.3)

        # Panel B: All cortical regions sorted
        ax_b = fig.add_subplot(gs[0, 1])
        all_sorted = cortical_full.sort_values('mean_score', ascending=False).reset_index(drop=True)
        ax_b.scatter(range(len(all_sorted)), all_sorted['mean_score'].values,
                    c=all_sorted['mean_score'].values, cmap='RdYlGn', s=50, alpha=0.7, edgecolors='black')
        ax_b.set_xlabel('Region Rank', fontweight='bold')
        ax_b.set_ylabel('Forecast Score', fontweight='bold')
        ax_b.set_title('B. All Cortical Regions (sorted)', fontweight='bold', loc='left')
        ax_b.grid(True, alpha=0.3)

        # Panel C: Hemisphere comparison
        ax_c = fig.add_subplot(gs[1, 0])
        hemi_stats = cortical_full.groupby('hemi')['mean_score'].agg(['mean', 'std', 'count'])
        x_pos = [0, 1]
        bars = ax_c.bar(x_pos, hemi_stats['mean'].values, yerr=hemi_stats['std'].values,
                       color=['green', 'orange'], alpha=0.7, error_kw={'elinewidth': 2})
        ax_c.set_xticks(x_pos)
        ax_c.set_xticklabels(['Left', 'Right'], fontsize=11)
        ax_c.set_ylabel('Mean Forecast Score', fontweight='bold')
        ax_c.set_title('C. Hemisphere Comparison', fontweight='bold', loc='left')
        ax_c.grid(True, axis='y', alpha=0.3)
        # Add values on bars
        for i, (bar, row) in enumerate(zip(bars, hemi_stats.iterrows())):
            height = bar.get_height()
            ax_c.text(bar.get_x() + bar.get_width()/2., height,
                     f'{height:.4f}\n(n={int(row[1]["count"])})',
                     ha='center', va='bottom', fontsize=9)

        # Panel D: Score distribution
        ax_d = fig.add_subplot(gs[1, 1])
        ax_d.hist(cortical_full['mean_score'].values, bins=20, color='purple', alpha=0.7, edgecolor='black')
        mean_val = cortical_full['mean_score'].mean()
        ax_d.axvline(mean_val, color='red', linestyle='--', linewidth=2.5, label=f'Mean={mean_val:.5f}')
        ax_d.set_xlabel('Forecast Score', fontweight='bold')
        ax_d.set_ylabel('Frequency', fontweight='bold')
        ax_d.set_title('D. Score Distribution', fontweight='bold', loc='left')
        ax_d.legend(fontsize=9)
        ax_d.grid(True, axis='y', alpha=0.3)

        fig.suptitle(f'AAL-3 Cortical Analysis: {self.task} (layer {self.layer}, n={len(cortical_full)})',
                    fontsize=14, fontweight='bold')

        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"  ✓ Saved: {output_file}")
        plt.close()

    def plot_subcortex_summary(self, output_file):
        """Create subcortical summary (by type)."""
        print("\nGenerating subcortical summary...")
        subcortical_data = self.get_subcortical_data()

        if len(subcortical_data) == 0:
            print("  No subcortical data")
            return

        fig = plt.figure(figsize=(14, 8))
        gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

        # Panel A: By region type
        ax_a = fig.add_subplot(gs[0, :])
        type_stats = subcortical_data.groupby('region_type')['mean_score'].mean().sort_values(ascending=True)
        ax_a.barh(range(len(type_stats)), type_stats.values, color='steelblue', alpha=0.7)
        ax_a.set_yticks(range(len(type_stats)))
        ax_a.set_yticklabels([t.replace('_', ' ').title() for t in type_stats.index], fontsize=10)
        ax_a.set_xlabel('Mean Forecast Score', fontweight='bold', fontsize=11)
        ax_a.set_title('A. Subcortical by Type (Striatum, Thalamus, Cerebellum, Brainstem)',
                      fontweight='bold', loc='left', fontsize=12)
        ax_a.grid(True, axis='x', alpha=0.3)

        # Panel B: Top regions by type
        axes = [fig.add_subplot(gs[1, i]) for i in range(2)]
        types = ['thalamus', 'striatum']
        colors = ['purple', 'orange']

        for ax, region_type, color in zip(axes, types, colors):
            data = subcortical_data[subcortical_data['region_type'] == region_type].nlargest(8, 'mean_score')
            if len(data) > 0:
                ax.barh(range(len(data)), data['mean_score'].values, color=color, alpha=0.7)
                ax.set_yticks(range(len(data)))
                ax.set_yticklabels(data['aal3_roi'].values, fontsize=8)
                ax.set_xlabel('Score', fontweight='bold')
                ax.set_title(f'Top {region_type.title()}', fontweight='bold', loc='left')
                ax.grid(True, axis='x', alpha=0.3)

        fig.suptitle(f'AAL-3 Subcortical Analysis: {self.task} (layer {self.layer})',
                    fontsize=14, fontweight='bold')

        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"  ✓ Saved: {output_file}")
        plt.close()

    def create_cortex_volume(self):
        """Create 3D cortical volume for glass brain visualization."""
        print("\nCreating cortical volume...")

        atlas_img = nib.load(AAL3_ATLAS)
        atlas_data = atlas_img.get_fdata()
        cortex_volume = np.zeros_like(atlas_data, dtype=np.float32)

        # Load AAL3 labels
        aal3_labels = {}
        with open('rois/aal3/aal3_labels.txt', 'r') as f:
            for i, line in enumerate(f, 1):
                parts = line.strip().split('\t')
                label = parts[1] if len(parts) > 1 else parts[0]
                aal3_labels[i] = label

        # Get cortical mask
        mapping = pd.read_csv('analysis/aal3_to_toolbox_mapping.csv')
        cortical_rois = set(mapping[mapping['region_type'] == 'cortical']['aal3_roi'].values)

        # Map scores
        score_dict = dict(zip(self.results_df['roi'], self.results_df['mean_score']))
        n_mapped = 0
        for idx, label in aal3_labels.items():
            if label in cortical_rois and label in score_dict:
                score = score_dict[label]
                mask = atlas_data == idx
                if np.any(mask):
                    cortex_volume[mask] = score
                    n_mapped += 1

        print(f"  ✓ Mapped {n_mapped} cortical regions to volume")
        return nib.Nifti1Image(cortex_volume, atlas_img.affine)

    def plot_cortex_glassbrain(self, output_file):
        """Create glass brain visualization."""
        print("\nGenerating glass brain view...")

        cortex_vol = self.create_cortex_volume()
        nonzero = cortex_vol.get_fdata()[cortex_vol.get_fdata() != 0]

        if len(nonzero) == 0:
            print("  No cortical data for glass brain")
            return

        vmin, vmax = np.percentile(nonzero, [5, 95])

        fig = plt.figure(figsize=(12, 4))
        for i, (title, proj) in enumerate(zip(['Sagittal', 'Coronal', 'Axial'], ['x', 'y', 'z'])):
            ax = plt.subplot(1, 3, i + 1)
            plotting.plot_glass_brain(
                cortex_vol, colorbar=False, cmap='coolwarm',
                vmin=vmin, vmax=vmax, title=title, axes=ax
            )

        fig.suptitle(f'AAL-3 Cortical Glass Brain: {self.task} (layer {self.layer})',
                    fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"  ✓ Saved: {output_file}")
        plt.close()

    def generate_report(self):
        """Generate all visualizations."""
        print(f"\n{'='*60}")
        print(f"AAL-3 Forecast Score Report")
        print(f"Task: {self.task} | Model: {self.model} | Layer: {self.layer}")
        print(f"{'='*60}")

        # Cortical summaries
        self.plot_cortex_summary(f'{OUTPUT_DIR}/{self.task}_layer{self.layer}_cortex_summary.png')
        self.plot_subcortex_summary(f'{OUTPUT_DIR}/{self.task}_layer{self.layer}_subcortex_summary.png')

        # Glass brain
        self.plot_cortex_glassbrain(f'{OUTPUT_DIR}/{self.task}_layer{self.layer}_cortex_glassbrain.png')

        print(f"\n✓ Report complete!")
        print(f"\nGenerated files:")
        print(f"  - {self.task}_layer{self.layer}_cortex_summary.png")
        print(f"  - {self.task}_layer{self.layer}_subcortex_summary.png")
        print(f"  - {self.task}_layer{self.layer}_cortex_glassbrain.png")

def main():
    # Parse arguments
    task = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_TASK
    layer = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_LAYER

    # Generate report
    reporter = AAL3Reporter(task=task, model=DEFAULT_MODEL, layer=layer)
    reporter.generate_report()

if __name__ == '__main__':
    main()
