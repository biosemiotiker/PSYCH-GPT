"""
Forecast Score Analysis: Forecast Distance (d*)
================================================

Caucheteux et al. (2023): For each ROI, compute forecast score F^(d)
at lags d ∈ [-10, 30] and identify optimal lag d* = argmax_d F^(d).

Forecast Score F^(d) = R(PCA(X) ⊕ PCA(X̃^(d))) - R(PCA(X))
where X̃^(d) = concat(X_{n+d-w+1}, ..., X_{n+d})

Output: analysis/<task>_forecast_score_roi_model-<model>_layer-<layer>.json
  - forecast_scores[roi][d] = [F^(d)_s1, F^(d)_s2, ...]
  - d_star per ROI
  - Wilcoxon p-values, FDR-corrected q-values

Usage:
  python analysis/forecast_score_roi.py \
    --task pieman --layer 8 --model gpt2 \
    --d-range "-10,30" --w 7 [--pilot sub-002]
"""

import argparse
import json
import os
import sys
import warnings
from collections import defaultdict

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import fdrcorrection

# Import core utilities
import importlib.util
# Dynamically locate encoding_model_roi relative to this script
_script_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_script_dir)
_encoding_model_path = os.path.join(_parent_dir, "narratives", "code", "encoding_model_roi.py")
if not os.path.exists(_encoding_model_path):
    _encoding_model_path = os.path.join(_parent_dir, "analysis", "encoding_model_roi.py")

spec = importlib.util.spec_from_file_location("encoding_model_roi", _encoding_model_path)
encoding_model_roi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(encoding_model_roi)

BASE_DIR     = encoding_model_roi.BASE_DIR
ANALYSIS_DIR = encoding_model_roi.ANALYSIS_DIR
ROI_DIR      = encoding_model_roi.ROI_DIR
TR           = encoding_model_roi.TR
TRIM_TRS     = encoding_model_roi.TRIM_TRS
ROI_NAMES    = encoding_model_roi.ROI_NAMES

load_word_timing = encoding_model_roi.load_word_timing
compute_gpt2_features = encoding_model_roi.compute_gpt2_features
build_encoding_features = encoding_model_roi.build_encoding_features
get_bold_paths = encoding_model_roi.get_bold_paths
extract_roi_timeseries = encoding_model_roi.extract_roi_timeseries
load_confounds = encoding_model_roi.load_confounds
regress_confounds = encoding_model_roi.regress_confounds
zscore = encoding_model_roi.zscore
load_roi_masks = encoding_model_roi.load_roi_masks

from forecast_utils import (
    build_forecast_feature_matrix, compute_forecast_score,
    ridge_brain_score_pca_only, ridge_brain_score_pca,
)

warnings.filterwarnings("ignore", category=FutureWarning)

# ══════════════════════════════════════════════════════════════════════════════
# Constants
# ══════════════════════════════════════════════════════════════════════════════

AFNI_NOSMOOTH_DIR = os.path.join(BASE_DIR, "derivatives/afni-nosmooth")
TASK_META = os.path.join(BASE_DIR, "code/task_meta.json")
SCAN_EXCLUDE = os.path.join(BASE_DIR, "code/scan_exclude.json")

# Default alphas for ridge regression (reduced for speed)
alphas_default = np.logspace(-1, 8, 5).tolist()

ROI_NAMES_LANGUAGE      = ["stg", "ifg", "heschl", "supramarginal"]
ROI_NAMES_MEMORY_EMOTION = ["hippocampus", "acc", "mpfc"]
ROI_NAMES_CONTROL       = ["precentral", "v1"]
ROI_NAMES_TO_ANALYZE    = ROI_NAMES_LANGUAGE + ROI_NAMES_MEMORY_EMOTION + ROI_NAMES_CONTROL


def load_metadata():
    """Load task and scan exclusion metadata."""
    with open(TASK_META) as f:
        task_meta = json.load(f)
    with open(SCAN_EXCLUDE) as f:
        scan_exclude = json.load(f)
    return task_meta, scan_exclude


def run_forecast_analysis(task: str, model: str = "gpt2", layer: int = 8,
                         d_range: tuple = (-10, 30), w: int = 7,
                         pilot: str | None = None, n_pca: int = 20,
                         n_folds: int = 2, atlas_cfg: dict | None = None,
                         roi_names_to_analyze: list | None = None,
                         output_suffix: str = ""):
    """Run forecast score analysis for a task.

    Parameters
    ----------
    task : str — task name (e.g., "pieman")
    model : str — language model (default: "gpt2")
    layer : int — which transformer layer to use
    d_range : tuple — (d_min, d_max) inclusive
    w : int — window width in words
    pilot : str — optional subject ID to test on (e.g., "sub-002")
    n_pca : int — PCA components
    n_folds : int — cross-validation folds (default: 2 for speed)
    atlas_cfg : dict — atlas configuration (loaded from atlas_config.py)
    roi_names_to_analyze : list — specific ROI names to analyze (subset of atlas)
    output_suffix : str — optional suffix for output filename (e.g., "_subset-1")
    """
    print(f"\n{'='*80}")
    print(f"Forecast Score Analysis: {task}")
    print(f"  Model: {model}, Layer: {layer}")
    print(f"  d_range: {d_range}, window_width: {w}")
    print(f"  PCA: {n_pca} components")
    print(f"{'='*80}\n")

    task_meta, scan_exclude = load_metadata()

    if task not in task_meta:
        raise ValueError(f"Task {task} not in task_meta.json")

    subjects = list(task_meta[task].keys())
    if pilot:
        subjects = [pilot]
    print(f"[setup] Analyzing {len(subjects)} subject(s): {subjects[:3]}...")

    # Determine ROI names and directory based on atlas_cfg
    if atlas_cfg is not None:
        roi_dir_to_use = atlas_cfg['roi_dir']
        roi_names_available_cfg = atlas_cfg['roi_names']
        if roi_names_to_analyze is None:
            roi_names_to_analyze_local = roi_names_available_cfg
        else:
            roi_names_to_analyze_local = roi_names_to_analyze
    else:
        roi_dir_to_use = ROI_DIR
        roi_names_to_analyze_local = roi_names_to_analyze if roi_names_to_analyze is not None else ROI_NAMES_TO_ANALYZE

    # Load ROI masks
    roi_masks = {}
    for roi in roi_names_to_analyze_local:
        fn = os.path.join(roi_dir_to_use,
                          f"roi-{roi}_space-MNI152NLin2009cAsym_res-2mm_mask.nii.gz")
        if os.path.exists(fn):
            roi_masks[roi] = nib.load(fn)
    rois_to_use = list(roi_masks.keys())
    print(f"[setup] Atlas: {atlas_cfg['name'] if atlas_cfg else 'harvard-oxford'}")
    print(f"[setup] ROI directory: {roi_dir_to_use}")
    print(f"[setup] ROIs: {len(rois_to_use)}/{len(roi_names_to_analyze_local)}\n")

    # Load stimulus timing
    align_csv = os.path.join(BASE_DIR, f"stimuli/gentle/{task}/align.csv")
    if not os.path.exists(align_csv):
        raise FileNotFoundError(f"Alignment file not found: {align_csv}")

    words, word_onsets = load_word_timing(align_csv)

    # Compute LM features once (shared across all subjects)
    print(f"\n[lm] Computing {model} features (layer {layer}) …")
    word_features, _ = compute_gpt2_features(words, model_name=model, layer=layer)
    print(f"[lm] word_features shape: {word_features.shape}")

    # Initialize result storage
    results = {
        "task": task,
        "atlas": atlas_cfg['name'] if atlas_cfg else "harvard-oxford",
        "model": model,
        "layer": layer,
        "w": w,
        "d_range": list(d_range),
        "n_pca": n_pca,
        "n_subjects": len(subjects),
        "subjects": subjects,
        "base_brain_scores": {},
        "forecast_scores": {},
    }

    # Per-subject scores: forecast_scores[roi][d] = [score_s1, score_s2, ...]
    forecast_by_roi_d = defaultdict(lambda: defaultdict(list))
    base_by_roi = defaultdict(list)
    d_values = list(range(d_range[0], d_range[1] + 1))

    # Loop over subjects
    for subj_idx, subject in enumerate(subjects):
        print(f"\n[{subj_idx+1}/{len(subjects)}] {subject}")

        # Get BOLD paths
        bold_paths = get_bold_paths(subject, scan_exclude, task, AFNI_NOSMOOTH_DIR)
        if not bold_paths:
            print(f"  [WARNING] No BOLD files found; skipping")
            continue

        # Load and concatenate BOLD runs
        roi_timeseries_all = {roi: [] for roi in rois_to_use}
        n_trs_total = 0
        resampled_masks = {}

        for run_label, bold_fn in bold_paths:
            print(f"  {run_label}")

            # Load BOLD
            bold_img = nib.load(bold_fn)
            bold_data = bold_img.get_fdata(dtype=np.float32)
            n_trs = bold_data.shape[-1]
            n_trs_total += n_trs
            print(f"    n_trs: {n_trs}")

            # Extract ROI timeseries
            ts_dict, resampled_masks = extract_roi_timeseries(
                bold_img, roi_masks, resampled_masks
            )

            # Load and apply confounds
            C = load_confounds(bold_fn, strategy="motion_deriv")
            if C is not None:
                print(f"    confounds: {C.shape}")

            # Regress confounds per ROI
            for roi in rois_to_use:
                if roi in ts_dict:
                    ts = ts_dict[roi]
                    if C is not None:
                        ts = regress_confounds(ts, C)
                    roi_timeseries_all[roi].append(ts)

        # Concatenate runs
        for roi in rois_to_use:
            if len(roi_timeseries_all[roi]) > 0:
                roi_timeseries_all[roi] = np.concatenate(roi_timeseries_all[roi])

        # Build encoding features (once per subject+task combination)
        print(f"  Building encoding features …")
        X_enc, _, trim_start = build_encoding_features(
            word_features, np.zeros_like(words, dtype=float),  # dummy surprise
            word_onsets, n_trs_total, onset_trs=0
        )
        n_usable = len(X_enc)

        # Trim ROI timeseries to match X_enc length
        for roi in rois_to_use:
            if len(roi_timeseries_all[roi]) > 0:
                roi_timeseries_all[roi] = roi_timeseries_all[roi][trim_start:trim_start + n_usable]

        # Compute baseline brain scores (R(PCA(X))) — once per ROI, cached
        print(f"  Computing baseline brain scores …")
        r_base_cache = {}
        for roi in rois_to_use:
            if roi not in roi_timeseries_all or len(roi_timeseries_all[roi]) == 0:
                print(f"    {roi}: no data; skipping")
                continue

            y = roi_timeseries_all[roi]
            if len(y) != n_usable:
                print(f"    {roi}: length mismatch ({len(y)} vs {n_usable}); skipping")
                continue

            y_trim = zscore(y)
            r_base = ridge_brain_score_pca_only(
                X_enc, y_trim, n_splits=n_folds, n_pca=n_pca, alphas=alphas_default
            )
            r_base_cache[roi] = r_base
            base_by_roi[roi].append(r_base)
            print(f"    {roi}: r_base = {r_base:.4f}")

        # Compute forecast scores at each lag
        print(f"  Computing forecast scores for d ∈ [{d_range[0]}, {d_range[1]}] …")

        for d in d_values:
            # Build forecast feature matrix ONCE per d (independent of ROI)
            X_forecast = build_forecast_feature_matrix(
                word_features, word_onsets, n_trs_total, TR,
                trim_start, n_usable, d=d, w=w
            )
            if X_forecast is None:
                continue

            for roi in rois_to_use:
                if roi not in r_base_cache:
                    continue

                y_trim = zscore(roi_timeseries_all[roi])
                r_forecast = ridge_brain_score_pca(
                    X_enc, X_forecast, y_trim,
                    n_splits=n_folds, n_pca=n_pca, alphas=alphas_default
                )
                # forecast_score = R(PCA(X) ⊕ PCA(X̃)) - R(PCA(X))
                forecast_score = r_forecast - r_base_cache[roi]
                forecast_by_roi_d[roi][d].append(forecast_score)

        print(f"  ✓ {subject} complete\n")

    # Aggregate results
    print(f"\n[aggregation] Compiling results …\n")

    for roi in rois_to_use:
        # Base brain scores
        if len(base_by_roi[roi]) > 0:
            results["base_brain_scores"][roi] = {
                "mean_r": float(np.mean(base_by_roi[roi])),
                "se_r": float(np.std(base_by_roi[roi]) / np.sqrt(len(base_by_roi[roi]))),
                "scores_per_subject": [float(s) for s in base_by_roi[roi]],
            }

        # Forecast scores
        results["forecast_scores"][roi] = {
            "d_values": d_values,
            "scores_per_subject": [],
            "mean_score": [],
            "se_score": [],
            "d_star": None,
            "wilcoxon_p": [],
            "fdr_q": [],
        }

        if len(forecast_by_roi_d[roi]) > 0:
            # Collect scores per d
            scores_by_d = []
            for d in d_values:
                if d in forecast_by_roi_d[roi]:
                    scores_by_d.append(forecast_by_roi_d[roi][d])
                else:
                    scores_by_d.append([])

            results["forecast_scores"][roi]["scores_per_subject"] = [
                [float(s) for s in scores] for scores in scores_by_d
            ]

            # Means and SEs
            for d_scores in scores_by_d:
                if len(d_scores) > 0:
                    results["forecast_scores"][roi]["mean_score"].append(
                        float(np.mean(d_scores))
                    )
                    results["forecast_scores"][roi]["se_score"].append(
                        float(np.std(d_scores) / np.sqrt(len(d_scores)))
                    )
                else:
                    results["forecast_scores"][roi]["mean_score"].append(0.0)
                    results["forecast_scores"][roi]["se_score"].append(0.0)

            # Find d* = argmax mean score
            mean_scores = np.array(results["forecast_scores"][roi]["mean_score"])
            if len(mean_scores) > 0 and np.max(mean_scores) > 0:
                d_star_idx = np.argmax(mean_scores)
                results["forecast_scores"][roi]["d_star"] = d_values[d_star_idx]

            # Wilcoxon test: F^(d) > 0 for each d
            for d_scores in scores_by_d:
                if len(d_scores) >= 2:
                    stat, pval = wilcoxon(d_scores, alternative="greater")
                    results["forecast_scores"][roi]["wilcoxon_p"].append(float(pval))
                else:
                    results["forecast_scores"][roi]["wilcoxon_p"].append(1.0)

            # FDR correction
            p_vals = np.array(results["forecast_scores"][roi]["wilcoxon_p"])
            if len(p_vals) > 0:
                _, q_vals = fdrcorrection(p_vals, alpha=0.01)
                results["forecast_scores"][roi]["fdr_q"] = [float(q) for q in q_vals]

        # Print summary
        if results["forecast_scores"][roi]["d_star"] is not None:
            d_star = results["forecast_scores"][roi]["d_star"]
            mean_at_dstar = results["forecast_scores"][roi]["mean_score"][
                d_values.index(d_star)
            ]
            print(f"{roi:15s} d* = {d_star:3d} (F = {mean_at_dstar:+.4f})")
        else:
            print(f"{roi:15s} d* = None (no forecast gain)")

    # Save results
    atlas_suffix = "" if atlas_cfg is None or atlas_cfg['name'] == "harvard-oxford" else f"_atlas-{atlas_cfg['name']}"
    output_fn = os.path.join(
        ANALYSIS_DIR,
        f"{task}_forecast_score_roi_model-{model}_layer-{layer}{atlas_suffix}{output_suffix}.json"
    )
    with open(output_fn, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n[output] {output_fn}")
    print(f"[output] Forecast scores saved ✓")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="pieman", help="Task name")
    parser.add_argument("--model", default="gpt2", help="Language model")
    parser.add_argument("--layer", type=int, default=8, help="Transformer layer")
    parser.add_argument("--d-range", default="-10,30",
                       help="Lag range: 'd_min,d_max' (e.g., '-10,30')")
    parser.add_argument("--w", type=int, default=7, help="Window width")
    parser.add_argument("--pilot", help="Pilot subject ID")
    parser.add_argument("--n-pca", type=int, default=20, help="PCA components")
    parser.add_argument("--n-folds", type=int, default=2, help="Cross-validation folds (default: 2 for speed)")
    parser.add_argument("--atlas", type=str, default="harvard-oxford",
                        choices=["harvard-oxford", "aal3"],
                        help="Atlas for ROI analysis (default: harvard-oxford)")
    parser.add_argument("--roi-range", type=str, default=None,
                        help="ROI index range for parallel processing (e.g., '1-41', '42-82', '83-124', '125-165')")
    parser.add_argument("--output-suffix", type=str, default="",
                        help="Additional suffix for output filename (e.g., '_sub-002')")

    args = parser.parse_args()

    # Parse d_range
    d_min, d_max = map(int, args.d_range.split(','))
    d_range = (d_min, d_max)

    # Load atlas configuration
    from atlas_config import get_atlas_config
    atlas_cfg = get_atlas_config(args.atlas)
    roi_dir = atlas_cfg['roi_dir']
    roi_names_available = atlas_cfg['roi_names']

    # Handle --roi-range for parallel processing
    output_suffix = args.output_suffix
    if args.roi_range:
        try:
            start, end = map(int, args.roi_range.split('-'))
            # Convert 1-based indices to 0-based
            roi_names_available = roi_names_available[start-1:end]
            output_suffix = args.output_suffix + f"_subset-{start}-{end}"
            print(f"[CONFIG] ROI range: {args.roi_range} → {len(roi_names_available)} ROIs ({roi_names_available[0]} to {roi_names_available[-1]})")
            print(f"[CONFIG] Output suffix: {output_suffix}")
        except (ValueError, IndexError) as e:
            print(f"ERROR: Invalid --roi-range '{args.roi_range}'. Use format: '1-41', '42-82', etc.")
            sys.exit(1)

    # Run analysis
    results = run_forecast_analysis(
        task=args.task,
        model=args.model,
        layer=args.layer,
        d_range=d_range,
        w=args.w,
        pilot=args.pilot,
        n_pca=args.n_pca,
        n_folds=args.n_folds,
        atlas_cfg=atlas_cfg,
        roi_names_to_analyze=roi_names_available if args.atlas == "aal3" else None,
        output_suffix=output_suffix,
    )
