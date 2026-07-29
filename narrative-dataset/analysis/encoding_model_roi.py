"""
Encoding Model: Language Model Brain Score per ROI
===================================================
Task: configurable via --task (default: pieman)
Features: LM hidden states at a given layer, convolved with SPM HRF
Metric: Pearson r (5-fold cross-validated ridge regression)
Output: analysis/<task>_roi_brainscores_<suffix>.json + .png

Usage:
    python analysis/encoding_model_roi.py [--task pieman] [--pilot sub-XXX]
                                          [--no-plot] [--layer 8] [--model gpt2]
                                          [--nosmooth]
"""

import argparse
import json
import os
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from nibabel.affines import apply_affine
from scipy.stats import pearsonr, ttest_1samp, gamma as gamma_dist, t as t_dist
from scipy.signal import fftconvolve
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

warnings.filterwarnings("ignore", category=FutureWarning)

# ── Paths ──────────────────────────────────────────────────────────────────────
# Environment variables for portable installation:
#   PSYCH_GPT_DATA_ROOT  - Root data directory (default: /data/PSYCH-GPT/narrative-dataset)
#   PSYCH_GPT_ANALYSIS   - Analysis output directory (default: data_root/analysis)
#   PSYCH_GPT_ROIS       - ROI masks directory (default: data_root/rois)

_BASE_DIR = os.environ.get("PSYCH_GPT_DATA_ROOT", "/data/PSYCH-GPT/narrative-dataset")
BASE_DIR     = os.path.join(_BASE_DIR, "narratives")
ANALYSIS_DIR = os.environ.get("PSYCH_GPT_ANALYSIS", os.path.join(_BASE_DIR, "analysis"))
ROI_DIR      = os.environ.get("PSYCH_GPT_ROIS", os.path.join(_BASE_DIR, "rois"))

TASK_META    = os.path.join(BASE_DIR, "code/task_meta.json")
EVENT_META   = os.path.join(BASE_DIR, "code/event_meta.json")
SCAN_EXCLUDE = os.path.join(BASE_DIR, "code/scan_exclude.json")

# Will be (re)set in main() based on --nosmooth flag
AFNI_SMOOTH_DIR = os.path.join(BASE_DIR, "derivatives/afni-smooth")
FMRIPREP_DIR    = os.path.join(BASE_DIR, "derivatives/fmriprep")

# ── Constants ──────────────────────────────────────────────────────────────────
TR              = 1.5           # seconds
TRIM_TRS        = 6             # discard after stimulus onset
GPT2_LAYER      = 8             # default; overridden by --layer
HRF_OVERSAMPLING = 16
HRF_LENGTH_S    = 32.0          # HRF kernel duration

ROI_NAMES = [
    "vta", "accumbens", "caudate", "putamen", "amygdala",
    "hippocampus", "acc", "mpfc",
    "heschl", "stg", "ifg", "supramarginal", "precentral", "v1",
]

# Colour groups for plotting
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


# ══════════════════════════════════════════════════════════════════════════════
# Helpers: HRF & convolution
# ══════════════════════════════════════════════════════════════════════════════

def spm_hrf(tr: float, oversampling: int = HRF_OVERSAMPLING,
            time_length: float = HRF_LENGTH_S) -> np.ndarray:
    """SPM canonical double-gamma HRF, returned at resolution dt=tr/oversampling."""
    dt = tr / oversampling
    time = np.arange(0, time_length + dt, dt)
    hrf = (gamma_dist.pdf(time, 6, scale=1.0)
           - gamma_dist.pdf(time, 16, scale=1.0) / 6.0)
    hrf /= (hrf.max() + 1e-12)
    return hrf


def convolve_feature_dim(amplitudes: np.ndarray, onsets_sec: np.ndarray,
                          n_trs: int, tr: float) -> np.ndarray:
    """Convolve one feature dimension with the canonical HRF.

    Parameters
    ----------
    amplitudes : (n_words,) — feature values at each word onset
    onsets_sec : (n_words,) — word onset times in seconds
    n_trs      : number of TRs in the full (un-trimmed) scan
    tr         : repetition time in seconds

    Returns
    -------
    regressor : (n_trs,) at TR resolution
    """
    oversampling = HRF_OVERSAMPLING
    dt = tr / oversampling
    n_hires = int(n_trs * tr / dt) + len(spm_hrf(tr, oversampling))

    signal = np.zeros(n_hires)
    for onset, amp in zip(onsets_sec, amplitudes):
        idx = int(round(onset / dt))
        if 0 <= idx < n_hires:
            signal[idx] += amp

    hrf = spm_hrf(tr, oversampling)
    convolved = fftconvolve(signal, hrf)[:n_hires]

    result = convolved[::oversampling][:n_trs]
    return result


def build_feature_matrix(word_features: np.ndarray, word_onsets_sec: np.ndarray,
                          n_trs: int, tr: float) -> np.ndarray:
    """Convolve all feature dimensions with HRF → (n_trs, n_dims)."""
    n_dims = word_features.shape[1]
    feature_matrix = np.zeros((n_trs, n_dims))
    for d in range(n_dims):
        feature_matrix[:, d] = convolve_feature_dim(
            word_features[:, d], word_onsets_sec, n_trs, tr
        )
    return feature_matrix


# ══════════════════════════════════════════════════════════════════════════════
# Step 1: Word timing
# ══════════════════════════════════════════════════════════════════════════════

def load_word_timing(align_csv: str):
    """Load Gentle forced-alignment output.

    Parameters
    ----------
    align_csv : path to the task's align.csv file

    Returns
    -------
    words       : list of str
    word_onsets : np.ndarray of float, onset times in seconds
    """
    df = pd.read_csv(align_csv, header=None, names=["word", "aligned", "start", "end"])
    df = df.dropna(subset=["start"])
    words = df["word"].tolist()
    word_onsets = df["start"].values.astype(float)
    print(f"[timing] {len(words)} aligned words, "
          f"onset range {word_onsets[0]:.1f}–{word_onsets[-1]:.1f} s")
    return words, word_onsets


# ══════════════════════════════════════════════════════════════════════════════
# Step 2: LM embeddings + surprise
# ══════════════════════════════════════════════════════════════════════════════

def compute_gpt2_features(words: list, model_name: str = "gpt2", layer: int = 8):
    """Run a language model; extract hidden states at `layer` and per-word surprise.

    Supports any HuggingFace AutoModel (GPT-2, Pythia, Llama, …).
    For models whose context window is large enough, the full story is processed
    in a single pass. Shorter-context models (GPT-2: 1024 tokens) fall back to
    overlapping chunks.

    Parameters
    ----------
    words      : list of str — aligned word list
    model_name : HuggingFace model ID
    layer      : which hidden layer to extract (1-indexed transformer block;
                 0 = token embedding)

    Returns
    -------
    word_features : (n_words, hidden_dim) float32 ndarray
    word_surprise : (n_words,) float32 ndarray — cross-entropy (nats),
                    or zeros if model has no causal LM head
    """
    print(f"[model] Loading tokenizer: {model_name} …")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[model] Loading base model (output_hidden_states=True) …")
    model = AutoModel.from_pretrained(model_name, output_hidden_states=True)
    model.eval()

    # Try to load LM head for surprise computation (causal LMs only)
    lm_model = None
    try:
        lm_model = AutoModelForCausalLM.from_pretrained(model_name)
        lm_model.eval()
        print(f"[model] LM head loaded → surprise will be computed")
    except Exception as e:
        print(f"[model] No causal LM head for {model_name} → surprise skipped ({e})")

    hidden_dim = model.config.hidden_size

    # Determine the model's usable context window (cap absurdly large values)
    model_max_length = getattr(tokenizer, 'model_max_length', 1024)
    if model_max_length > 131072:
        model_max_length = 131072
    print(f"[model] hidden_dim={hidden_dim}, context_window={model_max_length}")

    n_words = len(words)
    word_features = np.zeros((n_words, hidden_dim), dtype=np.float32)
    word_surprise = np.zeros(n_words, dtype=np.float32)

    # ── Decide: single pass or chunked ────────────────────────────────────────
    full_text = " ".join(words)
    enc_probe = tokenizer(full_text, add_special_tokens=False)
    n_tokens_total = len(enc_probe["input_ids"])
    print(f"[model] Story: {n_words} words → {n_tokens_total} tokens "
          f"(model max: {model_max_length})")

    if n_tokens_total <= model_max_length:
        # Single-pass: process entire story at once
        CHUNK_WORDS   = n_words
        CONTEXT_WORDS = 0
        print(f"[model] → single-pass processing")
    else:
        # Chunked: overlap of CONTEXT_WORDS for left-context continuity
        CHUNK_WORDS   = 900
        CONTEXT_WORDS = 50
        print(f"[model] → chunked processing "
              f"(chunk={CHUNK_WORDS} words, overlap={CONTEXT_WORDS})")

    # ── Process chunks ─────────────────────────────────────────────────────────
    chunk_start = 0
    while chunk_start < n_words:
        chunk_end  = min(chunk_start + CHUNK_WORDS, n_words)
        ctx_start  = max(0, chunk_start - CONTEXT_WORDS)
        ctx_words  = words[ctx_start:chunk_end]
        chunk_text = " ".join(ctx_words)
        ctx_offset = chunk_start - ctx_start   # #context words prepended

        enc_probe2 = tokenizer(chunk_text, add_special_tokens=False)
        n_tokens = len(enc_probe2["input_ids"])
        print(f"[model] Chunk words {chunk_start}–{chunk_end-1} "
              f"(+{ctx_offset} ctx) → {n_tokens} tokens")

        encoding       = tokenizer(chunk_text, return_tensors="pt",
                                   truncation=True, max_length=model_max_length)
        word_ids_local = encoding.word_ids()

        with torch.no_grad():
            out_h  = model(**encoding)
            out_lm = lm_model(**encoding) if lm_model is not None else None

        # hidden_states[0] = embeddings; [1..n] = transformer blocks
        n_hidden  = len(out_h.hidden_states)
        layer_idx = min(layer, n_hidden - 1)
        if layer_idx != layer:
            print(f"[model] WARNING: requested layer {layer} but model only has "
                  f"{n_hidden - 1} layers; clamped to {layer_idx}")
        hidden_layer = out_h.hidden_states[layer_idx].squeeze(0)  # (n_tok, H)

        # Surprise (shift: token i predicted by context 0..i-1)
        token_surp = None
        if out_lm is not None:
            logits     = out_lm.logits.squeeze(0)
            input_ids  = encoding["input_ids"].squeeze(0)
            log_probs  = F.log_softmax(logits[:-1], dim=-1)
            target_ids = input_ids[1:]
            token_surp = -log_probs[range(len(target_ids)), target_ids].numpy()

        # Accumulate feature/surprise by word index
        f_acc = {}
        s_acc = {}
        for tok_idx, local_wid in enumerate(word_ids_local):
            if local_wid is None:
                continue
            f_acc.setdefault(local_wid, []).append(hidden_layer[tok_idx].numpy())
            if token_surp is not None and tok_idx > 0 and (tok_idx - 1) < len(token_surp):
                s_acc.setdefault(local_wid, []).append(float(token_surp[tok_idx - 1]))

        for local_wid, vecs in f_acc.items():
            chunk_rel  = local_wid - ctx_offset
            global_idx = chunk_start + chunk_rel
            if 0 <= global_idx < n_words:
                word_features[global_idx] = np.mean(vecs, axis=0)

        for local_wid, vals in s_acc.items():
            chunk_rel  = local_wid - ctx_offset
            global_idx = chunk_start + chunk_rel
            if 0 <= global_idx < n_words:
                word_surprise[global_idx] = float(np.mean(vals))

        chunk_start = chunk_end

    print(f"[model] word_features shape: {word_features.shape}")
    if lm_model is not None:
        print(f"[model] surprise range: "
              f"{word_surprise.min():.2f}–{word_surprise.max():.2f} nats")

    return word_features, word_surprise


# ══════════════════════════════════════════════════════════════════════════════
# Step 3: Feature matrix (HRF-convolved, TR-resampled)
# ══════════════════════════════════════════════════════════════════════════════

def build_encoding_features(word_features: np.ndarray,
                             word_surprise: np.ndarray,
                             word_onsets_sec: np.ndarray,
                             n_trs: int, onset_trs: int):
    """Build HRF-convolved feature matrices, trimmed to match BOLD.

    Returns
    -------
    X_enc      : (n_trimmed, hidden_dim)  — LM features
    X_surprise : (n_trimmed, 1)           — surprise regressor
    trim_start : int                      — first TR kept
    """
    trim_start = onset_trs + TRIM_TRS
    n_dims = word_features.shape[1]

    print(f"[features] Convolving {n_dims} dims with HRF (n_trs={n_trs}) …")
    X_enc = build_feature_matrix(word_features, word_onsets_sec, n_trs, TR)
    X_enc = X_enc[trim_start:]

    X_surp = convolve_feature_dim(word_surprise, word_onsets_sec, n_trs, TR)
    X_surp = X_surp[trim_start:, np.newaxis]

    print(f"[features] X_enc shape after trim: {X_enc.shape}")
    return X_enc, X_surp, trim_start


# ══════════════════════════════════════════════════════════════════════════════
# Step 4: BOLD / ROI loading
# ══════════════════════════════════════════════════════════════════════════════

def load_roi_masks():
    """Load all 11 ROI masks as nibabel images (kept in native MNI 2mm space)."""
    masks = {}
    for roi in ROI_NAMES:
        fn = os.path.join(ROI_DIR,
                          f"roi-{roi}_space-MNI152NLin2009cAsym_res-2mm_mask.nii.gz")
        if not os.path.exists(fn):
            print(f"[WARNING] ROI mask not found: {fn}")
            continue
        masks[roi] = nib.load(fn)
    print(f"[rois] Loaded {len(masks)} ROI masks: {list(masks.keys())}")
    return masks


def get_bold_paths(subject: str, scan_exclude: dict, task: str, afni_dir: str):
    """Return list of (run_label, path) for valid runs of a subject for a given task.

    Handles two file-naming conventions found in afni-smooth:
    - Multi-run:  sub-XXX_task-TASK_run-N_space-..._desc-clean_bold.nii.gz
    - Single-run: sub-XXX_task-TASK_space-..._desc-clean_bold.nii.gz

    Searches up to run-4; stops collecting after the first missing run number.
    """
    exclude_set = set()
    if subject in scan_exclude.get(task, {}):
        exclude_set.update(scan_exclude[task][subject])

    func_dir = os.path.join(afni_dir, subject, "func")
    suffix   = "_space-MNI152NLin2009cAsym_res-native_desc-clean_bold.nii.gz"

    valid_runs = []

    # ── Try run-numbered files first (run-1 … run-4) ──────────────────────────
    found_numbered = False
    for run_num in range(1, 5):
        run_label = f"{subject}_task-{task}_run-{run_num}"
        fn = os.path.join(func_dir, run_label + suffix)
        if os.path.exists(fn):
            found_numbered = True
            if run_label not in exclude_set:
                valid_runs.append((run_label, fn))
        elif found_numbered:
            break  # stop once we've seen at least one and hit a gap

    # ── Fallback: no run-number in filename ────────────────────────────────────
    if not found_numbered:
        run_label = f"{subject}_task-{task}"
        fn = os.path.join(func_dir, run_label + suffix)
        if os.path.exists(fn):
            if run_label not in exclude_set:
                valid_runs.append((run_label, fn))

    return valid_runs


def resample_roi_to_bold(roi_img: nib.Nifti1Image,
                          bold_img: nib.Nifti1Image) -> np.ndarray:
    """Map ROI mask onto BOLD voxel grid by coordinate lookup.

    Works correctly even for very small ROIs (e.g. VTA with 12 voxels)
    where nibabel's resample_from_to with order=0 may miss all voxels
    due to resolution mismatch (2mm ROI → 3×3×4mm BOLD).
    """
    roi_data = roi_img.get_fdata(dtype=np.float32).astype(bool)
    roi_ijk  = np.argwhere(roi_data)

    if len(roi_ijk) == 0:
        return np.zeros(bold_img.shape[:3], dtype=bool)

    roi_mm     = apply_affine(roi_img.affine, roi_ijk.astype(float))
    bold_inv   = np.linalg.inv(bold_img.affine)
    bold_ijk_f = apply_affine(bold_inv, roi_mm)
    bold_ijk_r = np.round(bold_ijk_f).astype(int)

    shape  = bold_img.shape[:3]
    in_fov = (
        (bold_ijk_r[:, 0] >= 0) & (bold_ijk_r[:, 0] < shape[0]) &
        (bold_ijk_r[:, 1] >= 0) & (bold_ijk_r[:, 1] < shape[1]) &
        (bold_ijk_r[:, 2] >= 0) & (bold_ijk_r[:, 2] < shape[2])
    )
    bold_ijk_r = bold_ijk_r[in_fov]

    mask = np.zeros(shape, dtype=bool)
    if len(bold_ijk_r) > 0:
        mask[bold_ijk_r[:, 0], bold_ijk_r[:, 1], bold_ijk_r[:, 2]] = True
    return mask


def extract_roi_timeseries(bold_img: nib.Nifti1Image,
                            roi_masks: dict,
                            resampled_masks: dict | None = None):
    """Extract mean ROI timeseries from BOLD image."""
    if resampled_masks is None:
        resampled_masks = {}

    bold_data = bold_img.get_fdata(dtype=np.float32)
    ts_dict   = {}

    for roi_name, roi_img in roi_masks.items():
        if roi_name not in resampled_masks:
            mask = resample_roi_to_bold(roi_img, bold_img)
            resampled_masks[roi_name] = mask
            if mask.sum() == 0:
                print(f"[WARNING] Empty mask after resampling: {roi_name}")

        mask  = resampled_masks[roi_name]
        n_vox = mask.sum()
        if n_vox == 0:
            ts_dict[roi_name] = np.zeros(bold_data.shape[-1])
        else:
            ts_dict[roi_name] = bold_data[mask].mean(axis=0)

    return ts_dict, resampled_masks


# ══════════════════════════════════════════════════════════════════════════════
# Confound regression (motion derivatives + aCompCor + spikes)
# ══════════════════════════════════════════════════════════════════════════════

# Columns present in the fMRIPrep confound TSV but NOT already regressed by
# the AFNI pipeline (which used only basic trans/rot + cosines + aCompCor).
# Strategies are ADDITIVE to what desc-clean already has.
_MOTION_DERIV = [
    "trans_x_derivative1", "trans_y_derivative1", "trans_z_derivative1",
    "rot_x_derivative1",   "rot_y_derivative1",   "rot_z_derivative1",
]
_MOTION_24_EXTRA = _MOTION_DERIV + [
    "trans_x_power2",               "trans_y_power2",               "trans_z_power2",
    "rot_x_power2",                 "rot_y_power2",                 "rot_z_power2",
    "trans_x_derivative1_power2",   "trans_y_derivative1_power2",   "trans_z_derivative1_power2",
    "rot_x_derivative1_power2",     "rot_y_derivative1_power2",     "rot_z_derivative1_power2",
]
_ACOMPCOR5 = [f"a_comp_cor_{i:02d}" for i in range(5)]   # top-5 from fMRIPrep

CONFOUND_STRATEGIES: dict[str, list | None] = {
    # None  → no extra regression (trust AFNI desc-clean)
    "none":         [],
    # 6 motion derivatives (most important addition: captures spin-history artefacts)
    "motion_deriv": _MOTION_DERIV,
    # Full Friston-24 extension: derivatives + squared + squared-derivatives (18 extra)
    "motion24":     _MOTION_24_EXTRA,
    # Top-5 aCompCor (WM+CSF combined) from fMRIPrep — reinforces AFNI cleaning
    "acompcor5":    _ACOMPCOR5,
    # motion derivatives + spike regressors (motion_outlier*)
    "spike":        _MOTION_DERIV,   # spike columns appended dynamically in load_confounds
    # Everything: Friston-24 extra + aCompCor5 + spikes
    "full":         _MOTION_24_EXTRA + _ACOMPCOR5,
}


def get_confound_path(bold_fn: str) -> str | None:
    """Map an AFNI BOLD path to the corresponding fMRIPrep confound TSV.

    bold_fn:  .../afni-smooth/sub-XXX/func/sub-XXX_task-pieman[_run-N]_space-..._desc-clean_bold.nii.gz
    returns:  .../fmriprep/sub-XXX/func/sub-XXX_task-pieman[_run-N]_desc-confounds_regressors.tsv
    """
    import re
    sub   = os.path.basename(os.path.dirname(os.path.dirname(bold_fn)))
    fname = os.path.basename(bold_fn)
    m = re.match(r"(sub-\w+_task-\w+(?:_run-\d+)?)_", fname)
    if not m:
        return None
    prefix   = m.group(1)
    conf_fn  = f"{prefix}_desc-confounds_regressors.tsv"
    return os.path.join(FMRIPREP_DIR, sub, "func", conf_fn)


def load_confounds(bold_fn: str, strategy: str) -> np.ndarray | None:
    """Load and prepare a confound matrix for one run.

    Returns (n_trs, n_confounds) float32 array, or None if strategy='none'.
    NaN values in derivative columns at t=0 are replaced with 0.
    Only columns present in the TSV are included (graceful handling of
    missing motion_outlier columns when there are no high-motion frames).
    """
    if strategy == "none":
        return None

    path = get_confound_path(bold_fn)
    if path is None or not os.path.exists(path):
        print(f"[confounds] WARNING: confound TSV not found: {path}")
        return None

    df = pd.read_csv(path, sep="\t")

    base_cols = list(CONFOUND_STRATEGIES.get(strategy, []))

    # Spike regressors: include for 'spike' and 'full' strategies
    if strategy in ("spike", "full"):
        spike_cols = [c for c in df.columns if c.startswith("motion_outlier")]
        base_cols  = base_cols + spike_cols

    # Keep only columns that actually exist in this subject's TSV
    avail_cols = [c for c in base_cols if c in df.columns]
    missing    = [c for c in base_cols if c not in df.columns]
    if missing:
        print(f"[confounds] Note: {len(missing)} columns absent in TSV (likely no outliers)")

    if not avail_cols:
        return None

    C = df[avail_cols].values.astype(np.float32)
    # Replace NaN (derivative row 0) with 0 — standard practice
    C = np.where(np.isfinite(C), C, 0.0)
    return C


def regress_confounds(ts: np.ndarray, C: np.ndarray) -> np.ndarray:
    """OLS residualisation: ts ~ intercept + C → return residuals.

    Parameters
    ----------
    ts : (n_trs,)         — ROI mean timeseries (full, un-trimmed)
    C  : (n_trs, k)       — confound matrix

    Returns
    -------
    residuals : (n_trs,)  — ts with confound subspace projected out
    """
    n = len(ts)
    C_int = np.column_stack([np.ones(n, dtype=np.float32), C])
    beta, _, _, _ = np.linalg.lstsq(C_int, ts, rcond=None)
    return ts - C_int @ beta


def zscore(x: np.ndarray) -> np.ndarray:
    std = x.std()
    if std < 1e-10:
        return np.zeros_like(x)
    return (x - x.mean()) / std


# ══════════════════════════════════════════════════════════════════════════════
# Step 5: Ridge regression + brain score
# ══════════════════════════════════════════════════════════════════════════════

def ridge_brain_score(X: np.ndarray, y: np.ndarray,
                      n_splits: int = 5) -> float:
    """5-fold cross-validated RidgeCV → Pearson r between predicted and actual."""
    kf     = KFold(n_splits=n_splits, shuffle=False)
    pred   = np.zeros_like(y)
    alphas = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
    scaler = StandardScaler()
    y_z    = zscore(y)

    for train_idx, test_idx in kf.split(X):
        X_train = scaler.fit_transform(X[train_idx])
        X_test  = scaler.transform(X[test_idx])
        y_train = zscore(y[train_idx])
        ridge   = RidgeCV(alphas=alphas, fit_intercept=True)
        ridge.fit(X_train, y_train)
        pred[test_idx] = ridge.predict(X_test)

    r, _ = pearsonr(y_z, pred)
    return float(r)


# ══════════════════════════════════════════════════════════════════════════════
# Step 6: Surprise analysis
# ══════════════════════════════════════════════════════════════════════════════

def surprise_brain_scores(X_surprise: np.ndarray,
                           roi_timeseries: dict[str, list],
                           n_splits: int = 5) -> dict:
    """Compute brain scores for surprise regressor alone, per ROI."""
    scores = {}
    for roi_name in ROI_NAMES:
        if roi_name not in roi_timeseries:
            continue
        per_subject = roi_timeseries[roi_name]
        roi_scores  = []
        for y in per_subject:
            n = min(len(X_surprise), len(y))
            r = ridge_brain_score(X_surprise[:n], y[:n], n_splits=n_splits)
            roi_scores.append(r)
        scores[roi_name] = {
            "mean_r":    float(np.mean(roi_scores)),
            "se_r":      float(np.std(roi_scores) / np.sqrt(len(roi_scores))),
            "scores":    [float(s) for s in roi_scores],
        }
    return scores


# ══════════════════════════════════════════════════════════════════════════════
# Step 7: Visualisation
# ══════════════════════════════════════════════════════════════════════════════

def plot_brain_scores(results: dict, surprise_results: dict | None,
                      out_path: str, model_label: str = "GPT-2 Layer 8",
                      task: str = "pieman"):
    """Bar chart: Brain Score (mean Pearson r ± SE) per ROI."""
    roi_order = [r for g in ["dopaminergic", "language", "control"]
                 for r in ROI_GROUPS[g] if r in results]

    means  = [results[r]["mean_r"] for r in roi_order]
    sems   = [results[r]["se_r"]   for r in roi_order]
    colors = []
    for r in roi_order:
        for grp, rois in ROI_GROUPS.items():
            if r in rois:
                colors.append(GROUP_COLORS[grp])
                break

    fig, axes = plt.subplots(1, 2 if surprise_results else 1,
                             figsize=(14 if surprise_results else 8, 5))
    if not surprise_results:
        axes = [axes]

    ax = axes[0]
    x  = np.arange(len(roi_order))
    ax.bar(x, means, color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.errorbar(x, means, yerr=sems, fmt="none", color="black", capsize=3, linewidth=1.2)
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([r.upper() for r in roi_order], rotation=40, ha="right", fontsize=9)
    ax.set_ylabel("Brain Score (Pearson r)", fontsize=11)
    ax.set_title(f"{model_label} Encoding Model\n({task}, 5-fold CV RidgeCV)", fontsize=11)

    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=GROUP_COLORS[g], label=g.capitalize())
                       for g in ["dopaminergic", "language", "control"]]
    ax.legend(handles=legend_elements, fontsize=8, loc="upper right")

    if surprise_results:
        ax2      = axes[1]
        s_rois   = [r for r in roi_order if r in surprise_results]
        s_means  = [surprise_results[r]["mean_r"] for r in s_rois]
        s_sems   = [surprise_results[r]["se_r"]   for r in s_rois]
        s_colors = [colors[roi_order.index(r)] for r in s_rois]
        x2       = np.arange(len(s_rois))
        ax2.bar(x2, s_means, color=s_colors, alpha=0.85, edgecolor="white", linewidth=0.5)
        ax2.errorbar(x2, s_means, yerr=s_sems, fmt="none", color="black",
                     capsize=3, linewidth=1.2)
        ax2.axhline(0, color="grey", linewidth=0.8, linestyle="--")
        ax2.set_xticks(x2)
        ax2.set_xticklabels([r.upper() for r in s_rois], rotation=40, ha="right", fontsize=9)
        ax2.set_ylabel("Brain Score (Pearson r)", fontsize=11)
        ax2.set_title(f"Surprise Regressor (cross-entropy)\n({task}, 5-fold CV RidgeCV)",
                      fontsize=11)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"[plot] Saved → {out_path}")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Step 8: Group statistics
# ══════════════════════════════════════════════════════════════════════════════

def glm_intercept_test(y: np.ndarray, covariate: np.ndarray):
    """OLS: y ~ 1 + covariate.  Tests intercept β₀ against 0."""
    n    = len(y)
    X    = np.column_stack([np.ones(n), covariate])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid    = y - X @ beta
    s2       = (resid @ resid) / (n - 2)
    cov_beta = s2 * np.linalg.inv(X.T @ X)
    se0      = np.sqrt(cov_beta[0, 0])
    t0       = beta[0] / se0
    p0       = 2 * t_dist.sf(abs(t0), df=n - 2)
    return float(beta[0]), float(se0), float(t0), float(p0), float(beta[1])


def group_stats(results: dict, roi_n_runs: dict) -> dict:
    """GLM-based intercept test (y ~ 1 + n_runs) and pairwise comparisons."""
    stats = {}

    for roi in ROI_NAMES:
        if roi not in results:
            continue
        scores      = np.array(results[roi]["scores"])
        n_runs_arr  = np.array(roi_n_runs[roi])
        if len(np.unique(n_runs_arr)) == 1:
            from scipy.stats import ttest_1samp
            t, p = ttest_1samp(scores, popmean=0)
            b0   = float(np.mean(scores))
            se0  = float(np.std(scores) / np.sqrt(len(scores)))
            b1   = 0.0
        else:
            b0, se0, t, p, b1 = glm_intercept_test(scores, n_runs_arr)
        stats[roi] = {"beta0": b0, "se0": se0, "t": float(t), "p": float(p),
                      "beta1_n_runs": b1, "n": len(scores)}

    from scipy.stats import ttest_rel
    for r1, r2 in [("accumbens", "ifg"), ("accumbens", "putamen"),
                   ("vta", "stg"), ("stg", "precentral")]:
        if r1 not in results or r2 not in results:
            continue
        s1 = np.array(results[r1]["scores"])
        s2 = np.array(results[r2]["scores"])
        n  = min(len(s1), len(s2))
        t, p = ttest_rel(s1[:n], s2[:n])
        stats[f"{r1}_vs_{r2}"] = {"t": float(t), "p": float(p), "n": n}

    return stats


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def _detect_n_scan_trs(subjects: list, scan_exclude: dict, task: str,
                        afni_dir: str) -> int:
    """Read n_trs from the first available BOLD file for this task."""
    for subject in subjects:
        runs = get_bold_paths(subject, scan_exclude, task, afni_dir)
        if runs:
            _, fn = runs[0]
            n = nib.load(fn).shape[3]
            print(f"[meta] n_scan_trs={n} (detected from {os.path.basename(fn)})")
            return n
    print("[meta] WARNING: could not detect n_scan_trs, falling back to 300")
    return 300


def main():
    parser = argparse.ArgumentParser(description="LM encoding model brain scores per ROI")
    parser.add_argument("--task", type=str, default="pieman",
                        help="Task/story name (default: pieman)")
    parser.add_argument("--pilot", type=str, default=None,
                        help="Run only for this subject (e.g. sub-002)")
    parser.add_argument("--no-plot", action="store_true", help="Skip visualisation")
    parser.add_argument("--single-run-only", action="store_true",
                        help="Exclude subjects with >1 valid run")
    parser.add_argument("--layer", type=int, default=8,
                        help="Hidden layer to extract (1-indexed; default: 8)")
    parser.add_argument("--model", type=str, default="gpt2",
                        help="HuggingFace model ID (default: gpt2)")
    parser.add_argument("--nosmooth", action="store_true",
                        help="Use afni-nosmooth instead of afni-smooth BOLD data")
    parser.add_argument("--confounds", type=str, default="none",
                        choices=list(CONFOUND_STRATEGIES.keys()),
                        help="Additional confound strategy applied ON TOP of desc-clean "
                             "(AFNI already removed basic motion+aCompCor). "
                             "none=trust AFNI, motion_deriv=+6 derivatives, "
                             "motion24=+18 Friston params, acompcor5=+top5 fMRIPrep aCompCor, "
                             "spike=motion_deriv+outlier-TRs, full=motion24+acompcor5+spikes "
                             "(default: none)")
    args = parser.parse_args()

    task = args.task

    # ── Resolve AFNI derivative directory ──────────────────────────────────────
    afni_dir = os.path.join(
        BASE_DIR,
        "derivatives/afni-nosmooth" if args.nosmooth else "derivatives/afni-smooth"
    )
    print(f"[paths] Task: {task}  BOLD dir: {afni_dir}")
    print(f"[confounds] Strategy: {args.confounds}"
          + (" (AFNI cleaning already applied; adding: "
             + ", ".join(CONFOUND_STRATEGIES[args.confounds][:3])
             + ("…" if len(CONFOUND_STRATEGIES[args.confounds]) > 3 else "")
             + ")"
             if CONFOUND_STRATEGIES[args.confounds] else
             " (trusting desc-clean AFNI output)"))

    os.makedirs(ANALYSIS_DIR, exist_ok=True)

    # ── Load metadata ──────────────────────────────────────────────────────────
    with open(TASK_META) as f:
        task_meta = json.load(f)
    with open(EVENT_META) as f:
        event_meta = json.load(f)
    with open(SCAN_EXCLUDE) as f:
        scan_exclude = json.load(f)

    if task not in event_meta:
        sys.exit(f"[ERROR] Task '{task}' not found in event_meta.json")
    if task not in task_meta:
        sys.exit(f"[ERROR] Task '{task}' not found in task_meta.json")

    # event_meta is nested: event_meta[task][task] for single-story tasks
    # Compound tasks (e.g. slumlordreach) have sub-keys instead → merge span
    task_events = event_meta[task]
    if task in task_events:
        ev = task_events[task]
    else:
        all_ev    = list(task_events.values())
        min_onset = min(e["onset"]                 for e in all_ev)
        max_end   = max(e["onset"] + e["duration"] for e in all_ev)
        ev        = {"onset": min_onset, "duration": max_end - min_onset}
        print(f"[meta] Compound task: merged sub-stories "
              f"{list(task_events.keys())} → onset={min_onset}, "
              f"duration={max_end - min_onset}")
    onset_trs     = ev["onset"]
    duration_trs  = ev["duration"]
    trim_start    = onset_trs + TRIM_TRS

    # ── Determine subjects ─────────────────────────────────────────────────────
    all_subjects = sorted(task_meta[task].keys())
    subjects     = [args.pilot] if args.pilot else all_subjects
    if args.pilot:
        print(f"[pilot] Running for {args.pilot} only")
    print(f"[subjects] {len(subjects)} subjects in task_meta for {task}")

    # ── Detect n_scan_trs dynamically from BOLD header ─────────────────────────
    n_scan_trs = _detect_n_scan_trs(subjects, scan_exclude, task, afni_dir)

    print(f"[meta] onset={onset_trs} TRs, duration={duration_trs} TRs, "
          f"trim_start={trim_start}, using {duration_trs - TRIM_TRS} TRs "
          f"= {(duration_trs - TRIM_TRS) * TR:.1f} s")

    # ── Word timing & LM features ──────────────────────────────────────────────
    align_csv = os.path.join(BASE_DIR, "stimuli", "gentle", task, "align.csv")
    if not os.path.exists(align_csv):
        sys.exit(f"[ERROR] align.csv not found: {align_csv}")

    words, word_onsets_sec = load_word_timing(align_csv)
    word_features, word_surprise = compute_gpt2_features(
        words, model_name=args.model, layer=args.layer
    )

    # Align lengths
    n_align         = min(len(word_features), len(word_onsets_sec))
    word_features   = word_features[:n_align]
    word_surprise   = word_surprise[:n_align]
    word_onsets_sec = word_onsets_sec[:n_align]

    # ── Build HRF-convolved feature matrices ───────────────────────────────────
    X_enc, X_surprise, _ = build_encoding_features(
        word_features, word_surprise, word_onsets_sec,
        n_trs=n_scan_trs, onset_trs=onset_trs
    )
    n_usable   = duration_trs - TRIM_TRS
    X_enc      = X_enc[:n_usable]
    X_surprise = X_surprise[:n_usable]
    print(f"[features] Final X_enc: {X_enc.shape}, X_surprise: {X_surprise.shape}")

    # ── Load ROI masks ─────────────────────────────────────────────────────────
    roi_masks = load_roi_masks()

    # ── Extract ROI timeseries per subject ─────────────────────────────────────
    roi_timeseries: dict[str, list] = {roi: [] for roi in ROI_NAMES}
    roi_n_runs:     dict[str, list] = {roi: [] for roi in ROI_NAMES}
    subject_list_used = []
    subject_n_runs    = []

    for subject in subjects:
        valid_runs = get_bold_paths(subject, scan_exclude, task, afni_dir)
        if not valid_runs:
            print(f"[skip] {subject}: no valid runs")
            continue
        if args.single_run_only and len(valid_runs) > 1:
            print(f"[skip] {subject}: {len(valid_runs)} runs (--single-run-only)")
            continue

        resampled_masks_cache = {}
        run_ts: dict[str, list] = {roi: [] for roi in ROI_NAMES}

        for run_label, bold_fn in valid_runs:
            bold_img = nib.load(bold_fn)
            ts_dict, resampled_masks_cache = extract_roi_timeseries(
                bold_img, roi_masks, resampled_masks_cache
            )
            # Load confounds for this run (None if strategy='none')
            confound_mat = load_confounds(bold_fn, args.confounds)

            for roi_name, ts in ts_dict.items():
                # Confound regression on full timeseries before trimming
                if confound_mat is not None:
                    n_conf = min(len(ts), len(confound_mat))
                    ts_clean = regress_confounds(ts[:n_conf],
                                                confound_mat[:n_conf])
                    # Preserve length (pad if conf matrix was shorter)
                    if n_conf < len(ts):
                        ts_clean = np.concatenate(
                            [ts_clean, ts[n_conf:]])
                else:
                    ts_clean = ts
                ts_trim = zscore(ts_clean[trim_start:trim_start + n_usable])
                if len(ts_trim) < n_usable:
                    print(f"[WARNING] {run_label} {roi_name}: "
                          f"only {len(ts_trim)} TRs, padding")
                    ts_trim = np.pad(ts_trim, (0, n_usable - len(ts_trim)))
                run_ts[roi_name].append(ts_trim)

        for roi_name in ROI_NAMES:
            if not run_ts[roi_name]:
                continue
            avg_ts = np.mean(run_ts[roi_name], axis=0)
            roi_timeseries[roi_name].append(avg_ts)
            roi_n_runs[roi_name].append(len(valid_runs))

        subject_list_used.append(subject)
        subject_n_runs.append(len(valid_runs))
        print(f"[bold] {subject}: {len(valid_runs)} valid run(s) → averaged")

    n_subjects = len(subject_list_used)
    print(f"\n[summary] {n_subjects} subjects with valid BOLD data")

    # ── Brain scores (encoding model) ──────────────────────────────────────────
    print("\n[encoding] Computing brain scores (5-fold CV RidgeCV) …")
    results = {}
    for roi_name in ROI_NAMES:
        ts_list = roi_timeseries[roi_name]
        if not ts_list:
            print(f"[encoding] Skipping {roi_name}: no data")
            continue
        scores = []
        for y in ts_list:
            n = min(len(X_enc), len(y))
            r = ridge_brain_score(X_enc[:n], y[:n])
            scores.append(r)
        mean_r = float(np.mean(scores))
        se_r   = float(np.std(scores) / np.sqrt(len(scores)))
        results[roi_name] = {
            "mean_r":     mean_r,
            "se_r":       se_r,
            "scores":     [float(s) for s in scores],
            "n_subjects": len(scores),
        }
        print(f"  {roi_name:>14s}: r = {mean_r:+.3f} ± {se_r:.3f}  (n={len(scores)})")

    # ── Surprise analysis ──────────────────────────────────────────────────────
    print("\n[surprise] Computing surprise brain scores …")
    surprise_results = surprise_brain_scores(X_surprise, roi_timeseries)
    for roi_name, s in surprise_results.items():
        print(f"  {roi_name:>14s}: r = {s['mean_r']:+.3f} ± {s['se_r']:.3f}")

    # ── Group statistics ───────────────────────────────────────────────────────
    stats = group_stats(results, roi_n_runs)
    print("\n[stats] GLM intercept test (H0: β₀=0, controlling for n_runs):")
    for roi in ROI_NAMES:
        if roi in stats:
            s = stats[roi]
            print(f"  {roi:>14s}: β₀={s['beta0']:+.3f}, t={s['t']:+.2f}, "
                  f"p={s['p']:.4f}, n={s['n']}")

    # ── Sanity checks ──────────────────────────────────────────────────────────
    print("\n[sanity] Checks:")
    if "stg" in results and "precentral" in results:
        stg_r = results["stg"]["mean_r"]
        pre_r = results["precentral"]["mean_r"]
        check = "PASS" if stg_r > pre_r else "FAIL"
        print(f"  [{check}] STG ({stg_r:.3f}) > Precentral ({pre_r:.3f})")
    if "vta" in stats:
        check = "PASS" if stats["vta"]["p"] < 0.05 else "n.s."
        print(f"  [VTA p={stats['vta']['p']:.4f}] VTA brain score {check} from zero")

    # ── Build output suffix ────────────────────────────────────────────────────
    model_safe = args.model.replace("/", "_")
    suffix     = f"_model-{model_safe}_layer-{args.layer}"
    if args.nosmooth:
        suffix += "_nosmooth"
    if args.confounds != "none":
        suffix += f"_conf-{args.confounds}"
    if args.single_run_only:
        suffix += "_singlerun"

    # ── Save JSON output ───────────────────────────────────────────────────────
    output = {
        "task":              task,
        "model":             args.model,
        "layer":             args.layer,
        "nosmooth":          args.nosmooth,
        "confounds":         args.confounds,
        "n_subjects":        n_subjects,
        "subjects":          subject_list_used,
        "n_runs_by_subject": dict(zip(subject_list_used, subject_n_runs)),
        "trim_trs":          TRIM_TRS,
        "onset_trs":         onset_trs,
        "n_usable_trs":      n_usable,
        "roi_brainscores":   results,
        "roi_surprise_scores": surprise_results,
        "group_stats":       stats,
    }
    json_path = os.path.join(ANALYSIS_DIR, f"{task}_roi_brainscores{suffix}.json")
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n[output] JSON saved → {json_path}")

    # ── Plot ───────────────────────────────────────────────────────────────────
    if not args.no_plot:
        model_label = f"{args.model} Layer {args.layer}"
        if args.nosmooth:
            model_label += " (no-smooth)"
        png_path = os.path.join(ANALYSIS_DIR,
                                f"{task}_roi_brainscores{suffix}.png")
        plot_brain_scores(results, surprise_results, png_path,
                          model_label=model_label, task=task)

    print("\n[done]")


if __name__ == "__main__":
    main()
