"""
Encoding Model: AAL3-Atlas Brain Score Comparison
==================================================

Vergleicht Encoder-Modelle (E5-large, XLM-R-large) vs. GPT-2 Layer 8
über alle 116 AAL3-Regionen.

Task: configurable via --task (default: pieman)
Features: LM hidden states, convolved with SPM HRF
Metric: Pearson r (5-fold cross-validated ridge regression)
Output: analysis/{task}_aal3_brainscores_{model}.json + .png

Usage:
    python analysis/encoding_model_aal3.py --task pieman --model e5
    python analysis/encoding_model_aal3.py --task pieman --model xlmr
    python analysis/encoding_model_aal3.py --task pieman --model gpt2
    python analysis/encoding_model_aal3.py --task pieman --model all  # alle drei
"""

import argparse
import json
import os
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from nibabel.affines import apply_affine
from scipy.stats import pearsonr, ttest_1samp, gamma
from scipy.signal import fftconvolve
from sklearn.linear_model import RidgeCV, Ridge as SklearnRidge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA as SklearnPCA

# GPU-beschleunigung via cuML (RAPIDS) — fällt auf sklearn zurück wenn nicht verfügbar
try:
    from cuml.linear_model import Ridge as GpuRidge
    from cuml.decomposition import PCA as GpuPCA
    import cupy as cp
    USE_GPU = True
    print("[GPU] cuML verfügbar — Ridge/PCA laufen auf GPU")
except ImportError:
    USE_GPU = False
    GpuRidge = None
    GpuPCA = None

warnings.filterwarnings("ignore", category=FutureWarning)

# Pfade (umgebungsvariable basierend für Portabilität)
_BASE_DIR = os.environ.get("PSYCH_GPT_DATA_ROOT", "/data/PSYCH-GPT/narrative-dataset")
BASE_DIR = os.path.join(_BASE_DIR, "narratives")
ANALYSIS_DIR = os.environ.get("PSYCH_GPT_ANALYSIS", os.path.join(_BASE_DIR, "analysis"))
ROI_DIR = os.environ.get("PSYCH_GPT_ROIS", os.path.join(_BASE_DIR, "rois"))

AAL3_ATLAS = os.path.join(ROI_DIR, "aal3", "aal3_native_resolution.nii.gz")  # Resampled to native BOLD space
AAL3_ATLAS_MNI = os.path.join(ROI_DIR, "aal3", "aal3_combined.nii.gz")  # Original MNI space (backup)
AAL3_LABELS = os.path.join(ROI_DIR, "aal3", "aal3_labels.txt")

TASK_META = os.path.join(BASE_DIR, "code/task_meta.json")
EVENT_META = os.path.join(BASE_DIR, "code/event_meta.json")
SCAN_EXCLUDE = os.path.join(BASE_DIR, "code/scan_exclude.json")

AFNI_SMOOTH_DIR = os.path.join(BASE_DIR, "derivatives/afni-smooth")
AFNI_NOSMOOTH_DIR = os.path.join(BASE_DIR, "derivatives/afni-nosmooth")
FMRIPREP_DIR = os.path.join(BASE_DIR, "derivatives/fmriprep")

EMBEDDINGS_DIR = os.path.join(ANALYSIS_DIR, "embeddings")
OUTPUT_DIR = ANALYSIS_DIR  # overridable via --output-dir

# Konstanten
TR = 1.5
TRIM_TRS = 6
HRF_OVERSAMPLING = 16
HRF_LENGTH_S = 32.0

# MODEL CONFIGS
MODEL_CONFIGS = {
    "e5": {"name": "Multilingual-E5-large", "dim": 1024},
    "e5mistral": {"name": "E5-Mistral-7B", "dim": 4096},
    "xlmr": {"name": "XLM-R-large", "dim": 1024},
    "gpt2": {"name": "GPT-2-XL-L8", "dim": 1600},
    "pythia": {"name": "EleutherAI_pythia-1.4b", "dim": 2048},
    "pythia_word": {"name": "EleutherAI_pythia-1.4b_wordlevel", "dim": 2048},
}


# ══════════════════════════════════════════════════════════════════════════════
# HRF & Convolution Helpers
# ══════════════════════════════════════════════════════════════════════════════

def spm_hrf(tr: float, oversampling: int = HRF_OVERSAMPLING,
            time_length: float = HRF_LENGTH_S) -> np.ndarray:
    """SPM canonical double-gamma HRF."""
    from scipy.stats import gamma
    dt = tr / oversampling
    time = np.arange(0, time_length + dt, dt)
    hrf = (gamma.pdf(time, 6, scale=1.0)
           - gamma.pdf(time, 16, scale=1.0) / 6.0)
    hrf /= (hrf.max() + 1e-12)
    return hrf


def convolve_feature_dim(amplitudes: np.ndarray, onsets_sec: np.ndarray,
                          n_trs: int, tr: float) -> np.ndarray:
    """Convolve one feature dimension with HRF."""
    from scipy.stats import gamma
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


def build_feature_matrix(word_features: np.ndarray,
                         utterance_onsets_sec: np.ndarray,
                         n_trs: int, tr: float) -> np.ndarray:
    """Convolve all feature dimensions with HRF → (n_trs, n_dims)."""
    n_dims = word_features.shape[1]
    feature_matrix = np.zeros((n_trs, n_dims))
    for d in range(n_dims):
        feature_matrix[:, d] = convolve_feature_dim(
            word_features[:, d], utterance_onsets_sec, n_trs, tr
        )
    return feature_matrix


# ══════════════════════════════════════════════════════════════════════════════
# AAL3 Atlas Loading
# ══════════════════════════════════════════════════════════════════════════════

def load_aal3_atlas():
    """
    Lade AAL3-Atlas und extrahiere alle 116 ROI-Indizes.

    Returns
    -------
    atlas_img : nibabel Nifti image
    roi_indices : dict {roi_name: index} - ROI Name → Label-Index im Atlas
    """
    print("[AAL3] Loading atlas...")
    atlas_img = nib.load(AAL3_ATLAS)

    # Labels lesen
    roi_names = []
    with open(AAL3_LABELS, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                roi_names.append(line)

    # ROI-Index-Mapping (1-basiert im Atlas, 0-basiert für numpy)
    roi_indices = {name: idx + 1 for idx, name in enumerate(roi_names)}

    print(f"[AAL3] Atlas loaded: {atlas_img.shape}, {len(roi_indices)} ROIs")
    return atlas_img, roi_indices


def extract_roi_timeseries_aal3(bold_img: nib.Nifti1Image,
                                 atlas_img: nib.Nifti1Image,
                                 roi_indices: dict) -> dict:
    """
    Extrahiere mittlere Zeitreihen für alle AAL3-ROIs.

    Verwendet Coordinate-Lookup für robuste Resampling (vermeidet
    Probleme bei kleinen ROIs und Auflösungsunterschieden).
    """
    bold_data = bold_img.get_fdata(dtype=np.float32)
    bold_affine = bold_img.affine
    bold_inv_affine = np.linalg.inv(bold_affine)

    atlas_data = atlas_img.get_fdata(dtype=np.float32).astype(np.int32)
    atlas_affine = atlas_img.affine

    # Alle nicht-Null Voxel im Atlas finden
    roi_voxels = np.argwhere(atlas_data > 0)

    if len(roi_voxels) == 0:
        print("[WARNUNG] AAL3-Atlas hat keine nicht-Null Voxel!")
        return {}

    # Atlas-Voxel zu MNI-Koordinaten
    roi_mm = apply_affine(atlas_affine, roi_voxels.astype(float))

    # MNI-Koordinaten zu BOLD-Voxel-Indizes
    bold_ijk_f = apply_affine(bold_inv_affine, roi_mm)
    bold_ijk_r = np.round(bold_ijk_f).astype(int)

    # Im BOLD-FOV filtern
    shape = bold_data.shape[:3]
    in_fov = (
        (bold_ijk_r[:, 0] >= 0) & (bold_ijk_r[:, 0] < shape[0]) &
        (bold_ijk_r[:, 1] >= 0) & (bold_ijk_r[:, 1] < shape[1]) &
        (bold_ijk_r[:, 2] >= 0) & (bold_ijk_r[:, 2] < shape[2])
    )

    bold_ijk_r = bold_ijk_r[in_fov]
    roi_voxels = roi_voxels[in_fov]
    roi_labels = roi_voxels[:, 0]  # Index im 3D-Array (nicht der ROI-Name!)

    # Zeitreihen pro ROI aggregieren
    roi_timeseries = defaultdict(list)
    n_timepoints = bold_data.shape[-1]

    # Inverse dict für O(1) Lookup statt O(n) linearem Scan
    roi_by_id = {v: k for k, v in roi_indices.items()}

    for idx, (bold_z, bold_y, bold_x) in enumerate(bold_ijk_r):
        label_idx = atlas_data[roi_voxels[idx, 0], roi_voxels[idx, 1], roi_voxels[idx, 2]]
        if label_idx == 0:
            continue
        roi_name = roi_by_id.get(label_idx)
        if roi_name is None:
            continue

        voxel_ts = bold_data[bold_z, bold_y, bold_x, :]
        roi_timeseries[roi_name].append(voxel_ts)

    # Mittel über Voxel jeder ROI
    result = {}
    for roi_name, voxel_ts_list in roi_timeseries.items():
        if len(voxel_ts_list) > 0:
            result[roi_name] = np.mean(np.stack(voxel_ts_list), axis=0)
        else:
            result[roi_name] = np.zeros(n_timepoints)

    print(f"[AAL3] Extrahiert: {len(result)} ROIs mit Voxel im BOLD-FOV")
    return result


# ══════════════════════════════════════════════════════════════════════════════
# BOLD und Confounds
# ══════════════════════════════════════════════════════════════════════════════

def get_bold_paths(subject: str, scan_exclude: dict, task: str, afni_dir: str):
    """Return list of (run_label, path) für valide Runs."""
    exclude_set = set()
    if subject in scan_exclude.get(task, {}):
        exclude_set.update(scan_exclude[task][subject])

    func_dir = os.path.join(afni_dir, subject, "func")
    suffix = "_space-MNI152NLin2009cAsym_res-native_desc-clean_bold.nii.gz"

    valid_runs = []
    found_numbered = False

    for run_num in range(1, 5):
        run_label = f"{subject}_task-{task}_run-{run_num}"
        fn = os.path.join(func_dir, run_label + suffix)
        if os.path.exists(fn):
            found_numbered = True
            if run_label not in exclude_set:
                valid_runs.append((run_label, fn))
        elif found_numbered:
            break

    if not found_numbered:
        run_label = f"{subject}_task-{task}"
        fn = os.path.join(func_dir, run_label + suffix)
        if os.path.exists(fn):
            if run_label not in exclude_set:
                valid_runs.append((run_label, fn))

    return valid_runs


def load_confounds(bold_fn: str) -> np.ndarray | None:
    """Lade Confounds aus fMRIPrep TSV."""
    sub = os.path.basename(os.path.dirname(os.path.dirname(bold_fn)))
    fname = os.path.basename(bold_fn)

    import re
    m = re.match(r"(sub-\w+_task-\w+(?:_run-\d+)?)_", fname)
    if not m:
        return None

    prefix = m.group(1)
    conf_fn = f"{prefix}_desc-confounds_regressors.tsv"
    conf_path = os.path.join(FMRIPREP_DIR, sub, "func", conf_fn)

    if not os.path.exists(conf_path):
        return None

    df = pd.read_csv(conf_path, sep="\t")

    # Wähle Confounds: 6 motion + 6 derivative + WM/CSF
    conf_cols = []
    for col in ['trans_x', 'trans_y', 'trans_z', 'rot_x', 'rot_y', 'rot_z']:
        if col in df.columns:
            conf_cols.append(col)
            deriv = f"{col}_derivative1"
            if deriv in df.columns:
                conf_cols.append(deriv)

    # aCompCor
    for i in range(5):
        col = f"a_comp_cor_{i:02d}"
        if col in df.columns:
            conf_cols.append(col)

    if not conf_cols:
        return None

    C = df[conf_cols].values.astype(np.float32)
    C = np.where(np.isfinite(C), C, 0.0)
    return C


def regress_confounds(ts: np.ndarray, C: np.ndarray) -> np.ndarray:
    """OLS Residualisation: ts ~ intercept + C → residuals."""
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
# Ridge Regression Brain Score
# ══════════════════════════════════════════════════════════════════════════════

def pca_reduce(X: np.ndarray, n_components: int = 50) -> np.ndarray:
    """PCA-Dimensionsreduktion — einmalig auf der gesamten Feature-Matrix."""
    if X.shape[1] <= n_components:
        return X
    actual = min(n_components, X.shape[0] - 1, X.shape[1])
    if USE_GPU:
        pca = GpuPCA(n_components=actual)
        X_gpu = cp.asarray(X.astype(np.float32))
        return cp.asnumpy(pca.fit_transform(X_gpu))
    else:
        pca = SklearnPCA(n_components=actual)
        return pca.fit_transform(X)


def ridge_brain_score_multi(X: np.ndarray, Y: np.ndarray,
                             n_splits: int = 5, alpha: float = 1.0) -> np.ndarray:
    """
    5-fold CV Ridge für alle ROIs gleichzeitig (Multi-Output).

    Parameters
    ----------
    X : (n_trs, n_features)  — PCA-reduzierte Feature-Matrix
    Y : (n_trs, n_rois)      — BOLD-Zeitreihen aller ROIs gestapelt
    alpha : Ridge-Regularisierung (vorab optimiert)

    Returns
    -------
    r_scores : (n_rois,) — Pearson r pro ROI
    """
    kf = KFold(n_splits=n_splits, shuffle=False)
    n_trs, n_rois = Y.shape
    pred = np.zeros_like(Y)

    scaler_X = StandardScaler()

    for train_idx, test_idx in kf.split(X):
        X_train = scaler_X.fit_transform(X[train_idx])
        X_test  = scaler_X.transform(X[test_idx])

        if USE_GPU:
            X_tr = cp.asarray(X_train.astype(np.float32))
            X_te = cp.asarray(X_test.astype(np.float32))
            Y_tr = cp.asarray(Y[train_idx].astype(np.float32))
            ridge = GpuRidge(alpha=alpha, fit_intercept=True)
            ridge.fit(X_tr, Y_tr)
            pred[test_idx] = cp.asnumpy(ridge.predict(X_te))
        else:
            ridge = SklearnRidge(alpha=alpha, fit_intercept=True)
            ridge.fit(X_train, Y[train_idx])
            pred[test_idx] = ridge.predict(X_test)

    # Pearson r pro ROI
    r_scores = np.zeros(n_rois)
    for i in range(n_rois):
        y_z = zscore(Y[:, i])
        valid = np.isfinite(y_z) & np.isfinite(pred[:, i])
        if valid.sum() >= 10:
            r, _ = pearsonr(y_z[valid], pred[valid, i])
            r_scores[i] = float(r)
    return r_scores


def ridge_brain_score(X: np.ndarray, y: np.ndarray,
                      n_splits: int = 5, pca_dim: int = None) -> float:
    """Single-ROI Wrapper — für Rückwärtskompatibilität."""
    Y = y.reshape(-1, 1)
    scores = ridge_brain_score_multi(X, Y, n_splits=n_splits)
    return float(scores[0])


# ══════════════════════════════════════════════════════════════════════════════
# Embedding Loading
# ══════════════════════════════════════════════════════════════════════════════

def load_embeddings(task: str, model: str, layer: int = 8) -> tuple[np.ndarray, list]:
    """
    Lade vorberechnete Embeddings aus dem embeddings/ Verzeichnis.

    Parameters
    ----------
    task : str
    model : str
    layer : int
        Layer index (default 8 for compatibility). For E5/XLM-R layer sweeps, specify 0-23.

    Returns
    -------
    embeddings : (n_utterances, dim) ndarray
    utterance_onsets : list of float
    """
    # Wort-Level (Caucheteux-Methode): eigenes Dateischema mit "word_onsets"
    if model == "pythia_word":
        embed_file = os.path.join(EMBEDDINGS_DIR, f"{task}_pythia_layer{layer:02d}_word_embeds.npy")
        meta_file = os.path.join(EMBEDDINGS_DIR, f"{task}_pythia_layer{layer:02d}_word_meta.json")
    # Modelle mit layer{N:02d}-Namensschema (Utterance-Window-Methode)
    elif model in ("e5", "xlmr", "e5mistral", "pythia"):
        embed_file = os.path.join(EMBEDDINGS_DIR, f"{task}_{model}_layer{layer:02d}_utterance_embeds.npy")
        meta_file = os.path.join(EMBEDDINGS_DIR, f"{task}_{model}_layer{layer:02d}_meta.json")
    else:
        embed_file = os.path.join(EMBEDDINGS_DIR, f"{task}_{model}_layer8_utterance_embeds.npy")
        meta_file = os.path.join(EMBEDDINGS_DIR, f"{task}_{model}_layer8_meta.json")

    if not os.path.exists(embed_file):
        raise FileNotFoundError(f"Embeddings nicht gefunden: {embed_file}")

    embeddings = np.load(embed_file)

    with open(meta_file, 'r') as f:
        meta = json.load(f)

    utterance_onsets = meta.get("utterance_onsets", meta.get("word_onsets", []))

    print(f"[Embeddings] Geladen: {embeddings.shape}, {len(utterance_onsets)} Onsets (Layer {layer})")
    return embeddings, utterance_onsets


# ══════════════════════════════════════════════════════════════════════════════
# BOLD an Embeddings alignen
# ══════════════════════════════════════════════════════════════════════════════

def align_bold_to_utterances(bold_ts: np.ndarray,
                              utterance_onsets: list,
                              tr: float = TR) -> tuple[np.ndarray, int]:
    """
    Aligniere BOLD-Zeitreihe zu Utterance-Onsets via nearest-neighbor.

    Jedef Utterance wird dem TR am nächsten am Onset zugeordnet.
    Trimmt die ersten TRIM_TRS nach Stimulus-Onset.

    Returns
    -------
    aligned_bold : (n_utterances_trimmed, ) ndarray
    trim_start : Index der ersten behaltenen Utterance
    """
    # TR-Indizes für jede Utterance
    tr_indices = [int(onset / tr) for onset in utterance_onsets]

    # Trim nach Stimulus-Onset
    first_tr = tr_indices[0]
    trim_start_idx = TRIM_TRS

    # Finde Index der ersten Utterance nach dem Trim
    for i, tr_idx in enumerate(tr_indices):
        if tr_idx >= first_tr + trim_start_idx:
            trim_start_idx = i
            break

    # BOLD an Utterance-TRs extrahieren
    aligned = []
    for tr_idx in tr_indices[trim_start_idx:]:
        if 0 <= tr_idx < len(bold_ts):
            aligned.append(bold_ts[tr_idx])
        else:
            aligned.append(0.0)

    return np.array(aligned), trim_start_idx


# ══════════════════════════════════════════════════════════════════════════════
# Hauptanalyse
# ══════════════════════════════════════════════════════════════════════════════

def run_aal3_encoding(task: str, model: str, layer: int = 8, pilot: str = None,
                      subjects: list = None, pca_dim: int = 100, n_folds: int = 5):
    """
    Führe Encoding-Modell-Analyse für alle AAL3-ROIs durch.

    Parameters
    ----------
    task : str - Task/Story name
    model : str - Modell ("e5", "xlmr", "gpt2")
    pilot : str - Optionaler Subject für Testlauf
    subjects : list - Liste von Subject IDs für Multi-Subject-Analyse
    pca_dim : int - PCA-Komponenten (None für keine Reduktion)
    n_folds : int - CV-Folds
    """
    print(f"\n{'='*80}")
    print(f"AAL3 Encoding Model: {task} → {model}")
    print(f"{'='*80}\n")

    # 1. Metadaten laden
    with open(TASK_META, 'r') as f:
        task_meta = json.load(f)
    with open(SCAN_EXCLUDE, 'r') as f:
        scan_exclude = json.load(f)

    # 2. Embeddings laden
    print("[1] Lade Embeddings...")
    try:
        embeddings, utterance_onsets = load_embeddings(task, model, layer=layer)
    except FileNotFoundError as e:
        print(f"[FEHLER] {e}")
        print("   → Erst extract_encoder_embeddings.py ausführen!")
        return None

    n_utterances = len(embeddings)
    embed_dim = embeddings.shape[1]

    print(f"    {n_utterances} Utterances, {embed_dim} Dimensionen")
    print(f"    Onset-Range: {utterance_onsets[0]:.1f} - {utterance_onsets[-1]:.1f}s\n")

    # 3. AAL3-Atlas laden
    print("[2] Lade AAL3-Atlas...")
    atlas_img, roi_indices = load_aal3_atlas()
    print(f"    {len(roi_indices)} ROIs definiert\n")

    # 4. BOLD-Daten verarbeiten
    print("[3] Verarbeite BOLD-Daten...")

    # Subjects für diese Task
    if task not in task_meta:
        print(f"[FEHLER] Task '{task}' nicht in task_meta.json")
        return None

    subject_ids = task_meta[task]
    if subjects:
        # Explizite Subject-Liste verwendet
        subject_ids = [s for s in subjects if s in task_meta[task]]
        print(f"    MULTI-SUBJECT: {len(subject_ids)} Subjects")
    elif pilot:
        subject_ids = [pilot]
        print(f"    PILOT-MODUS: nur {pilot}")
    else:
        print(f"    Alle Subjects: {len(subject_ids)}")

    # Ergebnisse pro ROI
    roi_names_ordered = list(roi_indices.keys())
    roi_scores = {roi_name: [] for roi_name in roi_names_ordered}
    roi_subjects = {roi_name: [] for roi_name in roi_names_ordered}

    # HRF-convolvierte Features (einmal pro Task/Layer)
    print("\n[4] Convolve Features mit HRF...")
    n_trs_total = int((utterance_onsets[-1] + HRF_LENGTH_S + TR) / TR)
    X_features = build_feature_matrix(embeddings, np.array(utterance_onsets),
                                       n_trs_total, TR)

    # Trim-Parameter (einmalig berechnen)
    first_onset_tr = int(utterance_onsets[0] / TR)
    trim_start_tr = first_onset_tr + TRIM_TRS

    # PCA einmalig auf der gesamten Feature-Matrix (kein Data-Leakage, da X task-weit konstant)
    print(f"[4b] PCA {X_features.shape[1]}→{pca_dim} Dims {'(GPU)' if USE_GPU else '(CPU)'}...")
    X_trimmed_full = X_features[trim_start_tr:] if trim_start_tr < len(X_features) else X_features
    X_pca = pca_reduce(X_trimmed_full, n_components=pca_dim)
    print(f"     Feature-Matrix: {X_pca.shape}")

    # Pro Subject verarbeiten
    for subject in subject_ids:
        print(f"\n    Subject: {subject}")

        # BOLD-Pfade
        bold_paths = get_bold_paths(subject, scan_exclude, task, AFNI_SMOOTH_DIR)
        if not bold_paths:
            print(f"    [SKIP] Keine BOLD-Daten")
            continue

        # Runs kombinieren mit Confound-Regression pro Run
        all_roi_ts = {}
        for run_label, bold_path in bold_paths:
            bold_img = nib.load(bold_path)
            roi_ts = extract_roi_timeseries_aal3(bold_img, atlas_img, roi_indices)
            confounds = load_confounds(bold_path)

            for roi_name, ts in roi_ts.items():
                if confounds is not None and len(confounds) == len(ts):
                    ts_clean = regress_confounds(ts, confounds)
                else:
                    ts_clean = ts
                all_roi_ts.setdefault(roi_name, []).append(ts_clean)

        # Alle ROIs zu einer Matrix stapeln: (n_trs, n_rois)
        Y_rois = []
        valid_roi_names = []
        for roi_name in roi_names_ordered:
            ts_list = all_roi_ts.get(roi_name, [])
            if not ts_list:
                continue
            full_ts = zscore(np.concatenate(ts_list))
            bold_trimmed = full_ts[trim_start_tr:] if trim_start_tr < len(full_ts) else full_ts
            n_align = min(len(bold_trimmed), len(X_pca))
            if n_align < 20:
                continue
            Y_rois.append(bold_trimmed[:n_align])
            valid_roi_names.append(roi_name)

        if not Y_rois:
            continue

        # Einheitliche Länge (kürzeste Zeitreihe bestimmt Länge)
        min_len = min(len(y) for y in Y_rois)
        min_len = min(min_len, len(X_pca))
        Y_matrix = np.column_stack([y[:min_len] for y in Y_rois])  # (n_trs, n_rois)
        X_sub = X_pca[:min_len]

        # Multi-Output Ridge: alle ROIs auf einmal (GPU-beschleunigt)
        r_scores = ridge_brain_score_multi(X_sub, Y_matrix, n_splits=n_folds, alpha=1.0)

        for roi_name, r in zip(valid_roi_names, r_scores):
            if np.isfinite(r):
                roi_scores[roi_name].append(float(r))
                roi_subjects[roi_name].append(subject)

    # 5. Ergebnisse aggregieren
    print(f"\n[5] Aggregiere Ergebnisse...")

    results = {}
    for roi_name in roi_indices.keys():
        scores = roi_scores[roi_name]
        if len(scores) > 0:
            results[roi_name] = {
                "mean_r": float(np.mean(scores)),
                "se_r": float(np.std(scores) / np.sqrt(len(scores))),
                "n_subjects": len(scores),
                "scores": [float(s) for s in scores],
                "subjects": roi_subjects[roi_name]
            }
        else:
            results[roi_name] = {
                "mean_r": 0.0,
                "se_r": 0.0,
                "n_subjects": 0,
                "scores": [],
                "subjects": []
            }

    # 6. Speichern
    model_name = MODEL_CONFIGS[model]['name'].lower().replace(' ', '_').replace('-', '_')
    # Layer-Sweep: Layer-Nummer in Dateiname aufnehmen (wenn nicht Standard-Layer 8)
    if model in ('e5', 'xlmr', 'e5mistral', 'pythia', 'pythia_word'):
        layer_suffix = f"_layer{layer:02d}"
    else:
        layer_suffix = f"_l{layer}"
    output_json = os.path.join(
        OUTPUT_DIR,
        f"{task}_aal3_brainscores_{model_name}{layer_suffix}.json"
    )

    output_data = {
        "task": task,
        "model": MODEL_CONFIGS[model]["name"],
        "model_key": model,
        "layer": layer,
        "embedding_dim": embed_dim,
        "pca_dim": pca_dim,
        "n_folds": n_folds,
        "n_subjects": len(subject_ids),
        "roi_brainscores": results
    }

    with open(output_json, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"    Ergebnisse: {output_json}")

    # Plot
    plot_aal3_results(results, roi_indices, model, task, output_json.replace('.json', '.png'))

    return results


def plot_aal3_results(results: dict, roi_indices: dict,
                      model: str, task: str, output_path: str):
    """
    Visualisiere AAL3-Encoding-Ergebnisse.

    Zeigt:
    1. Heatmap: Brain Scores über alle ROIs
    2. Top-20 ROIs als Bar-Plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 10))

    # ROI-Namen und Scores extrahieren
    roi_names = list(results.keys())
    mean_scores = [results[r]["mean_r"] for r in roi_names]

    # 1. Heatmap (Brain Scores nach anatomischer Position)
    # Sortiere ROIs nach Score für Heatmap
    sorted_idx = np.argsort(mean_scores)[::-1]
    sorted_rois = [roi_names[i] for i in sorted_idx]
    sorted_scores = [mean_scores[i] for i in sorted_idx]

    # Heatmap als horizontale Balken
    ax = axes[0]
    y_pos = np.arange(len(sorted_rois))

    # Farbcodierung nach Score
    colors = plt.cm.RdYlBu_r(np.clip(sorted_scores, 0, 0.5))
    bars = ax.barh(y_pos, sorted_scores, color=colors, edgecolor='none')

    # Top-20 labeln
    label_every = max(1, len(sorted_rois) // 20)
    ax.set_yticks(y_pos[::label_every])
    ax.set_yticklabels([sorted_rois[i] for i in range(0, len(sorted_rois), label_every)],
                       fontsize=8)
    ax.set_xlabel('Brain Score (Pearson r)')
    ax.set_title(f'{MODEL_CONFIGS[model]["name"]}\n{task} - Alle AAL3 ROIs')
    ax.axvline(x=0, color='gray', linewidth=0.5)

    # 2. Top-20 ROIs detailliert
    ax = axes[1]
    top_n = min(20, len(sorted_rois))
    top_rois = sorted_rois[:top_n]
    top_scores = sorted_scores[:top_n]

    y_pos_top = np.arange(top_n)
    colors_top = plt.cm.RdYlBu_r(np.clip(top_scores, 0, 0.5))
    ax.barh(y_pos_top, top_scores, color=colors_top, edgecolor='none')

    ax.set_yticks(y_pos_top)
    ax.set_yticklabels(top_rois, fontsize=9)
    ax.set_xlabel('Brain Score (Pearson r)')
    ax.set_title(f'Top-{top_n} ROIs')
    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"    Plot: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="AAL3 Encoding Model: Encoder-Modelle vs GPT-2 Layer 8"
    )
    parser.add_argument("--task", type=str, default="pieman",
                       help="Task/Story name")
    parser.add_argument("--model", type=str, default="e5",
                       choices=["e5", "e5mistral", "xlmr", "gpt2", "pythia", "pythia_word", "all"],
                       help="Modell zum Analysieren")
    parser.add_argument("--layer", type=int, default=8,
                       help="Layer index (for E5/XLM-R layer sweeps: 0-23, default 8)")
    parser.add_argument("--pilot", type=str, default=None,
                       help="Subject ID für Pilot-Lauf")
    parser.add_argument("--subjects", type=str, nargs="+", default=None,
                       help="Liste von Subject IDs für Multi-Subject-Analyse")
    parser.add_argument("--pca-dim", type=int, default=100,
                       help="PCA-Komponenten für Dimensionalitätsreduktion")
    parser.add_argument("--folds", type=int, default=5,
                       help="Anzahl CV-Folds")
    parser.add_argument("--embeddings-dir", type=str, default=None,
                       help="Override embeddings directory")
    parser.add_argument("--output-dir", type=str, default=None,
                       help="Override output directory for result JSON/PNG files")

    args = parser.parse_args()

    global EMBEDDINGS_DIR, OUTPUT_DIR
    if args.embeddings_dir:
        EMBEDDINGS_DIR = args.embeddings_dir
    if args.output_dir:
        OUTPUT_DIR = args.output_dir
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    if args.model == "all":
        models = ["e5", "xlmr", "gpt2"]
    else:
        models = [args.model]

    for model in models:
        run_aal3_encoding(
            task=args.task,
            model=model,
            layer=args.layer,
            pilot=args.pilot,
            subjects=args.subjects,
            pca_dim=args.pca_dim,
            n_folds=args.folds
        )


if __name__ == "__main__":
    main()
