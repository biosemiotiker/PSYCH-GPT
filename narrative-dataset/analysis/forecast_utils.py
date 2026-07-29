"""
Forecast Score Analysis — Core Utilities
=========================================

Implements Caucheteux et al. (2023) forecast score methodology:
- PCA-based Brain Score with separate PCA on X and forecast features
- Forecast window extraction with variable lags (d ∈ [-10, 30])
- Forecast Score = R(X ⊕ X̃) - R(X)

Key difference from encoding_model_roi.py:
  ridge_brain_score() has no PCA. Here we implement PCA-first brain scores.
"""

import numpy as np
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

# Import utilities from encoding_model_roi
# Note: TR, TRIM_TRS are now module-level constants in encoding_model_roi
from encoding_model_roi import (
    convolve_feature_dim, build_feature_matrix,
)
# TR and TRIM_TRS are accessed via encoding_model_roi.TR / encoding_model_roi.TRIM_TRS


# ══════════════════════════════════════════════════════════════════════════════
# Forecast window construction
# ══════════════════════════════════════════════════════════════════════════════

def compute_forecast_window(word_features: np.ndarray, d: int, w: int = 7):
    """Extract forecast window of w words at lag d from word_features.

    Parameters
    ----------
    word_features : (n_words, hidden_dim)
        Per-word language model representations
    d : int
        Lag in words. Negative = past, positive = future.
        If d=0, uses current word. If d=8, uses 8 words ahead.
    w : int
        Window width (# words in the window). Default: 7.

    Returns
    -------
    valid_indices : np.ndarray of int
        Word indices n where all indices [n+d-w+1, ..., n+d] are valid.
    X_window : (len(valid_indices), w * hidden_dim)
        Concatenated window features, or empty if no valid words.

    Notes
    -----
    For each word n at index n_idx:
      - We use words at positions [n_idx+d-w+1, ..., n_idx+d]
      - Valid if 0 <= n_idx+d-w+1 AND n_idx+d < n_words
      - Result: roughly (n_words - w) valid words (depending on d)
    """
    n_words, hidden_dim = word_features.shape
    valid_indices = []
    windows = []

    for n_idx in range(n_words):
        # Window spans [n_idx+d-w+1, ..., n_idx+d]
        window_start = n_idx + d - w + 1
        window_end   = n_idx + d + 1

        # Check bounds
        if window_start >= 0 and window_end <= n_words:
            window = word_features[window_start:window_end, :]  # (w, H)
            windows.append(window.flatten())  # (w*H,)
            valid_indices.append(n_idx)

    if len(windows) == 0:
        return np.array([], dtype=int), np.zeros((0, w * hidden_dim), dtype=np.float32)

    X_window = np.array(windows, dtype=np.float32)  # (n_valid, w*H)
    return np.array(valid_indices, dtype=int), X_window


def build_forecast_feature_matrix(word_features: np.ndarray,
                                   word_onsets_sec: np.ndarray,
                                   n_trs: int, tr: float,
                                   trim_start: int, n_usable: int,
                                   d: int, w: int = 7) -> np.ndarray | None:
    """Build HRF-convolved forecast feature matrix for lag d.

    Steps:
      1. Extract forecast window at lag d: indices [n+d-w+1, ..., n+d]
      2. Use word onsets of current words (n, not n+d)
      3. Convolve each dimension with HRF → (n_trs, w*H)
      4. Trim to match BOLD (drop TRIM_TRS + trim_start) → (n_usable, w*H)

    Parameters
    ----------
    word_features : (n_words, H)
    word_onsets_sec : (n_words,)
    n_trs : int — total TRs in BOLD run
    tr : float — repetition time
    trim_start : int — first TR to keep (after initial discard)
    n_usable : int — expected length after trimming
    d : int — lag in words
    w : int — window width

    Returns
    -------
    X_forecast : (n_usable, w*H) or None if too few valid words
    """
    valid_indices, X_window = compute_forecast_window(word_features, d=d, w=w)

    if len(valid_indices) == 0:
        print(f"[forecast] d={d:3d}: no valid words in window; skipping")
        return None

    # Extract onsets of *current* words (not forecasted words)
    onsets_current = word_onsets_sec[valid_indices]

    print(f"[forecast] d={d:3d}: {len(valid_indices)} valid words (w={w})")

    # Convolve with HRF: (n_valid, w*H) → (n_trs, w*H)
    n_dims = X_window.shape[1]
    X_convolved = np.zeros((n_trs, n_dims), dtype=np.float32)

    for dim_idx in range(n_dims):
        X_convolved[:, dim_idx] = convolve_feature_dim(
            X_window[:, dim_idx], onsets_current, n_trs, tr
        )

    # Trim to match BOLD
    X_trimmed = X_convolved[trim_start:]

    if len(X_trimmed) != n_usable:
        print(f"[forecast] WARNING: d={d} length mismatch: "
              f"{len(X_trimmed)} vs expected {n_usable}")
        # Truncate or pad
        if len(X_trimmed) > n_usable:
            X_trimmed = X_trimmed[:n_usable]
        else:
            pad = np.zeros((n_usable - len(X_trimmed), n_dims), dtype=np.float32)
            X_trimmed = np.vstack([X_trimmed, pad])

    return X_trimmed


# ══════════════════════════════════════════════════════════════════════════════
# Brain Score with PCA (separate on X and X̃)
# ══════════════════════════════════════════════════════════════════════════════

def ridge_brain_score_pca_only(X: np.ndarray, y: np.ndarray,
                               n_splits: int = 5, n_pca: int = 10,
                               alphas: list | None = None) -> float:
    """Brain score with PCA on features only: R(PCA(X)).

    PCA is fit *within* each fold to avoid data leakage.

    Parameters
    ----------
    X : (n_samples, n_features)
    y : (n_samples,) — BOLD timeseries
    n_splits : int — folds for cross-validation
    n_pca : int — PCA components (default: 10 for speed)
    alphas : list — ridge regression alphas (default: log-scale 10^-1 to 10^8)

    Returns
    -------
    r : float — Pearson correlation (predicted vs actual y)
    """
    if alphas is None:
        alphas = np.logspace(-1, 8, 5).tolist()  # 5 alphas for speed

    kf = KFold(n_splits=n_splits, shuffle=False)
    pred = np.zeros_like(y)

    def zscore(x):
        std = x.std()
        return (x - x.mean()) / (std + 1e-10) if std >= 1e-10 else np.zeros_like(x)

    y_z = zscore(y)

    for train_idx, test_idx in kf.split(X):
        X_train = X[train_idx]
        X_test = X[test_idx]
        y_train = y[train_idx]

        # PCA fit on training set only
        pca = PCA(n_components=min(n_pca, X_train.shape[0], X_train.shape[1]))
        X_train_pca = pca.fit_transform(X_train)
        X_test_pca = pca.transform(X_test)

        # Ridge on PCA features
        scaler = StandardScaler()
        X_train_pca = scaler.fit_transform(X_train_pca)
        X_test_pca = scaler.transform(X_test_pca)
        y_train_z = zscore(y_train)

        ridge = RidgeCV(alphas=alphas, fit_intercept=True)
        ridge.fit(X_train_pca, y_train_z)
        pred[test_idx] = ridge.predict(X_test_pca)

    r, _ = pearsonr(y_z, pred)
    return float(r)


def ridge_brain_score_pca(X: np.ndarray, X_tilde: np.ndarray, y: np.ndarray,
                          n_splits: int = 5, n_pca: int = 20,
                          alphas: list | None = None) -> float:
    """Brain score with concatenated PCA: R(PCA(X) ⊕ PCA(X̃)).

    X and X̃ are PCA-transformed *separately*, then concatenated.
    PCA fit within each fold.

    Parameters
    ----------
    X : (n_samples, n_features)
        Base encoding features
    X_tilde : (n_samples, n_features_forecast)
        Forecast features at lag d
    y : (n_samples,) — BOLD timeseries
    n_splits : int
    n_pca : int — PCA components per feature set
    alphas : list

    Returns
    -------
    r : float
    """
    if alphas is None:
        alphas = np.logspace(-1, 8, 5).tolist()  # 5 alphas for speed

    kf = KFold(n_splits=n_splits, shuffle=False)
    pred = np.zeros_like(y)

    def zscore(x):
        std = x.std()
        return (x - x.mean()) / (std + 1e-10) if std >= 1e-10 else np.zeros_like(x)

    y_z = zscore(y)

    for train_idx, test_idx in kf.split(X):
        X_train = X[train_idx]
        X_test = X[test_idx]
        X_tilde_train = X_tilde[train_idx]
        X_tilde_test = X_tilde[test_idx]
        y_train = y[train_idx]

        # PCA on X
        pca_x = PCA(n_components=min(n_pca, X_train.shape[0], X_train.shape[1]))
        X_train_pca = pca_x.fit_transform(X_train)
        X_test_pca = pca_x.transform(X_test)

        # PCA on X̃ (separate)
        pca_xt = PCA(n_components=min(n_pca, X_tilde_train.shape[0], X_tilde_train.shape[1]))
        X_tilde_train_pca = pca_xt.fit_transform(X_tilde_train)
        X_tilde_test_pca = pca_xt.transform(X_tilde_test)

        # Concatenate
        X_train_concat = np.hstack([X_train_pca, X_tilde_train_pca])
        X_test_concat = np.hstack([X_test_pca, X_tilde_test_pca])

        # Ridge on concatenated features
        scaler = StandardScaler()
        X_train_concat = scaler.fit_transform(X_train_concat)
        X_test_concat = scaler.transform(X_test_concat)
        y_train_z = zscore(y_train)

        ridge = RidgeCV(alphas=alphas, fit_intercept=True)
        ridge.fit(X_train_concat, y_train_z)
        pred[test_idx] = ridge.predict(X_test_concat)

    r, _ = pearsonr(y_z, pred)
    return float(r)


def compute_forecast_score(X_tr: np.ndarray, X_tilde_tr: np.ndarray,
                           y: np.ndarray, n_splits: int = 5, n_pca: int = 20,
                           alphas: list | None = None) -> float:
    """Forecast Score: R(X ⊕ X̃) - R(X).

    Parameters
    ----------
    X_tr : (n_samples, n_features)
        Base encoding features (trimmed)
    X_tilde_tr : (n_samples, n_features_forecast)
        Forecast features (trimmed)
    y : (n_samples,) — BOLD timeseries (trimmed)
    n_splits : int
    n_pca : int
    alphas : list

    Returns
    -------
    forecast_score : float
    """
    if len(X_tr) != len(y):
        raise ValueError(f"Length mismatch: X_tr {len(X_tr)} vs y {len(y)}")
    if len(X_tilde_tr) != len(y):
        raise ValueError(f"Length mismatch: X_tilde_tr {len(X_tilde_tr)} vs y {len(y)}")

    # Baseline: R(PCA(X))
    r_base = ridge_brain_score_pca_only(X_tr, y, n_splits=n_splits,
                                        n_pca=n_pca, alphas=alphas)

    # With forecast: R(PCA(X) ⊕ PCA(X̃))
    r_forecast = ridge_brain_score_pca(X_tr, X_tilde_tr, y,
                                       n_splits=n_splits, n_pca=n_pca, alphas=alphas)

    return float(r_forecast - r_base)


if __name__ == "__main__":
    # Sanity check: forecast window dimensions
    X_test = np.random.randn(100, 768)
    indices, X_window = compute_forecast_window(X_test, d=8, w=7)
    print(f"Window shape: {X_window.shape}, expected (~93, 5376)")
    assert X_window.shape[1] == 7 * 768, "Dimension mismatch"
    assert len(indices) == len(X_window), "Index-window mismatch"
    print("✓ Sanity check passed")
