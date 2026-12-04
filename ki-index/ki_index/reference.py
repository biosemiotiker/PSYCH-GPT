"""Referenzbezogene Merkmale: Standardisierung am eigenen Korpus, Burrows' Delta,
General-Impostors-Score und datengetriebenes Exzessvokabular.

Alle Größen, die aus dem Trainingskorpus *gelernt* werden (MFW-Liste, Delta-Zentroid,
Impostor-Menge, Markerlisten), würden für Trainingstexte optimistisch verzerrte Werte
liefern, weil der Text selbst Teil der Referenz ist. ``fit_transform`` berechnet diese
Merkmale daher per innerem Cross-Fitting über Dokumentgruppen: Jeder Trainingsabschnitt
erhält Werte aus einer Referenz, die sein eigenes Dokument nicht enthält. ``transform``
nutzt für neue Texte die Referenz aus dem gesamten Trainingskorpus.

Alle Ausgabemerkmale sind an der Verteilung der *menschlichen* Trainingstexte
z-standardisiert. Ein Wert von +2 bedeutet also: zwei Standardabweichungen über dem,
was in Ihren eigenen Texten üblich ist.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GroupKFold

from .features import feature_columns

DERIVED = ("delta_mfw", "gi_ai", "marker_ai_rate", "marker_human_rate")


# --------------------------------------------------------------------------- Exzessvokabular
def excess_vocabulary(counts: list[Counter], labels: np.ndarray, doc_ids: np.ndarray,
                      min_docs: int = 3, min_count: int = 5) -> pd.DataFrame:
    """Log-odds-Verhältnis mit informativem Dirichlet-Prior (Monroe, Colaresi & Quinn, 2008).

    Positive z-Werte: im KI-Korpus überrepräsentiert; negative: im eigenen Korpus.
    Als Prior dienen die gepoolten Häufigkeiten beider Korpora. Berücksichtigt werden nur
    n-Gramme, die in mindestens ``min_docs`` Dokumenten der jeweils begünstigten Klasse
    vorkommen, damit themenspezifische Wörter einzelner Dokumente nicht als Stilmarker
    erscheinen.
    """
    y_ai: Counter = Counter()
    y_h: Counter = Counter()
    df_ai: Counter = Counter()
    df_h: Counter = Counter()
    per_doc: dict[str, set] = defaultdict(set)
    doc_label: dict[str, int] = {}
    for c, lab, d in zip(counts, labels, doc_ids):
        (y_ai if lab == 1 else y_h).update(c)
        per_doc[d].update(c.keys())
        doc_label[d] = lab
    for d, keys in per_doc.items():
        (df_ai if doc_label[d] == 1 else df_h).update(keys)

    vocab = [w for w in set(y_ai) | set(y_h) if y_ai[w] + y_h[w] >= min_count]
    if not vocab:
        return pd.DataFrame(columns=["ngram", "z", "count_ai", "count_human", "docs_ai", "docs_human"])
    a = np.array([y_ai[w] + y_h[w] for w in vocab], dtype=float)
    ya = np.array([y_ai[w] for w in vocab], dtype=float)
    yh = np.array([y_h[w] for w in vocab], dtype=float)
    n_ai, n_h, a0 = ya.sum(), yh.sum(), a.sum()
    l_ai = np.log((ya + a) / (n_ai + a0 - ya - a))
    l_h = np.log((yh + a) / (n_h + a0 - yh - a))
    z = (l_ai - l_h) / np.sqrt(1.0 / (ya + a) + 1.0 / (yh + a))
    out = pd.DataFrame({"ngram": vocab, "z": z, "count_ai": ya.astype(int), "count_human": yh.astype(int),
                        "docs_ai": [df_ai[w] for w in vocab], "docs_human": [df_h[w] for w in vocab]})
    keep = ((out.z > 0) & (out.docs_ai >= min_docs)) | ((out.z < 0) & (out.docs_human >= min_docs))
    return out[keep].sort_values("z", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- Hilfsfunktionen
def _unigram_totals(counts: list[Counter]) -> np.ndarray:
    return np.array([sum(v for k, v in c.items() if " " not in k) for c in counts], dtype=float)


def _relfreq(counts: list[Counter], vocab: list[str]) -> np.ndarray:
    tot = np.maximum(_unigram_totals(counts), 1.0)
    m = np.array([[c.get(w, 0) for w in vocab] for c in counts], dtype=float)
    return m / tot[:, None]


def _rate(counts: list[Counter], phrases: list[str]) -> np.ndarray:
    tot = np.maximum(_unigram_totals(counts), 1.0)
    if not phrases:
        return np.full(len(counts), np.nan)
    return np.array([sum(c.get(p, 0) for p in phrases) for c in counts], dtype=float) / tot * 1000.0


def _row_normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n > 0, n, 1.0)


class ReferenceFeatures(BaseEstimator, TransformerMixin):
    """Transformer: Abschnitts-DataFrame → am eigenen Korpus z-standardisierte Merkmalsmatrix."""

    def __init__(self, n_mfw: int = 150, n_markers: int = 40, marker_min_docs: int = 3,
                 gi_iterations: int = 100, gi_feature_frac: float = 0.5, gi_sample: int = 50,
                 inner_folds: int = 5, use_delta: bool = True, use_gi: bool = True,
                 use_markers: bool = True, random_state: int = 0):
        self.n_mfw = n_mfw
        self.n_markers = n_markers
        self.marker_min_docs = marker_min_docs
        self.gi_iterations = gi_iterations
        self.gi_feature_frac = gi_feature_frac
        self.gi_sample = gi_sample
        self.inner_folds = inner_folds
        self.use_delta = use_delta
        self.use_gi = use_gi
        self.use_markers = use_markers
        self.random_state = random_state

    # ---------------------------------------------------------------- Referenz lernen
    def _fit_reference(self, X: pd.DataFrame, y: np.ndarray) -> dict:
        counts = list(X["counts"])
        human = y == 0
        ref: dict = {}
        uni = Counter()
        for c, h in zip(counts, human):
            if h:
                uni.update({k: v for k, v in c.items() if " " not in k})
        ref["mfw"] = [w for w, _ in uni.most_common(self.n_mfw)]
        F = _relfreq(counts, ref["mfw"]) if ref["mfw"] else np.zeros((len(counts), 0))
        mu = F[human].mean(0) if human.any() else np.zeros(F.shape[1])
        sd = F[human].std(0) if human.sum() > 1 else np.ones(F.shape[1])
        sd = np.where(sd > 1e-12, sd, 1.0)
        ref["mfw_mu"], ref["mfw_sd"] = mu, sd
        Z = (F - mu) / sd
        ref["Z_h"] = Z[human]
        ref["Z_ai"] = Z[~human]
        ref["centroid"] = Z[human].mean(0) if human.any() else np.zeros(F.shape[1])
        if self.use_markers and human.any() and (~human).any():
            ev = excess_vocabulary(counts, y, X["doc_id"].to_numpy(), self.marker_min_docs)
            ref["markers_ai"] = list(ev[ev.z > 0].head(self.n_markers).ngram)
            ref["markers_human"] = list(ev[ev.z < 0].sort_values("z").head(self.n_markers).ngram)
        else:
            ref["markers_ai"], ref["markers_human"] = [], []
        return ref

    def _derived(self, X: pd.DataFrame, ref: dict) -> pd.DataFrame:
        counts = list(X["counts"])
        n = len(counts)
        out = {}
        Z = ((_relfreq(counts, ref["mfw"]) - ref["mfw_mu"]) / ref["mfw_sd"]) if ref["mfw"] else np.zeros((n, 0))
        if self.use_delta:
            out["delta_mfw"] = np.abs(Z - ref["centroid"]).mean(1) if Z.shape[1] else np.full(n, np.nan)
        if self.use_gi:
            out["gi_ai"] = self._impostors(Z, ref["Z_h"], ref["Z_ai"])
        if self.use_markers:
            out["marker_ai_rate"] = _rate(counts, ref["markers_ai"])
            out["marker_human_rate"] = _rate(counts, ref["markers_human"])
        return pd.DataFrame(out, index=X.index)

    def _impostors(self, Z: np.ndarray, Zh: np.ndarray, Za: np.ndarray) -> np.ndarray:
        """General-Impostors-Verfahren (Koppel & Winter, 2014), angepasst.

        In jeder Iteration wird eine zufällige Teilmenge der MFW-Merkmale gezogen und
        geprüft, ob der Abschnitt einem eigenen Referenzabschnitt ähnlicher ist (Kosinus)
        als allen gezogenen KI-„Impostoren“. Rückgabe: Anteil der Iterationen, in denen
        das *nicht* der Fall ist (höher = weniger eigen, eher KI-nah).
        """
        n, p = Z.shape
        if p == 0 or len(Zh) == 0 or len(Za) == 0:
            return np.full(n, np.nan)
        rng = np.random.default_rng(self.random_state)
        k = max(2, int(round(self.gi_feature_frac * p)))
        wins = np.zeros(n)
        for _ in range(self.gi_iterations):
            S = rng.choice(p, k, replace=False)
            H = Zh[rng.choice(len(Zh), min(self.gi_sample, len(Zh)), replace=False)][:, S]
            A = Za[rng.choice(len(Za), min(self.gi_sample, len(Za)), replace=False)][:, S]
            Xs = _row_normalize(Z[:, S])
            wins += (Xs @ _row_normalize(H).T).max(1) > (Xs @ _row_normalize(A).T).max(1)
        return 1.0 - wins / self.gi_iterations

    # ---------------------------------------------------------------- sklearn-API
    def fit(self, X: pd.DataFrame, y=None):
        self._fit_all(X, np.asarray(y))
        return self

    def _fit_all(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        if y is None or len(np.unique(y)) < 2:
            raise ValueError("Für das Training werden menschliche (0) und KI-Abschnitte (1) benötigt.")
        self.base_features_ = feature_columns(X)
        human = y == 0
        B = X[self.base_features_].astype(float)
        self.base_median_ = B[human].median().fillna(0.0)
        B = B.fillna(self.base_median_)
        self.base_mu_ = B[human].mean()
        sd = B[human].std(ddof=0)
        self.base_sd_ = sd.where(sd > 1e-12, 1.0).fillna(1.0)

        self.ref_ = self._fit_reference(X, y)

        # inneres Cross-Fitting der gelernten Referenzmerkmale
        groups = X["doc_id"].to_numpy()
        n_splits = min(self.inner_folds, len(np.unique(groups)))
        D = pd.DataFrame(index=X.index, columns=[c for c in self._derived_names()], dtype=float)
        if D.shape[1]:
            for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
                ref = self._fit_reference(X.iloc[tr], y[tr])
                D.iloc[te] = self._derived(X.iloc[te], ref).to_numpy()
            self.derived_median_ = D[human].median().fillna(0.0)
            Df = D.fillna(self.derived_median_)
            self.derived_mu_ = Df[human].mean()
            sdd = Df[human].std(ddof=0)
            self.derived_sd_ = sdd.where(sdd > 1e-12, 1.0).fillna(1.0)
        else:
            self.derived_median_ = self.derived_mu_ = self.derived_sd_ = pd.Series(dtype=float)
        self.feature_names_ = list(self.base_features_) + list(D.columns)
        return D

    def _derived_names(self) -> list[str]:
        names = []
        if self.use_delta:
            names.append("delta_mfw")
        if self.use_gi:
            names.append("gi_ai")
        if self.use_markers:
            names += ["marker_ai_rate", "marker_human_rate"]
        return names

    def _assemble(self, X: pd.DataFrame, D: pd.DataFrame) -> np.ndarray:
        B = X[self.base_features_].astype(float).fillna(self.base_median_)
        Zb = ((B - self.base_mu_) / self.base_sd_).to_numpy()
        if D.shape[1]:
            Zd = ((D.astype(float).fillna(self.derived_median_) - self.derived_mu_) / self.derived_sd_).to_numpy()
            return np.hstack([Zb, Zd])
        return Zb

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params) -> np.ndarray:
        D = self._fit_all(X, np.asarray(y))
        return self._assemble(X, D)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self._assemble(X, self._derived(X, self.ref_))

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)
