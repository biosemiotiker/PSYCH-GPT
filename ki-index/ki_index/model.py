"""Kalibrierter KI-Index: logistische Regression auf referenzstandardisierten Merkmalen.

Ablauf von ``KIIndex.fit``:

1. Über eine stratifizierte Gruppen-Kreuzvalidierung (Gruppen = Dokumente) werden
   Out-of-Fold-Rohscores der Pipeline ``ReferenceFeatures → LogisticRegression`` erzeugt.
2. Auf diesen OOF-Scores wird ein Kalibrator gelernt (Platt-Skalierung oder isotone
   Regression), sodass die Ausgabe als Wahrscheinlichkeit lesbar ist.
3. Ebenfalls auf den OOF-Werten wird eine Entscheidungsschwelle auf Dokumentebene
   festgelegt, die auf den eigenen Texten höchstens die Ziel-Falsch-positiv-Rate erzeugt.
4. Die Pipeline wird schließlich auf allen Daten neu angepasst.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from .reference import ReferenceFeatures

P_CLIP = (1e-4, 1 - 1e-4)


def group_splits(y: np.ndarray, groups: np.ndarray, n_splits: int, random_state: int):
    """Stratifizierte Gruppenaufteilung; reduziert ``n_splits`` bei kleinen Korpora."""
    doc_lab = pd.Series(y, index=groups).groupby(level=0).first()
    k = int(min(n_splits, doc_lab.value_counts().min()))
    if k < 2:
        raise ValueError("Mindestens zwei Dokumente je Klasse erforderlich.")
    return list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=random_state).split(
        np.zeros(len(y)), y, groups))


class _Calibrator:
    def __init__(self, method: str):
        self.method = method

    def fit(self, s: np.ndarray, y: np.ndarray):
        if self.method == "isotonic":
            self.m = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(s, y)
        elif self.method == "sigmoid":
            self.m = LogisticRegression(C=1e4, max_iter=1000).fit(s.reshape(-1, 1), y)
        else:
            raise ValueError(f"Unbekannte Kalibrierung: {self.method}")
        return self

    def __call__(self, s: np.ndarray) -> np.ndarray:
        p = self.m.predict(s) if self.method == "isotonic" else self.m.predict_proba(s.reshape(-1, 1))[:, 1]
        return np.clip(p, *P_CLIP)


def doc_aggregate(df: pd.DataFrame, col: str = "prob") -> pd.Series:
    """Dokumentscore = Mittelwert der Abschnittswahrscheinlichkeiten."""
    return df.groupby("doc_id", sort=False)[col].mean()


class KIIndex:
    def __init__(self, C: float = 0.5, calibration: str = "sigmoid", cal_folds: int = 5,
                 target_fpr: float = 0.01, ref_params: dict | None = None, random_state: int = 0):
        self.C = C
        self.calibration = calibration
        self.cal_folds = cal_folds
        self.target_fpr = target_fpr
        self.ref_params = ref_params or {}
        self.random_state = random_state
        self.extraction_config: dict | None = None
        self.meta: dict = {}

    def _pipeline(self) -> Pipeline:
        return Pipeline([
            ("ref", ReferenceFeatures(random_state=self.random_state, **self.ref_params)),
            ("clf", LogisticRegression(C=self.C, max_iter=5000)),
        ])

    # ------------------------------------------------------------------ Training
    def fit(self, df: pd.DataFrame) -> "KIIndex":
        df = df.reset_index(drop=True)
        y = df["label"].to_numpy().astype(int)
        groups = df["doc_id"].to_numpy()
        oof = np.full(len(df), np.nan)
        for tr, te in group_splits(y, groups, self.cal_folds, self.random_state):
            pipe = self._pipeline().fit(df.iloc[tr], y[tr])
            oof[te] = pipe.decision_function(df.iloc[te])
        self.calibrator_ = _Calibrator(self.calibration).fit(oof, y)
        p_oof = self.calibrator_(oof)
        self.oof_ = pd.DataFrame({"doc_id": groups, "label": y, "chunk_idx": df["chunk_idx"],
                                  "raw": oof, "prob": p_oof})
        doc = self.oof_.groupby("doc_id", sort=False).agg(label=("label", "first"), prob=("prob", "mean"))
        human_scores = doc.loc[doc.label == 0, "prob"].to_numpy()
        # Schwelle: markiert wird erst ein Score strikt darüber; auf den eigenen
        # OOF-Dokumenten liegt dann höchstens der Anteil target_fpr oberhalb
        self.threshold_ = float(np.quantile(human_scores, 1 - self.target_fpr, method="higher"))
        self.pipeline_ = self._pipeline().fit(df, y)
        self.feature_names_ = list(self.pipeline_.named_steps["ref"].feature_names_)
        self.meta = {
            "n_docs_human": int((doc.label == 0).sum()), "n_docs_ai": int((doc.label == 1).sum()),
            "n_chunks": int(len(df)), "genres": sorted(map(str, df["genre"].unique())),
            "threshold_doc": self.threshold_, "target_fpr": self.target_fpr,
            "fpr_resolution": 1.0 / max(int((doc.label == 0).sum()), 1),
        }
        return self

    # ------------------------------------------------------------------ Vorhersage
    def decision_function(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline_.decision_function(df)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.calibrator_(self.decision_function(df))

    def coefficients(self) -> pd.Series:
        clf = self.pipeline_.named_steps["clf"]
        return pd.Series(clf.coef_[0], index=self.feature_names_).sort_values(key=np.abs, ascending=False)

    def explain(self, df: pd.DataFrame) -> pd.DataFrame:
        """Beitrag jedes Merkmals zum Logit (beta · z) je Abschnitt."""
        Z = self.pipeline_.named_steps["ref"].transform(df)
        coef = self.pipeline_.named_steps["clf"].coef_[0]
        return pd.DataFrame(Z * coef, columns=self.feature_names_, index=df.index)

    def zscores(self, df: pd.DataFrame) -> pd.DataFrame:
        Z = self.pipeline_.named_steps["ref"].transform(df)
        return pd.DataFrame(Z, columns=self.feature_names_, index=df.index)

    def score_documents(self, df: pd.DataFrame, top_k: int = 5) -> list[dict]:
        df = df.reset_index(drop=True)
        probs = self.predict_proba(df)
        contrib = self.explain(df)
        z = self.zscores(df)
        results = []
        for doc_id, idx in df.groupby("doc_id", sort=False).groups.items():
            idx = list(idx)
            p = probs[idx]
            c = contrib.loc[idx].mean()
            top = c.sort_values(key=np.abs, ascending=False).head(top_k)
            res = {
                "doc_id": doc_id, "n_chunks": len(idx), "n_words": int(df.loc[idx, "n_words"].sum()),
                "index_mean": float(p.mean()), "index_max": float(p.max()),
                "chunk_index": [round(float(v), 3) for v in p],
                "above_threshold": bool(p.mean() > self.threshold_),
                "threshold": self.threshold_,
                "top_contributions": {k: round(float(v), 3) for k, v in top.items()},
            }
            if "delta_mfw" in z.columns:
                res["delta_mfw_z"] = round(float(z.loc[idx, "delta_mfw"].mean()), 3)
            results.append(res)
        return results

    # ------------------------------------------------------------------ Persistenz
    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)
        Path(str(path) + ".json").write_text(json.dumps(
            {"meta": self.meta, "extraction_config": self.extraction_config,
             "coefficients": self.coefficients().round(4).to_dict()}, indent=2, ensure_ascii=False),
            encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "KIIndex":
        return joblib.load(path)
