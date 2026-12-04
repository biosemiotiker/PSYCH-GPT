"""Verschachtelte Validierung des KI-Index mit Bericht.

Die äußere stratifizierte Gruppen-Kreuzvalidierung trennt Dokumente strikt. In jeder
äußeren Falte wird ein vollständiges ``KIIndex``-Modell trainiert, also einschließlich
innerer Kalibrierung und Schwellenwahl. Die Kennwerte bei der *vorab* festgelegten
Schwelle sind daher ehrliche Schätzungen und keine nachträglich optimierten.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

from .model import KIIndex, group_splits


def tpr_at_fpr(y: np.ndarray, s: np.ndarray, fpr_target: float) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= fpr_target
    return float(tpr[ok].max()) if ok.any() else 0.0


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def cluster_bootstrap_auc(df: pd.DataFrame, col: str, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95%-KI der AUC durch Resampling ganzer Dokumente."""
    rng = np.random.default_rng(seed)
    docs = df["doc_id"].unique()
    g = {d: i for d, i in df.groupby("doc_id").indices.items()}
    aucs = []
    for _ in range(n_boot):
        idx = np.concatenate([g[d] for d in rng.choice(docs, len(docs), replace=True)])
        y = df["label"].to_numpy()[idx]
        if len(np.unique(y)) == 2:
            aucs.append(roc_auc_score(y, df[col].to_numpy()[idx]))
    return (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))) if aucs else (np.nan, np.nan)


def ppv(tpr: float, fpr: float, prevalence: float) -> float:
    num = tpr * prevalence
    den = num + fpr * (1 - prevalence)
    return num / den if den > 0 else float("nan")


def nested_cv(df: pd.DataFrame, model_kwargs: dict, folds: int = 5, random_state: int = 0) -> pd.DataFrame:
    df = df.reset_index(drop=True)
    y = df["label"].to_numpy().astype(int)
    groups = df["doc_id"].to_numpy()
    out = []
    for f, (tr, te) in enumerate(group_splits(y, groups, folds, random_state)):
        m = KIIndex(random_state=random_state, **model_kwargs).fit(df.iloc[tr])
        part = df.iloc[te][["doc_id", "label", "chunk_idx"]].copy()
        part["prob"] = m.predict_proba(df.iloc[te])
        part["threshold"] = m.threshold_
        part["fold"] = f
        out.append(part)
        print(f"  äußere Falte {f + 1} abgeschlossen")
    return pd.concat(out).sort_index()


def summarize(pred: pd.DataFrame, n_boot: int = 1000) -> dict:
    y = pred["label"].to_numpy()
    p = pred["prob"].to_numpy()
    doc = pred.groupby("doc_id").agg(label=("label", "first"), prob=("prob", "mean"),
                                     threshold=("threshold", "first")).reset_index()
    yd, pd_ = doc["label"].to_numpy(), doc["prob"].to_numpy()
    flagged = pd_ > doc["threshold"].to_numpy()
    n_h, n_ai = int((yd == 0).sum()), int((yd == 1).sum())
    fp, tp = int((flagged & (yd == 0)).sum()), int((flagged & (yd == 1)).sum())
    fpr_obs = fp / n_h
    fpr_cons = fpr_obs if fp > 0 else 3.0 / n_h  # „Rule of three“ als obere 95%-Grenze
    tpr_obs = tp / n_ai
    return {
        "n_docs_human": n_h, "n_docs_ai": n_ai, "n_chunks": len(pred),
        "auc_chunk": float(roc_auc_score(y, p)), "auc_chunk_ci": cluster_bootstrap_auc(pred, "prob", n_boot),
        "auc_doc": float(roc_auc_score(yd, pd_)), "auc_doc_ci": cluster_bootstrap_auc(doc, "prob", n_boot),
        "tpr_at_fpr01_chunk": tpr_at_fpr(y, p, 0.01), "tpr_at_fpr05_chunk": tpr_at_fpr(y, p, 0.05),
        "tpr_at_fpr01_doc": tpr_at_fpr(yd, pd_, 0.01), "tpr_at_fpr05_doc": tpr_at_fpr(yd, pd_, 0.05),
        "brier_chunk": float(brier_score_loss(y, p)), "ece_chunk": ece(y, p),
        "threshold_fp": fp, "threshold_tp": tp, "fpr_threshold": fpr_obs, "fpr_threshold_conservative": fpr_cons,
        "tpr_threshold": tpr_obs,
        "ppv": {pi: (ppv(tpr_obs, fpr_obs, pi), ppv(tpr_obs, fpr_cons, pi)) for pi in (0.01, 0.05, 0.1, 0.3, 0.5)},
        "doc_table": doc,
    }


def plots(pred: pd.DataFrame, summary: dict, out_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    doc = summary["doc_table"]
    y, p = pred["label"].to_numpy(), pred["prob"].to_numpy()

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for lab, yy, ss in (("Abschnitte", y, p), ("Dokumente", doc["label"].to_numpy(), doc["prob"].to_numpy())):
        fpr, tpr, _ = roc_curve(yy, ss)
        ax.plot(fpr, tpr, label=f"{lab} (AUC {roc_auc_score(yy, ss):.3f})")
    ax.plot([0, 1], [0, 1], ls=":", c="grey")
    ax.set(xlabel="Falsch-positiv-Rate", ylabel="Richtig-positiv-Rate", title="ROC (äußere CV)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(out_dir / "roc.png", dpi=150); plt.close(fig)
    files.append("roc.png")

    edges = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p, edges) - 1, 0, 9)
    xs, ys, ns = [], [], []
    for b in range(10):
        if (idx == b).any():
            xs.append(p[idx == b].mean()); ys.append(y[idx == b].mean()); ns.append((idx == b).sum())
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], ls=":", c="grey")
    ax.plot(xs, ys, marker="o")
    for x_, y_, n_ in zip(xs, ys, ns):
        ax.annotate(str(n_), (x_, y_), fontsize=7, xytext=(3, -8), textcoords="offset points")
    ax.set(xlabel="Vorhergesagte Wahrscheinlichkeit", ylabel="Beobachteter KI-Anteil",
           title=f"Reliability-Diagramm (ECE {summary['ece_chunk']:.3f})", xlim=(0, 1), ylim=(0, 1))
    fig.tight_layout(); fig.savefig(out_dir / "reliability.png", dpi=150); plt.close(fig)
    files.append("reliability.png")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.linspace(0, 1, 26)
    ax.hist(p[y == 0], bins=bins, alpha=.6, label="eigene Texte")
    ax.hist(p[y == 1], bins=bins, alpha=.6, label="KI-Texte")
    ax.set(xlabel="KI-Index (Abschnitt)", ylabel="Anzahl")
    ax.legend(); fig.tight_layout(); fig.savefig(out_dir / "verteilung.png", dpi=150); plt.close(fig)
    files.append("verteilung.png")
    return files


def write_report(summary: dict, coefs: pd.Series, files: list[str], out_dir: Path, meta: dict) -> Path:
    s = summary
    f = lambda v: f"{v:.3f}"  # noqa: E731
    lines = [
        "# Validierungsbericht KI-Index", "",
        f"Grundlage sind {s['n_docs_human']} eigene und {s['n_docs_ai']} KI-generierte Dokumente "
        f"mit insgesamt {s['n_chunks']} Abschnitten. Alle Kennwerte stammen aus einer verschachtelten, "
        "nach Dokumenten gruppierten Kreuzvalidierung: Kein Dokument trägt zu dem Modell bei, das es bewertet.",
        f"Gattungen: {', '.join(meta.get('genres', []))}.", "",
        "## Trennschärfe", "",
        "| Ebene | ROC-AUC | 95%-KI (Cluster-Bootstrap) | TPR bei FPR 1 % | TPR bei FPR 5 % |",
        "|---|---|---|---|---|",
        f"| Abschnitt | {f(s['auc_chunk'])} | {f(s['auc_chunk_ci'][0])}–{f(s['auc_chunk_ci'][1])} | "
        f"{f(s['tpr_at_fpr01_chunk'])} | {f(s['tpr_at_fpr05_chunk'])} |",
        f"| Dokument | {f(s['auc_doc'])} | {f(s['auc_doc_ci'][0])}–{f(s['auc_doc_ci'][1])} | "
        f"{f(s['tpr_at_fpr01_doc'])} | {f(s['tpr_at_fpr05_doc'])} |", "",
        "Die TPR-Werte bei fester FPR sind hier nachträglich aus der ROC-Kurve abgelesen und daher "
        "leicht optimistisch. Bei wenigen eigenen Dokumenten ist eine FPR von 1 % zudem nicht auflösbar "
        f"(Auflösung hier: {1 / s['n_docs_human']:.3f}).", "",
        "## Vorab festgelegte Schwelle (Dokumentebene)", "",
        "In jeder äußeren Falte wurde die Schwelle ausschließlich auf den Trainingsdokumenten bestimmt "
        "und dann unverändert auf die Testdokumente angewandt.", "",
        f"Von {s['n_docs_human']} eigenen Dokumenten wurden {s['threshold_fp']} fälschlich markiert "
        f"(FPR {f(s['fpr_threshold'])}); von {s['n_docs_ai']} KI-Dokumenten wurden {s['threshold_tp']} erkannt "
        f"(TPR {f(s['tpr_threshold'])}). Ist kein Fehlalarm aufgetreten, wird für die konservative Schätzung "
        f"die obere 95%-Grenze nach der „Rule of three“ verwendet (FPR ≤ {f(s['fpr_threshold_conservative'])}).", "",
        "| Prävalenz KI-Nutzung | PPV (beobachtete FPR) | PPV (konservative FPR) |", "|---|---|---|",
    ]
    for pi, (a, b) in s["ppv"].items():
        lines.append(f"| {pi:.0%} | {f(a)} | {f(b)} |")
    lines += [
        "", "Der positive prädiktive Wert zeigt, wie stark die Aussagekraft eines positiven Befunds von der "
        "Basisrate abhängt: Bei seltener KI-Nutzung ist ein erheblicher Anteil der Markierungen falsch.", "",
        "## Kalibrierung", "",
        f"Brier-Score {f(s['brier_chunk'])}, Expected Calibration Error {f(s['ece_chunk'])} (10 Klassen).", "",
        "## Gewichte des Gesamtmodells", "",
        "Standardisierte Koeffizienten der logistischen Regression (Logit je Standardabweichung der "
        "eigenen Texte). Positive Werte erhöhen den Index.", "",
        "| Merkmal | β |", "|---|---|",
    ]
    lines += [f"| `{k}` | {v:+.3f} |" for k, v in coefs.items()]
    lines += ["", "## Abbildungen", ""] + [f"![{x}]({x})" for x in files]
    path = out_dir / "bericht.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run(df: pd.DataFrame, out_dir: str | Path, model_kwargs: dict, folds: int = 5, n_boot: int = 1000,
        random_state: int = 0) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = nested_cv(df, model_kwargs, folds, random_state)
    summary = summarize(pred, n_boot)
    full = KIIndex(random_state=random_state, **model_kwargs).fit(df)
    files = plots(pred, summary, out_dir)
    pred.to_csv(out_dir / "oof_vorhersagen.csv", index=False)
    summary["report"] = str(write_report(summary, full.coefficients(), files, out_dir, full.meta))
    return summary
