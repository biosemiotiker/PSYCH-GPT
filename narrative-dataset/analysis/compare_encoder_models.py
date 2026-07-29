"""
Statistischer Vergleich: Encoder-Modelle vs. GPT-2 Layer 8
===========================================================

Vergleicht Brain Scores zwischen Modellen über alle AAL3-ROIs:
- Paired t-Test (E5 vs. GPT-2, XLM-R vs. GPT-2)
- Cohen's d Effect Size
- FDR-Korrektur für multiple Tests
- Permutation-Test für globale Signifikanz

Input: analysis/{task}_aal3_brainscores_*.json
Output: analysis/{task}_model_comparison_stats.json

Usage:
    python analysis/compare_encoder_models.py --task pieman
"""

import argparse
import json
import os
import sys
import warnings
from collections import defaultdict

import numpy as np
from scipy import stats
from scipy.stats import ttest_rel, norm

warnings.filterwarnings("ignore", category=FutureWarning)

ANALYSIS_DIR = "/data/PSYCH-GPT/narrative-dataset/analysis"

MODEL_NAMES = {
    "e5": "Multilingual-E5-large",
    "xlmr": "XLM-R-large",
    "gpt2": "GPT-2-XL-L8",
}


def load_model_results(task: str, model: str) -> dict:
    """Lade Brain Score Ergebnisse für ein Modell."""
    model_key = MODEL_NAMES[model].lower().replace(' ', '_').replace('-', '_')
    json_path = os.path.join(ANALYSIS_DIR, f"{task}_aal3_brainscores_{model_key}.json")

    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Ergebnisse nicht gefunden: {json_path}")

    with open(json_path, 'r') as f:
        return json.load(f)


def paired_ttest(model1_scores: dict, model2_scores: dict,
                 roi_name: str) -> tuple:
    """
    Paired t-Test für eine ROI zwischen zwei Modellen.

    Verwendet die per-subject scores für gepaarten Vergleich.
    """
    scores1 = model1_scores[roi_name].get("scores", [])
    scores2 = model2_scores[roi_name].get("scores", [])

    if len(scores1) < 1 or len(scores2) < 1:
        return None, None, None

    # Gleiche Anzahl Subjects benötigt
    n_min = min(len(scores1), len(scores2))
    scores1 = scores1[:n_min]
    scores2 = scores2[:n_min]

    # Bei n>=3: Paired t-test, sonst deskriptiv
    if n_min >= 3:
        t_stat, p_val = ttest_rel(scores1, scores2)
        return t_stat, p_val, n_min
    else:
        # Bei n=1 oder n=2: Keine inferentiellen Tests möglich
        return 0.0, 1.0, n_min


def cohens_d_paired(x: np.ndarray, y: np.ndarray) -> float:
    """
    Berechne Cohen's d für gepaarte Stichproben.

    d = mean_diff / std_diff
    """
    diff = np.array(x) - np.array(y)
    if len(diff) < 2:
        return 0.0

    mean_diff = np.mean(diff)
    std_diff = np.std(diff, ddof=1)

    if std_diff < 1e-10:
        return 0.0

    return mean_diff / std_diff


def fdrcorrection(p_values: list, alpha: float = 0.05):
    """
    Benjamini-Hochberg FDR-Korrektur für multiple Tests.

    Returns
    -------
    q_values : list - FDR-korrigierte p-values
    significant : list - bool, ob ROI signifikant nach FDR
    """
    from statsmodels.stats.multitest import fdrcorrection
    p_values = np.array(p_values)
    significant, q_values = fdrcorrection(p_values, alpha=alpha)
    return q_values.tolist(), significant.tolist()


def permutation_test(model1_scores: dict, model2_scores: dict,
                     n_permutations: int = 1000, seed: int = 42) -> dict:
    """
    Permutation-Test für globale Signifikanz des Modellvergleichs.

    Nullhypothese: Kein Unterschied zwischen Modellen im Mittel über alle ROIs.

    Returns
    -------
    observed_diff : float - beobachtete mittlere Differenz
    p_value : float - Permutation p-value
    perm_distribution : list - Verteilung der permuted diffs
    """
    np.random.seed(seed)

    # Beobachtete mittlere Differenz über alle ROIs
    all_diffs = []
    for roi_name in model1_scores.keys():
        if roi_name not in model2_scores:
            continue

        scores1 = model1_scores[roi_name].get("scores", [])
        scores2 = model2_scores[roi_name].get("scores", [])

        if len(scores1) > 0 and len(scores2) > 0:
            diff = np.mean(scores1) - np.mean(scores2)
            all_diffs.append(diff)

    observed_diff = np.mean(all_diffs)

    # Permutation: Labels zufällig tauschen
    perm_diffs = []
    for _ in range(n_permutations):
        permuted_diffs = []
        for roi_name in model1_scores.keys():
            if roi_name not in model2_scores:
                continue

            scores1 = model1_scores[roi_name].get("scores", [])
            scores2 = model2_scores[roi_name].get("scores", [])

            if len(scores1) > 0 and len(scores2) > 0:
                # Zufällig tauschen mit 50% Wahrscheinlichkeit
                if np.random.random() < 0.5:
                    scores1, scores2 = scores2, scores1

                diff = np.mean(scores1) - np.mean(scores2)
                permuted_diffs.append(diff)

        perm_diffs.append(np.mean(permuted_diffs))

    # p-value: Anteil der Permutationen mit größerer Differenz
    p_value = np.mean(np.abs(perm_diffs) >= np.abs(observed_diff))

    return {
        "observed_diff": observed_diff,
        "p_value": p_value,
        "n_permutations": n_permutations,
    }


def compare_models(task: str, model1: str, model2: str,
                   n_permutations: int = 1000) -> dict:
    """
    Führe vollständigen statistischen Vergleich zwischen zwei Modellen durch.
    """
    print(f"\n{'='*80}")
    print(f"Modellvergleich: {MODEL_NAMES[model1]} vs {MODEL_NAMES[model2]}")
    print(f"Task: {task}")
    print(f"{'='*80}\n")

    # Daten laden
    print("[1] Lade Ergebnisse...")
    try:
        data1 = load_model_results(task, model1)
        data2 = load_model_results(task, model2)
    except FileNotFoundError as e:
        print(f"[FEHLER] {e}")
        return None

    scores1 = data1.get("roi_brainscores", {})
    scores2 = data2.get("roi_brainscores", {})

    n_rois = len(scores1)
    print(f"    Modell 1: {data1.get('model', model1)} - {len(scores1)} ROIs")
    print(f"    Modell 2: {data2.get('model', model2)} - {len(scores2)} ROIs")
    print(f"    Gemeinsame ROIs: {len(set(scores1.keys()) & set(scores2.keys()))}\n")

    # Pro ROI: t-Test, Cohen's d
    print("[2] Berechne ROI-wise Statistiken...")
    roi_stats = {}
    p_values = []

    for roi_name in scores1.keys():
        if roi_name not in scores2:
            continue

        # Mittelwerte
        mean1 = scores1[roi_name].get("mean_r", 0)
        mean2 = scores2[roi_name].get("mean_r", 0)
        diff = mean1 - mean2

        # Cohen's d (funktioniert auch bei n=1 mit mean-basierten Werten)
        s1 = scores1[roi_name].get("scores", [])
        s2 = scores2[roi_name].get("scores", [])

        if len(s1) > 0 and len(s2) > 0:
            # Bei n=1: Verwende means für Effektstärke
            if len(s1) == 1 or len(s2) == 1:
                # "Pseudo" Cohen's d basierend auf Mittelwertdifferenz
                pooled_std = np.sqrt((np.std(s1)**2 + np.std(s2)**2) / 2) if len(s1) > 1 or len(s2) > 1 else 0.1
                d = diff / pooled_std if pooled_std > 0.001 else 0.0
            else:
                d = cohens_d_paired(s1[:len(s2)], s2)
        else:
            d = 0.0

        # Paired t-test (nur bei n>=3 signifikant)
        t_stat, p_val, nsubj = paired_ttest(scores1, scores2, roi_name)

        if nsubj >= 1:
            roi_stats[roi_name] = {
                "mean_1": mean1,
                "mean_2": mean2,
                "diff": diff,
                "t_stat": t_stat if t_stat is not None else 0.0,
                "p_value": p_val if p_val is not None else 1.0,
                "cohens_d": d,
                "n_subjects": nsubj,
            }
            if p_val is not None:
                p_values.append(p_val)

    print(f"    {len(roi_stats)} ROIs mit Statistiken\n")

    # FDR-Korrektur
    print("[3] FDR-Korrektur für multiple Tests...")
    if len(p_values) > 0:
        q_values, significant = fdrcorrection(p_values, alpha=0.05)

        # Zu ROI-Stats hinzufügen
        p_idx = 0
        for roi_name in roi_stats.keys():
            roi_stats[roi_name]["q_value"] = q_values[p_idx]
            roi_stats[roi_name]["significant_fdr"] = significant[p_idx]
            p_idx += 1

        n_significant = sum(significant)
        print(f"    Signifikante ROIs (FDR q<0.05): {n_significant}/{len(p_values)}\n")
    else:
        print("    Keine p-values für FDR\n")

    # Permutation-Test
    print(f"[4] Permutation-Test ({n_permutations} Iterationen)...")
    perm_result = permutation_test(scores1, scores2, n_permutations)
    print(f"    Beobachtete Differenz: {perm_result['observed_diff']:.6f}")
    print(f"    p-Wert: {perm_result['p_value']:.4f}\n")

    # Globale Summary
    print("[5] Summary...")
    all_diffs = [s["diff"] for s in roi_stats.values()]
    all_ds = [s["cohens_d"] for s in roi_stats.values()]

    summary = {
        "n_rois": len(roi_stats),
        "mean_diff": np.mean(all_diffs),
        "std_diff": np.std(all_diffs),
        "mean_cohens_d": np.mean(all_ds),
        "n_positive_diff": sum(1 for d in all_diffs if d > 0),
        "n_negative_diff": sum(1 for d in all_diffs if d < 0),
    }

    print(f"    Mittlere Differenz ({MODEL_NAMES[model1]} - {MODEL_NAMES[model2]}): "
          f"{summary['mean_diff']:.4f}")
    print(f"    Mittlere Effect Size (Cohen's d): {summary['mean_cohens_d']:.4f}")
    print(f"    ROIs mit {MODEL_NAMES[model1]} > {MODEL_NAMES[model2]}: "
          f"{summary['n_positive_diff']}/{summary['n_rois']}\n")

    # Ergebnisse zusammenstellen
    results = {
        "task": task,
        "model1": MODEL_NAMES[model1],
        "model2": MODEL_NAMES[model2],
        "roi_statistics": roi_stats,
        "permutation_test": perm_result,
        "summary": summary,
    }

    # Speichern
    output_path = os.path.join(
        ANALYSIS_DIR,
        f"{task}_model_comparison_{model1}_vs_{model2}_stats.json"
    )

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"[6] Ergebnisse gespeichert: {output_path}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Statistischer Vergleich von Encoder-Modellen"
    )
    parser.add_argument("--task", type=str, default="pieman",
                       help="Task/Story name")
    parser.add_argument("--model1", type=str, default="e5",
                       choices=["e5", "xlmr", "gpt2"],
                       help="Erstes Modell")
    parser.add_argument("--model2", type=str, default="gpt2",
                       choices=["e5", "xlmr", "gpt2"],
                       help="Zweites Modell")
    parser.add_argument("--permutations", type=int, default=1000,
                       help="Anzahl Permutationen für Signifikanztest")

    args = parser.parse_args()

    compare_models(
        task=args.task,
        model1=args.model1,
        model2=args.model2,
        n_permutations=args.permutations
    )


if __name__ == "__main__":
    main()
