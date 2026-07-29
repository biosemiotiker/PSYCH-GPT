"""
Encoder Model Sweep: Vollständige Pipeline
===========================================

Führt alle Schritte der Encoder-Modell-Analyse aus:
1. Embedding-Extraktion (E5, XLM-R, GPT-2)
2. Encoding-Modell für alle AAL3-ROIs
3. Statistischer Vergleich
4. Visualisierung

Usage:
    # Vollständige Pipeline (alle Modelle)
    python analysis/run_encoder_pipeline.py --task pieman

    # Nur bestimmte Schritte
    python analysis/run_encoder_pipeline.py --task pieman --step embeddings
    python analysis/run_encoder_pipeline.py --task pieman --step encoding
    python analysis/run_encoder_pipeline.py --task pieman --step stats
    python analysis/run_encoder_pipeline.py --task pieman --step viz

    # Pilot-Modus (nur 1 Subject für schnellen Test)
    python analysis/run_encoder_pipeline.py --task pieman --pilot sub-002
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

# Import der Teilskripte
sys.path.insert(0, 'analysis')

from extract_encoder_embeddings import run_embedding_extraction
from encoding_model_aal3 import run_aal3_encoding
from compare_encoder_models import compare_models
from plot_encoder_comparison import (
    plot_heatmap, plot_delta_bar, plot_scatter,
    plot_brain_map_projection, create_summary_figure, load_all_results
)

ANALYSIS_DIR = "/data/PSYCH-GPT/narrative-dataset/analysis"

MODELS = ["e5", "xlmr", "gpt2"]


def run_pipeline(task: str, pilot: str = None, steps: list = None):
    """
    Führe komplette Encoder-Modell-Pipeline aus.
    """
    print(f"\n{'='*80}")
    print(f"ENCODER MODEL PIPELINE")
    print(f"Task: {task}")
    print(f"Pilot: {pilot if pilot else 'Alle Subjects'}")
    print(f"Schritte: {steps if steps else 'Alle'}")
    print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}\n")

    start_time = time.time()

    if steps is None or 'embeddings' in steps:
        # Schritt 1: Embedding-Extraktion
        print(f"\n{'='*60}")
        print("SCHRITT 1: Embedding-Extraktion")
        print(f"{'='*60}\n")

        for model in MODELS:
            print(f"\n[Modell {model}]")
            try:
                run_embedding_extraction(task=task, model=model, pilot=pilot)
            except Exception as e:
                print(f"[FEHLER] {model}: {e}")
                continue

    if steps is None or 'encoding' in steps:
        # Schritt 2: Encoding-Modell
        print(f"\n{'='*60}")
        print("SCHRITT 2: Encoding-Modell (AAL3)")
        print(f"{'='*60}\n")

        for model in MODELS:
            print(f"\n[Modell {model}]")
            try:
                run_aal3_encoding(task=task, model=model, pilot=pilot)
            except Exception as e:
                print(f"[FEHLER] {model}: {e}")
                continue

    if steps is None or 'stats' in steps:
        # Schritt 3: Statistischer Vergleich
        print(f"\n{'='*60}")
        print("SCHRITT 3: Statistischer Vergleich")
        print(f"{'='*60}\n")

        # E5 vs GPT-2
        try:
            compare_models(task=task, model1="e5", model2="gpt2", n_permutations=1000)
        except Exception as e:
            print(f"[FEHLER] E5 vs GPT-2: {e}")

        # XLM-R vs GPT-2
        try:
            compare_models(task=task, model1="xlmr", model2="gpt2", n_permutations=1000)
        except Exception as e:
            print(f"[FEHLER] XLM-R vs GPT-2: {e}")

    if steps is None or 'viz' in steps:
        # Schritt 4: Visualisierung
        print(f"\n{'='*60}")
        print("SCHRITT 4: Visualisierung")
        print(f"{'='*60}\n")

        # Ergebnisse laden
        results = load_all_results(task)

        if len(results) >= 2:
            # Heatmap
            plot_heatmap(task, results, os.path.join(ANALYSIS_DIR, f"{task}_encoder_heatmap.png"))

            # Delta Bar Plots
            plot_delta_bar(task, results, os.path.join(ANALYSIS_DIR, f"{task}_encoder_delta_e5.png"),
                          encoder="e5", baseline="gpt2")
            plot_delta_bar(task, results, os.path.join(ANALYSIS_DIR, f"{task}_encoder_delta_xlmr.png"),
                          encoder="xlmr", baseline="gpt2")

            # Scatter Plots
            plot_scatter(task, results, os.path.join(ANALYSIS_DIR, f"{task}_encoder_scatter_e5_vs_gpt2.png"),
                        model1="e5", model2="gpt2")
            plot_scatter(task, results, os.path.join(ANALYSIS_DIR, f"{task}_encoder_scatter_xlmr_vs_gpt2.png"),
                        model1="xlmr", model2="gpt2")

            # Brain Map Projections
            plot_brain_map_projection(task, results,
                                     os.path.join(ANALYSIS_DIR, f"{task}_encoder_atlas_e5.png"),
                                     encoder="e5", baseline="gpt2")
            plot_brain_map_projection(task, results,
                                     os.path.join(ANALYSIS_DIR, f"{task}_encoder_atlas_xlmr.png"),
                                     encoder="xlmr", baseline="gpt2")

            # Summary Figure
            create_summary_figure(task, results, os.path.join(ANALYSIS_DIR, f"{task}_encoder_summary.png"))
        else:
            print("[WARNUNG] Nicht genügend Modelle für Visualisierung")

    elapsed = (time.time() - start_time) / 60
    print(f"\n{'='*80}")
    print(f"PIPELINE ABGESCHLOSSEN")
    print(f"Dauer: {elapsed:.1f} Minuten")
    print(f"{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Encoder Model Pipeline: E5/XLM-R vs GPT-2"
    )
    parser.add_argument("--task", type=str, default="pieman",
                       help="Task/Story name")
    parser.add_argument("--pilot", type=str, default=None,
                       help="Subject ID für Pilot-Lauf")
    parser.add_argument("--step", type=str, default=None,
                       choices=["embeddings", "encoding", "stats", "viz"],
                       help="Nur diesen Schritt ausführen")
    parser.add_argument("--models", type=str, nargs="+", default=None,
                       help="Nur diese Modelle verarbeiten")

    args = parser.parse_args()

    # Globales Model-Override
    global MODELS
    if args.models:
        MODELS = args.models

    steps = [args.step] if args.step else None

    run_pipeline(task=args.task, pilot=args.pilot, steps=steps)


if __name__ == "__main__":
    main()
