#!/usr/bin/env python3
"""
E5-large Full Pipeline: Embeddings → AAL3 Brainscores → Comparison vs. GPT-2
===========================================================================

Orchestriert die komplette E5-large Analyse für alle 15 Tasks:
1. Embedding-Extraktion (fehlende Tasks)
2. AAL3 Brainscore Berechnung (fehlende Tasks)
3. Statistischer Vergleich E5 vs. GPT-2
4. Visualisierung

Usage:
    python analysis/run_e5_full_pipeline.py              # Alle Schritte
    python analysis/run_e5_full_pipeline.py --step 1     # Nur Embeddings
    python analysis/run_e5_full_pipeline.py --step 2     # Nur Brainscores
    python analysis/run_e5_full_pipeline.py --skip-embed  # Skip Embeddings (falls vorhanden)
"""

import os
import sys
import json
import subprocess
from pathlib import Path
from datetime import datetime
from collections import defaultdict

PYTHON = '/home/olivergrimm/miniconda3/bin/python'
WORKDIR = '/data/PSYCH-GPT/narrative-dataset'
ANALYSIS_DIR = os.path.join(WORKDIR, 'analysis')
EMBED_DIR = os.path.join(ANALYSIS_DIR, 'embeddings')
TASK_META_FILE = os.path.join(WORKDIR, 'narratives/code/task_meta.json')

# Alle 15 Tasks
with open(TASK_META_FILE) as f:
    TASKS = list(json.load(f).keys())

MODELS = ['e5', 'gpt2']


def get_missing_embeddings():
    """Bestimme welche (task, model) Embeddings noch fehlen."""
    missing = []

    for task in TASKS:
        for model in MODELS:
            embed_file = os.path.join(EMBED_DIR, f'{task}_{model}_layer8_utterance_embeds.npy')
            if not os.path.exists(embed_file):
                missing.append((task, model))

    return missing


def get_missing_brainscores():
    """Bestimme welche (task, model) AAL3 Brainscores noch fehlen."""
    missing = []

    for task in TASKS:
        # E5
        e5_file = os.path.join(ANALYSIS_DIR, f'{task}_aal3_brainscores_multilingual_e5_large.json')
        if not os.path.exists(e5_file):
            missing.append((task, 'e5'))

        # GPT-2
        gpt2_file = os.path.join(ANALYSIS_DIR, f'{task}_aal3_brainscores_gpt_2_xl_l8.json')
        if not os.path.exists(gpt2_file):
            missing.append((task, 'gpt2'))

    return missing


def run_command(cmd, description):
    """Führe einen Befehl aus und logge den Output."""
    print(f"\n[RUN] {description}")
    print(f"      {' '.join(cmd[:3])}...")

    try:
        result = subprocess.run(
            cmd,
            cwd=WORKDIR,
            capture_output=True,
            text=True,
            timeout=1800  # 30 min timeout
        )

        if result.returncode == 0:
            print(f"      ✅ SUCCESS")
            return True
        else:
            print(f"      ❌ FAILED (exit {result.returncode})")
            if result.stderr:
                lines = result.stderr.split('\n')
                for line in lines[-5:]:
                    if line.strip():
                        print(f"         {line}")
            return False

    except subprocess.TimeoutExpired:
        print(f"      ❌ TIMEOUT (30 min)")
        return False
    except Exception as e:
        print(f"      ❌ EXCEPTION: {e}")
        return False


def main():
    import argparse

    parser = argparse.ArgumentParser(description='E5-large Full Pipeline')
    parser.add_argument('--step', type=int, default=0,
                       help='Spezifischer Schritt (1=embed, 2=brainscore, 3=stats, 4=viz, 0=all)')
    parser.add_argument('--skip-embed', action='store_true',
                       help='Skip Embedding-Extraktion (nur Brainscore+)')
    parser.add_argument('--task', type=str, default=None,
                       help='Nur diesen Task verarbeiten (debug)')

    args = parser.parse_args()

    print("=" * 80)
    print("E5-LARGE FULL PIPELINE")
    print("=" * 80)
    print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Tasks: {len(TASKS)}")
    print(f"Modelle: {MODELS}")
    print()

    tasks_to_run = [args.task] if args.task else TASKS

    # =====================================================================
    # SCHRITT 1: EMBEDDING-EXTRAKTION
    # =====================================================================

    if (args.step == 0 or args.step == 1) and not args.skip_embed:
        print("\n" + "=" * 80)
        print("SCHRITT 1: EMBEDDING-EXTRAKTION")
        print("=" * 80)

        missing = get_missing_embeddings()
        missing = [(t, m) for t, m in missing if t in tasks_to_run]

        if missing:
            print(f"\nFehlende Embeddings: {len(missing)}")
            for task, model in missing[:10]:
                print(f"  {task:20} {model}")
            if len(missing) > 10:
                print(f"  ... und {len(missing) - 10} weitere")

            success_count = 0
            for task, model in missing:
                cmd = [
                    PYTHON, 'analysis/extract_encoder_embeddings.py',
                    '--task', task,
                    '--model', model
                ]
                if run_command(cmd, f'Embeddings: {task} ({model})'):
                    success_count += 1

            print(f"\nEmbeddings komplett: {success_count}/{len(missing)}")
        else:
            print("\n✅ Alle Embeddings vorhanden, überspringen")

    # =====================================================================
    # SCHRITT 2: AAL3 BRAINSCORES
    # =====================================================================

    if args.step == 0 or args.step == 2:
        print("\n" + "=" * 80)
        print("SCHRITT 2: AAL3 BRAINSCORES")
        print("=" * 80)

        missing = get_missing_brainscores()
        missing = [(t, m) for t, m in missing if t in tasks_to_run]

        if missing:
            print(f"\nFehlende Brainscores: {len(missing)}")
            for task, model in missing[:10]:
                print(f"  {task:20} {model}")
            if len(missing) > 10:
                print(f"  ... und {len(missing) - 10} weitere")

            success_count = 0
            for task, model in missing:
                cmd = [
                    PYTHON, 'analysis/encoding_model_aal3.py',
                    '--task', task,
                    '--model', model,
                    '--pca-dim', '50'  # Konsistent mit vorhandenen Analysen
                ]
                if run_command(cmd, f'Brainscore: {task} ({model})'):
                    success_count += 1

            print(f"\nBrainscores komplett: {success_count}/{len(missing)}")
        else:
            print("\n✅ Alle Brainscores vorhanden, überspringen")

    # =====================================================================
    # SCHRITT 3: STATISTISCHER VERGLEICH E5 vs. GPT-2
    # =====================================================================

    if args.step == 0 or args.step == 3:
        print("\n" + "=" * 80)
        print("SCHRITT 3: STATISTISCHER VERGLEICH")
        print("=" * 80)

        # Prüfe welche Tasks beide Brainscores haben
        tasks_with_both = []
        for task in tasks_to_run:
            e5_file = os.path.join(ANALYSIS_DIR, f'{task}_aal3_brainscores_multilingual_e5_large.json')
            gpt2_file = os.path.join(ANALYSIS_DIR, f'{task}_aal3_brainscores_gpt_2_xl_l8.json')

            if os.path.exists(e5_file) and os.path.exists(gpt2_file):
                tasks_with_both.append(task)

        if tasks_with_both:
            print(f"\nVergleiche E5 vs. GPT-2 für {len(tasks_with_both)} Tasks")

            success_count = 0
            for task in tasks_with_both:
                # Prüfe ob Vergleich bereits existiert
                stats_file = os.path.join(ANALYSIS_DIR, f'{task}_model_comparison_e5_vs_gpt2_stats.json')
                if os.path.exists(stats_file):
                    print(f"[SKIP] {task} — Vergleich bereits vorhanden")
                    success_count += 1
                    continue

                cmd = [
                    PYTHON, 'analysis/compare_encoder_models.py',
                    '--task', task,
                    '--model1', 'e5',
                    '--model2', 'gpt2',
                    '--permutations', '1000'
                ]
                if run_command(cmd, f'Vergleich: {task}'):
                    success_count += 1

            print(f"\nVergleiche komplett: {success_count}/{len(tasks_with_both)}")
        else:
            print("\n⚠️  Keine Tasks mit beiden Brainscores vorhanden")

    # =====================================================================
    # SCHRITT 4: VISUALISIERUNG
    # =====================================================================

    if args.step == 0 or args.step == 4:
        print("\n" + "=" * 80)
        print("SCHRITT 4: VISUALISIERUNG")
        print("=" * 80)

        # Prüfe welche Tasks beide Brainscores + Vergleich haben
        tasks_for_viz = []
        for task in tasks_to_run:
            e5_file = os.path.join(ANALYSIS_DIR, f'{task}_aal3_brainscores_multilingual_e5_large.json')
            gpt2_file = os.path.join(ANALYSIS_DIR, f'{task}_aal3_brainscores_gpt_2_xl_l8.json')
            stats_file = os.path.join(ANALYSIS_DIR, f'{task}_model_comparison_e5_vs_gpt2_stats.json')

            if os.path.exists(e5_file) and os.path.exists(gpt2_file) and os.path.exists(stats_file):
                tasks_for_viz.append(task)

        if tasks_for_viz:
            print(f"\nVisualisiere {len(tasks_for_viz)} Tasks")

            success_count = 0
            for task in tasks_for_viz:
                cmd = [
                    PYTHON, 'analysis/run_encoder_pipeline.py',
                    '--task', task,
                    '--step', 'viz'
                ]
                if run_command(cmd, f'Visualisierung: {task}'):
                    success_count += 1

            print(f"\nVisualisierungen komplett: {success_count}/{len(tasks_for_viz)}")
        else:
            print("\n⚠️  Keine Tasks mit vollständigen Ergebnissen für Vizualisierung")

    # =====================================================================
    # FINALE STATISTIK
    # =====================================================================

    print("\n" + "=" * 80)
    print("FINALE STATISTIK")
    print("=" * 80)

    n_e5_embed = len([1 for t in TASKS if os.path.exists(os.path.join(EMBED_DIR, f'{t}_e5_layer8_utterance_embeds.npy'))])
    n_e5_brain = len([1 for t in TASKS if os.path.exists(os.path.join(ANALYSIS_DIR, f'{t}_aal3_brainscores_multilingual_e5_large.json'))])
    n_gpt2_embed = len([1 for t in TASKS if os.path.exists(os.path.join(EMBED_DIR, f'{t}_gpt2_layer8_utterance_embeds.npy'))])
    n_gpt2_brain = len([1 for t in TASKS if os.path.exists(os.path.join(ANALYSIS_DIR, f'{t}_aal3_brainscores_gpt_2_xl_l8.json'))])
    n_stats = len([1 for t in TASKS if os.path.exists(os.path.join(ANALYSIS_DIR, f'{t}_model_comparison_e5_vs_gpt2_stats.json'))])

    print()
    print(f"E5 Embeddings:      {n_e5_embed:2}/15 ✓")
    print(f"E5 Brainscores:     {n_e5_brain:2}/15 ✓")
    print(f"GPT-2 Embeddings:   {n_gpt2_embed:2}/15 ✓")
    print(f"GPT-2 Brainscores:  {n_gpt2_brain:2}/15 ✓")
    print(f"Vergleiche E5-GPT2: {n_stats:2}/15 ✓")
    print()

    if n_e5_brain == 15 and n_gpt2_brain == 15 and n_stats == 15:
        print("✅ PIPELINE KOMPLETT!")
        print("\nNächste Schritte:")
        print("  1. Aggregiere Vergleichsergebnisse in Cross-Task-Tabelle")
        print("  2. python3 analysis/plot_encoder_summary.py (falls existiert)")
    else:
        print(f"⏳ Noch {15 - n_e5_brain} E5-Brainscores, {15 - n_gpt2_brain} GPT-2-Brainscores, {15 - n_stats} Vergleiche ausstehend")

    print(f"\nEnde: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)


if __name__ == '__main__':
    main()
