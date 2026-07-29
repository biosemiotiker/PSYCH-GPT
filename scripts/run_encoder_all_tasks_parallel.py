#!/usr/bin/env python3
"""
Complete E5/XLM-R Brain Score Computation (Alle 19 Stories)
===========================================================================
Sequenzielle Batch-Verarbeitung mit Ressourcen-Limiting.
Startet nach erfolgreichem Test mit 'forgot'.
"""

import os
import sys
import json
import time
import subprocess
from pathlib import Path
from datetime import datetime

# Config (mit Umgebungsvariablen für Portabilität)
_BASE_DIR = os.environ.get("PSYCH_GPT_DATA_ROOT", "/data/PSYCH-GPT/narrative-dataset")
BASE_DIR = _BASE_DIR
ANALYSIS_DIR = os.environ.get("PSYCH_GPT_ANALYSIS", f"{BASE_DIR}/analysis")
EMBEDDINGS_DIR = f"{ANALYSIS_DIR}/embeddings"
LOG_DIR = os.environ.get("PSYCH_GPT_LOGS", f"{BASE_DIR}/logs")

os.makedirs(LOG_DIR, exist_ok=True)
os.chdir(BASE_DIR)

# Load all tasks
_TASK_META = os.environ.get("PSYCH_GPT_TASK_META", f"{BASE_DIR}/narratives/code/task_meta.json")
with open(_TASK_META) as f:
    ALL_TASKS = sorted(json.load(f).keys())

print(f"[CONFIG] {len(ALL_TASKS)} Stories: {', '.join(ALL_TASKS)}\n")

def brain_score_exists(task: str, model: str) -> bool:
    """Check if brain scores JSON already exists."""
    patterns = {
        "e5": f"{ANALYSIS_DIR}/{task}_aal3_brainscores_multilingual_e5_large.json",
        "xlmr": f"{ANALYSIS_DIR}/{task}_aal3_brainscores_xlm_r_large.json",
        "gpt2": f"{ANALYSIS_DIR}/{task}_aal3_brainscores_gpt_2_xl_l8.json",
    }
    return os.path.exists(patterns.get(model, ""))

def embeddings_exist(task: str, model: str) -> bool:
    """Check if embeddings exist."""
    return os.path.exists(f"{EMBEDDINGS_DIR}/{task}_{model}_layer8_utterance_embeds.npy")

def run_encoding_model(task: str, model: str) -> bool:
    """Run encoding_model_aal3.py with resource limits."""

    if brain_score_exists(task, model):
        print(f"  [{task}/{model}] ✓ Brain Scores exist, SKIP")
        return True

    if not embeddings_exist(task, model):
        print(f"  [{task}/{model}] ✗ Embeddings missing, SKIP")
        return False

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = f"{LOG_DIR}/encoder_{task}_{model}_{timestamp}.log"

    print(f"  [{task}/{model}] Starting...", end=" ", flush=True)

    cmd = [
        "taskset", "-c", "0-3",
        "nice", "-n", "19",
        "python3", "analysis/encoding_model_aal3.py",
        "--task", task,
        "--model", model,
        "--pca-dim", "50",
        "--folds", "3"
    ]

    try:
        result = subprocess.run(
            cmd,
            stdout=open(log_file, 'w'),
            stderr=subprocess.STDOUT,
            timeout=120 * 60  # 120 min timeout
        )

        if result.returncode == 0:
            size = os.path.getsize(log_file) / 1024
            print(f"✓ ({size:.0f} KB log)")
            return True
        else:
            print(f"✗ (exit code {result.returncode})")
            return False

    except subprocess.TimeoutExpired:
        print("✗ (timeout)")
        return False
    except Exception as e:
        print(f"✗ ({e})")
        return False

def cache_reset():
    """Reset system cache."""
    try:
        os.system("sync && echo 3 > /proc/sys/vm/drop_caches 2>/dev/null")
    except:
        pass

def main():
    print("=" * 70)
    print("ENCODER MODEL BRAIN SCORE COMPUTATION (All Tasks)")
    print("=" * 70)
    print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    stats = {"total": 0, "success": 0, "failed": 0}

    # Priority: forgot first (test), then rest
    priority = ["forgot"]
    rest = [t for t in ALL_TASKS if t != "forgot"]
    tasks_to_run = priority + rest

    start_time = time.time()

    for task in tasks_to_run:
        print(f"\n{'─' * 70}")
        print(f"Task: {task}")
        print(f"{'─' * 70}")

        # Per task: E5 → XLM-R → GPT-2
        for model in ["e5", "xlmr", "gpt2"]:
            stats["total"] += 1

            if run_encoding_model(task, model):
                stats["success"] += 1
            else:
                stats["failed"] += 1

            # Cache reset between models
            if model != "gpt2":
                print(f"  [cache reset] 10s pause...", end=" ", flush=True)
                time.sleep(10)
                cache_reset()
                print("done")

        # Longer pause between tasks
        print(f"  [cooling down] 30s pause...", end=" ", flush=True)
        time.sleep(30)
        cache_reset()
        print("done")

    duration = int(time.time() - start_time)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total:     {stats['total']} tasks")
    print(f"Success:   {stats['success']}")
    print(f"Failed:    {stats['failed']}")
    print(f"Duration:  {duration // 3600}h {(duration % 3600) // 60}m {duration % 60}s")

    # Count results
    done = sum(1 for t in ALL_TASKS if brain_score_exists(t, "e5"))
    print(f"\nStories with E5 results: {done}/{len(ALL_TASKS)}")

    if stats['failed'] == 0:
        print("\n✓ All tasks successful!")
        return 0
    else:
        print(f"\n✗ {stats['failed']} tasks failed")
        return 1

if __name__ == "__main__":
    sys.exit(main())
