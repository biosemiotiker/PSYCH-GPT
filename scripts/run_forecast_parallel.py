#!/usr/bin/env python3
"""
Lokaler Parallel-Runner: Forecast Score AAL3 — pieman, alle Probanden

Verwendung:
    python scripts/run_forecast_parallel.py                  # auto: 20 Worker
    python scripts/run_forecast_parallel.py --workers 10
    python scripts/run_forecast_parallel.py --dry-run        # nur anzeigen, nicht starten
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

# WORKDIR: Base directory for the project (can be overridden via PSYCH_GPT_DATA_ROOT)
_BASE_DIR = os.environ.get("PSYCH_GPT_DATA_ROOT", Path(__file__).parent.parent)
WORKDIR = Path(_BASE_DIR)
if not (WORKDIR / "narratives").exists() and not (WORKDIR / "analysis").exists():
    WORKDIR = Path(__file__).parent.parent

PYTHON   = os.environ.get("PSYCH_GPT_PYTHON", "python")
ANALYSIS = WORKDIR / "analysis"
LOG_DIR  = WORKDIR / "logs"
TASK_META = WORKDIR / "narratives/code/task_meta.json"


def get_subjects():
    with open(TASK_META) as f:
        meta = json.load(f)
    return sorted(meta["pieman"].keys())


def output_exists(subject):
    fn = ANALYSIS / f"pieman_forecast_score_roi_model-gpt2_layer-8_atlas-aal3_{subject}.json"
    if not fn.exists():
        return False
    try:
        with open(fn) as f:
            d = json.load(f)
        return len(d.get("forecast_scores", {})) > 0
    except Exception:
        return False


def run_subject(subject):
    """Startet einen Forecast-Lauf für einen Probanden. Gibt (subject, exit_code, duration) zurück."""
    log_fn = LOG_DIR / f"forecast_aal3_{subject}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    cmd = [
        PYTHON, "analysis/forecast_score_roi.py",
        "--task", "pieman",
        "--atlas", "aal3",
        "--pilot", subject,
        "--d-range=-5,15",
        "--n-folds", "2",
        "--n-pca", "10",
        "--output-suffix", f"_{subject}",
    ]
    t0 = time.time()
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    with open(log_fn, "w") as log_fh:
        proc = subprocess.run(
            cmd,
            cwd=str(WORKDIR),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            env=env,
        )
    duration = time.time() - t0
    return subject, proc.returncode, duration, str(log_fn)


def print_progress(done, running, pending, failed, total, start_time):
    elapsed = time.time() - start_time
    pct = 100 * done / total if total else 0
    bar_w = 35
    filled = int(bar_w * done / total) if total else 0
    bar = "█" * filled + "░" * (bar_w - filled)
    eta_str = ""
    if done > 0:
        rate = done / elapsed        # subjects/sec
        remaining = pending + len(running)
        eta_sec = remaining / rate if rate > 0 else 0
        eta_h, eta_m = int(eta_sec // 3600), int((eta_sec % 3600) // 60)
        eta_str = f"  ETA ~{eta_h}h{eta_m:02d}m"
    elapsed_h, elapsed_m = int(elapsed // 3600), int((elapsed % 3600) // 60)

    print(f"\r  [{bar}] {done}/{total} ({pct:.0f}%)  "
          f"Laufend:{len(running)}  Fehler:{len(failed)}  "
          f"Zeit:{elapsed_h}h{elapsed_m:02d}m{eta_str}    ",
          end="", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=20,
                        help="Anzahl paralleler Jobs (default: 20)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Nur anzeigen, nicht starten")
    args = parser.parse_args()

    LOG_DIR.mkdir(exist_ok=True)
    subjects = get_subjects()

    # Bereits fertige überspringen
    todo = [s for s in subjects if not output_exists(s)]
    skipped = len(subjects) - len(todo)

    print(f"\n  Forecast Score AAL3 — pieman")
    print(f"  {'='*50}")
    print(f"  Gesamt:     {len(subjects)} Probanden")
    print(f"  Bereits OK: {skipped}")
    print(f"  Zu starten: {len(todo)}")
    print(f"  Worker:     {args.workers}")
    print(f"  {'='*50}")

    if not todo:
        print("  Alle fertig!")
        return

    if args.dry_run:
        print("\n  [DRY-RUN] Würde starten:")
        for s in todo:
            print(f"    {s}")
        return

    print(f"\n  Starte {len(todo)} Jobs mit {args.workers} Workers...\n")

    done_list, failed_list, running_set = [], [], set()
    start_time = time.time()

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_subject, s): s for s in todo}
        running_set = set(todo)

        for future in as_completed(futures):
            subject = futures[future]
            running_set.discard(subject)
            try:
                subj, exit_code, duration, log_fn = future.result()
                h, m = int(duration // 3600), int((duration % 3600) // 60)
                if exit_code == 0:
                    done_list.append(subj)
                    status = f"\033[32mOK\033[0m"
                else:
                    failed_list.append(subj)
                    status = f"\033[31mFEHLER (exit {exit_code})\033[0m"
                print(f"\n  {subj}  {status}  ({h}h{m:02d}m)  Log: {Path(log_fn).name}")
            except Exception as e:
                failed_list.append(subject)
                print(f"\n  {subject}  \033[31mEXCEPTION: {e}\033[0m")

            print_progress(len(done_list), running_set, todo, failed_list, len(todo), start_time)

    elapsed = time.time() - start_time
    elapsed_h, elapsed_m = int(elapsed // 3600), int((elapsed % 3600) // 60)

    print(f"\n\n  {'='*50}")
    print(f"  FERTIG in {elapsed_h}h{elapsed_m:02d}m")
    print(f"  Erfolgreich: {len(done_list)}/{len(todo)}")
    if failed_list:
        print(f"  Fehlgeschlagen: {', '.join(failed_list)}")
    print(f"  {'='*50}\n")


if __name__ == "__main__":
    main()
