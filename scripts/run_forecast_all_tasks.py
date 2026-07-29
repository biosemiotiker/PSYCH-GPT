#!/usr/bin/env python3
"""
Parallel Forecast Score runner for multiple tasks (AAL3 atlas).

Runs forecast_score_roi.py for each subject of each task sequentially
(tasks one-by-one, subjects in parallel within each task).

Usage:
    python scripts/run_forecast_all_tasks.py                        # all 14 tasks
    python scripts/run_forecast_all_tasks.py --tasks lucy,black     # specific tasks
    python scripts/run_forecast_all_tasks.py --workers 25 --dry-run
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

WORKDIR  = Path(__file__).parent.parent
PYTHON   = "/home/olivergrimm/miniconda3/bin/python"
ANALYSIS = WORKDIR / "analysis"
LOG_DIR  = WORKDIR / "logs"
TASK_META = WORKDIR / "narratives/code/task_meta.json"

# Tasks with align.csv (pieman already done)
ALL_TASKS = [
    "lucy", "black", "bronx", "forgot", "merlin",
    "notthefallintact", "piemanpni", "prettymouth",
    "shapesphysical", "shapessocial", "sherlock",
    "slumlordreach", "tunnel", "21styear",
]


def get_subjects(task):
    with open(TASK_META) as f:
        meta = json.load(f)
    if task not in meta:
        print(f"  [WARN] Task '{task}' not in task_meta.json — skipping")
        return []
    return sorted(meta[task].keys())


def output_exists(task, subject):
    fn = ANALYSIS / f"{task}_forecast_score_roi_model-gpt2_layer-8_atlas-aal3_{subject}.json"
    if not fn.exists():
        return False
    try:
        with open(fn) as f:
            d = json.load(f)
        return len(d.get("forecast_scores", {})) > 0
    except Exception:
        return False


def run_subject(task, subject):
    """Run forecast for one subject of one task. Returns (task, subject, exit_code, duration)."""
    log_fn = LOG_DIR / f"forecast_aal3_{task}_{subject}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    cmd = [
        PYTHON, "analysis/forecast_score_roi.py",
        "--task", task,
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
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    with open(log_fn, "w") as log_fh:
        proc = subprocess.run(
            cmd, cwd=str(WORKDIR),
            stdout=log_fh, stderr=subprocess.STDOUT, env=env,
        )
    duration = time.time() - t0
    return task, subject, proc.returncode, duration, str(log_fn)


def print_progress(done, total, failed, task, start_time):
    elapsed = time.time() - start_time
    pct = 100 * done / total if total else 0
    bar_w = 35
    filled = int(bar_w * done / total) if total else 0
    bar = "█" * filled + "░" * (bar_w - filled)
    eta_str = ""
    if done > 0:
        rate = done / elapsed
        remaining = total - done
        eta_sec = remaining / rate if rate > 0 else 0
        eta_h, eta_m = int(eta_sec // 3600), int((eta_sec % 3600) // 60)
        eta_str = f"  ETA ~{eta_h}h{eta_m:02d}m"
    elapsed_h, elapsed_m = int(elapsed // 3600), int((elapsed % 3600) // 60)
    print(f"\r  [{bar}] {done}/{total} ({pct:.0f}%)  "
          f"Fehler:{len(failed)}  Zeit:{elapsed_h}h{elapsed_m:02d}m{eta_str}    ",
          end="", flush=True)


def run_task(task, workers, dry_run):
    """Run forecast for all subjects of one task."""
    subjects = get_subjects(task)
    if not subjects:
        return 0, 0

    # Check for align.csv
    align_path = WORKDIR / f"narratives/stimuli/gentle/{task}/align.csv"
    if not align_path.exists():
        print(f"  [SKIP] {task}: no align.csv")
        return 0, 0

    todo = [s for s in subjects if not output_exists(task, s)]
    skipped = len(subjects) - len(todo)

    print(f"\n  ── {task} ──")
    print(f"  Subjects: {len(subjects)} total, {skipped} already done, {len(todo)} to run")

    if not todo:
        print("  All done!")
        return len(subjects), 0

    if dry_run:
        print(f"  [DRY-RUN] Would run: {', '.join(todo[:5])}{'...' if len(todo)>5 else ''}")
        return 0, 0

    done_list, failed_list = [], []
    start_time = time.time()

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_subject, task, s): s for s in todo}

        for future in as_completed(futures):
            subject = futures[future]
            try:
                _, subj, exit_code, duration, log_fn = future.result()
                h, m = int(duration // 3600), int((duration % 3600) // 60)
                if exit_code == 0:
                    done_list.append(subj)
                    status = f"\033[32mOK\033[0m"
                else:
                    failed_list.append(subj)
                    status = f"\033[31mFAIL (exit {exit_code})\033[0m"
                print(f"\n  {subj}  {status}  ({h}h{m:02d}m)  {Path(log_fn).name}")
            except Exception as e:
                failed_list.append(subject)
                print(f"\n  {subject}  \033[31mEXCEPTION: {e}\033[0m")
            print_progress(len(done_list), len(todo), failed_list, task, start_time)

    elapsed = time.time() - start_time
    elapsed_h, elapsed_m = int(elapsed // 3600), int((elapsed % 3600) // 60)
    print(f"\n  {task} done: {len(done_list)}/{len(todo)} OK, "
          f"{len(failed_list)} failed, {elapsed_h}h{elapsed_m:02d}m")
    return len(done_list), len(failed_list)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=str, default=None,
                        help="Comma-separated task list (default: all 14)")
    parser.add_argument("--workers", type=int, default=20,
                        help="Parallel workers per task (default: 20)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would run without executing")
    args = parser.parse_args()

    tasks = args.tasks.split(",") if args.tasks else ALL_TASKS
    LOG_DIR.mkdir(exist_ok=True)

    print(f"\n  Forecast Score AAL3 — Multi-Task Runner")
    print(f"  {'='*55}")
    print(f"  Tasks:   {len(tasks)}")
    print(f"  Workers: {args.workers}")
    print(f"  {'='*55}")

    total_done, total_failed = 0, 0
    global_start = time.time()

    for task in tasks:
        done, failed = run_task(task, args.workers, args.dry_run)
        total_done += done
        total_failed += failed

    elapsed = time.time() - global_start
    elapsed_h, elapsed_m = int(elapsed // 3600), int((elapsed % 3600) // 60)
    print(f"\n  {'='*55}")
    print(f"  ALL TASKS COMPLETE")
    print(f"  Total OK: {total_done}, Total failed: {total_failed}")
    print(f"  Total time: {elapsed_h}h{elapsed_m:02d}m")
    print(f"  {'='*55}\n")


if __name__ == "__main__":
    main()
