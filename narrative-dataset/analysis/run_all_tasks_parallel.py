#!/usr/bin/env python3
"""
Parallel computation of Layer-7 and Layer-8 forecast scores across all tasks.
Processes all 1,157 remaining jobs (task × layer × subject combinations).
Uses 80 parallel workers; ~5 days total wall-clock time.
"""

import os
import sys
import json
import subprocess
from pathlib import Path
from datetime import datetime
from joblib import Parallel, delayed
from tqdm import tqdm

WORKDIR = '/data/PSYCH-GPT/narrative-dataset'
PYTHON = sys.executable
OUTPUT_DIR = os.path.join(WORKDIR, 'analysis')
TASK_META = os.path.join(WORKDIR, 'narratives/code/task_meta.json')

LAYERS = [7, 8]
N_JOBS = 40

def load_task_meta():
    """Load task_meta.json to get subject lists."""
    with open(TASK_META) as f:
        return json.load(f)

def run_forecast_for_job(task, layer, subject):
    """Run forecast_score_roi.py for a single (task, layer, subject) triplet."""
    output_json = os.path.join(
        OUTPUT_DIR,
        f'{task}_forecast_score_roi_model-gpt2_layer-{layer}_atlas-aal3_{subject}.json'
    )

    # Skip if already exists
    if os.path.exists(output_json):
        file_size = os.path.getsize(output_json)
        return (task, layer, subject, 'exists', f'{file_size} bytes', None)

    try:
        # threadpoolctl wrapper limits all thread pools (incl. scipy_openblas64)
        # before the script imports numpy/scipy; sys.argv is shifted so argparse
        # sees the correct arguments starting at index 1
        wrapper = (
            "import threadpoolctl; threadpoolctl.threadpool_limits(2); "
            "import runpy, sys; sys.argv = sys.argv[1:]; "
            "runpy.run_path(sys.argv[0], run_name='__main__')"
        )
        cmd = [
            PYTHON, '-c', wrapper,
            'analysis/forecast_score_roi.py',
            '--task', task,
            '--atlas', 'aal3',
            '--layer', str(layer),
            '--pilot', subject,
            '--d-range=-5,15',
            '--n-folds', '2',
            '--n-pca', '10',
            '--output-suffix', f'_{subject}'
        ]

        # Set environment
        env = os.environ.copy()
        env['MPLBACKEND'] = 'Agg'
        env['OMP_NUM_THREADS'] = '1'
        env['MKL_NUM_THREADS'] = '1'
        env['OPENBLAS_NUM_THREADS'] = '1'
        env['NUMEXPR_NUM_THREADS'] = '1'
        env['BLIS_NUM_THREADS'] = '1'

        result = subprocess.run(
            cmd,
            cwd=WORKDIR,
            capture_output=True,
            text=True,
            timeout=1800,  # 30 min per job
            env=env
        )

        if result.returncode == 0:
            if os.path.exists(output_json):
                file_size = os.path.getsize(output_json)
                return (task, layer, subject, 'success', f'{file_size} bytes', None)
            else:
                return (task, layer, subject, 'failed', 'no output file', result.stderr[-200:] if result.stderr else None)
        else:
            return (task, layer, subject, 'error', f'exit {result.returncode}', result.stderr[-200:] if result.stderr else None)

    except subprocess.TimeoutExpired:
        return (task, layer, subject, 'timeout', 'exceeded 30 min', None)
    except Exception as e:
        return (task, layer, subject, 'exception', str(type(e).__name__), str(e)[-100:])

def main():
    print("=" * 80)
    print("Parallel Layer-7 & Layer-8 Forecast Score Computation — All Tasks")
    print("=" * 80)

    # Load task metadata
    task_meta = load_task_meta()
    print(f"Loaded {len(task_meta)} tasks from {TASK_META}")

    # Build job list
    jobs = []
    for task, subjects in task_meta.items():
        for layer in LAYERS:
            for subject in subjects:
                jobs.append((task, layer, subject))

    print(f"Total jobs: {len(jobs)}")
    print(f"Parallel workers: {N_JOBS}")
    print(f"Estimated batches: {(len(jobs) + N_JOBS - 1) // N_JOBS}")
    print(f"Estimated wall time: ~{7.6 * ((len(jobs) + N_JOBS - 1) // N_JOBS):.1f} hours")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    # Run in parallel
    results = Parallel(n_jobs=N_JOBS, backend='loky', verbose=1)(
        delayed(run_forecast_for_job)(task, layer, subject)
        for task, layer, subject in jobs
    )

    # Summarize results
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)

    status_counts = {}
    failures = []

    for task, layer, subject, status, detail, error in results:
        status_counts[status] = status_counts.get(status, 0) + 1

        if status not in ['success', 'exists']:
            failures.append((task, layer, subject, status, detail))

    # Print failures
    if failures:
        print(f"\nFailed jobs ({len(failures)}):")
        for task, layer, subject, status, detail in failures[:20]:
            print(f"  {task:20} L{layer} {subject:12} — {status} ({detail})")
        if len(failures) > 20:
            print(f"  ... and {len(failures) - 20} more")

    # Print summary
    print(f"\nTotal: {len(results)}")
    for status, count in sorted(status_counts.items()):
        pct = (count / len(results) * 100)
        print(f"  {status}: {count} ({pct:.1f}%)")

    # Check if complete
    completed = sum(1 for s, st, _, _, _, _ in results if st in ['success', 'exists'])
    print(f"\nCompleted: {completed}/{len(results)}")

    if completed == len(results):
        print("\n✅ All jobs complete! Next steps:")
        print("  1. python3 analysis/aggregate_all_tasks_layers.py")
        print("  2. python3 analysis/group_level_forecast_task_dummy.py")
        print("  3. python3 analysis/plot_subcortex_significance.py")

    print(f"\nEnd time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

if __name__ == '__main__':
    main()
