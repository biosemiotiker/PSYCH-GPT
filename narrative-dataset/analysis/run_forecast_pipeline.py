"""
Forecast Score Pipeline Orchestration
======================================

Runs the complete Caucheteux et al. (2023) analysis pipeline:
  Phase 1: forecast_score_roi.py — compute F^(d) for various lags
  Phase 2: forecast_depth_roi.py — compute F^(d) for various GPT-2 layers
  Phase 3: plot_forecast_score.py — visualize results

Usage:
  python analysis/run_forecast_pipeline.py \
    --tasks "pieman,lucy,sherlock" \
    --model gpt2 --layer 8 \
    --d-range "-10,30" --w 7
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def run_command(cmd: list, description: str) -> bool:
    """Run a subprocess command and report status."""
    print(f"\n{'='*80}")
    print(f"{description}")
    print(f"{'='*80}")
    print(f"Command: {' '.join(cmd)}\n")

    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\n[ERROR] {description} failed (exit code {result.returncode})")
        return False
    print(f"\n[✓] {description} complete")
    return True


def run_pipeline(tasks: list, model: str = "gpt2", layer: int = 8,
                d_range: str = "-10,30", w: int = 7,
                pilot: str | None = None, skip_depth: bool = False):
    """Run complete forecast analysis pipeline."""
    print(f"\n{'#'*80}")
    print(f"# Forecast Score Pipeline")
    print(f"#{'─'*78}")
    print(f"# Tasks: {', '.join(tasks)}")
    print(f"# Model: {model}, Layer: {layer}")
    print(f"# Forecast distance d: {d_range}, window w: {w}")
    if pilot:
        print(f"# Pilot mode: {pilot}")
    if skip_depth:
        print(f"# Skipping depth analysis")
    print(f"{'#'*80}\n")

    analysis_dir = Path("analysis")

    # Phase 1: Forecast Distance (d*)
    for task in tasks:
        cmd = [
            sys.executable, str(analysis_dir / "forecast_score_roi.py"),
            "--task", task,
            "--model", model,
            "--layer", str(layer),
            "--d-range", d_range,
            "--w", str(w),
        ]
        if pilot:
            cmd.extend(["--pilot", pilot])

        description = f"Phase 1: Forecast Distance — {task}"
        if not run_command(cmd, description):
            print(f"[WARN] Skipping subsequent phases for {task}")
            continue

        # Phase 2: Forecast Depth (k*) [optional]
        if not skip_depth:
            # Extract a representative d value (e.g., 8 if in range)
            d_min, d_max = map(int, d_range.split(','))
            d_for_depth = 8 if d_min <= 8 <= d_max else d_min

            cmd_depth = [
                sys.executable, str(analysis_dir / "forecast_depth_roi.py"),
                "--task", task,
                "--model", model,
                "--d", str(d_for_depth),
                "--layers", "0,12",
                "--w", str(w),
            ]
            if pilot:
                cmd_depth.extend(["--pilot", pilot])

            description = f"Phase 2: Forecast Depth (d={d_for_depth}) — {task}"
            run_command(cmd_depth, description)

        # Phase 3: Visualization
        cmd_plot = [
            sys.executable, str(analysis_dir / "plot_forecast_score.py"),
            "--task", task,
            "--model", model,
            "--layer", str(layer),
            "--d-list", str(d_for_depth) if not skip_depth else "8",
        ]

        description = f"Phase 3: Visualization — {task}"
        run_command(cmd_plot, description)

    print(f"\n{'#'*80}")
    print(f"# Pipeline complete ✓")
    print(f"{'#'*80}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="pieman",
                       help="Comma-separated task names (default: pieman)")
    parser.add_argument("--model", default="gpt2", help="Language model")
    parser.add_argument("--layer", type=int, default=8, help="Transformer layer")
    parser.add_argument("--d-range", default="-10,30",
                       help="d_min,d_max (e.g., '-10,30')")
    parser.add_argument("--w", type=int, default=7, help="Window width")
    parser.add_argument("--pilot", help="Pilot subject ID (e.g., sub-002)")
    parser.add_argument("--skip-depth", action="store_true",
                       help="Skip forecast depth analysis (phase 2)")

    args = parser.parse_args()

    task_list = [t.strip() for t in args.tasks.split(',')]

    run_pipeline(
        tasks=task_list,
        model=args.model,
        layer=args.layer,
        d_range=args.d_range,
        w=args.w,
        pilot=args.pilot,
        skip_depth=args.skip_depth,
    )
