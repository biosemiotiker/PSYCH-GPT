#!/usr/bin/env python3
"""
run_full_layer_sweep.py
=======================
Wrapper script: Führt encoding_model_voxelwise.py für Layer 1–24 aus.

- Loopt über alle 24 Layer
- Ruft für jeden Layer auf:
    python encoding_model_voxelwise.py --task pieman --model EleutherAI/pythia-1.4b --layer L --no-perm --save-subjects
- Prüft ob pieman_voxelwise_model-EleutherAI_pythia-1.4b_layer-L_subjects_r.nii.gz existiert (Skip-Logik)
- Loggt Erfolg/Fehler pro Layer in svc_run.log
- Bei Layer-Fehler: weiter mit nächstem (kein Abbruch)
- Am Ende: Zusammenfassung der erfolgreichen/fehlgeschlagenen Layer

Outputs:
  - svc_run.log (Statuslog)
  - pieman_voxelwise_model-*_layer-L_subjects_r.nii.gz (pro Layer)
"""

import os
import sys
import subprocess
import datetime
from pathlib import Path

# ────────────────────────────────────────────────────────────────────────────────────
# Konfiguration
# ────────────────────────────────────────────────────────────────────────────────────

ANALYSIS_DIR = Path("/data/PSYCH-GPT/narrative-dataset/analysis")
LOG_FILE = ANALYSIS_DIR / "svc_run.log"

TASK = "pieman"
MODEL = "EleutherAI/pythia-1.4b"
LAYERS = list(range(1, 25))  # 1-24

SCRIPT = ANALYSIS_DIR / "encoding_model_voxelwise.py"

# ────────────────────────────────────────────────────────────────────────────────────
# Logging utilities
# ────────────────────────────────────────────────────────────────────────────────────

def log_msg(msg: str, level: str = "INFO"):
    """Write log message to file and stdout."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_line = f"[{timestamp}] [{level}] {msg}"
    print(log_line)
    with open(LOG_FILE, "a") as f:
        f.write(log_line + "\n")

# ────────────────────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────────────────────

def main():
    log_msg("=" * 80)
    log_msg("LAYER SWEEP: Layers 1–24 (encoding_model_voxelwise.py)")
    log_msg("=" * 80)

    if not SCRIPT.exists():
        log_msg(f"ERROR: Script not found: {SCRIPT}", level="ERROR")
        sys.exit(1)

    os.chdir(ANALYSIS_DIR)

    successful_layers = []
    failed_layers = []
    skipped_layers = []

    for layer_idx, layer in enumerate(LAYERS, start=1):
        log_msg("")
        log_msg(f"[{layer_idx}/{len(LAYERS)}] Layer {layer}")

        # Expected output file
        model_clean = MODEL.replace("/", "_")
        output_file = ANALYSIS_DIR / f"{TASK}_voxelwise_model-{model_clean}_layer-{layer}_subjects_r.nii.gz"

        # Skip if already exists
        if output_file.exists():
            log_msg(f"  → Output file exists: {output_file.name} (SKIP)", level="INFO")
            skipped_layers.append(layer)
            continue

        # Run command
        cmd = [
            "python", str(SCRIPT),
            "--task", TASK,
            "--model", MODEL,
            "--layer", str(layer),
            "--no-perm",
            "--save-subjects"
        ]

        log_msg(f"  → Running: {' '.join(cmd)}")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=3600  # 1 hour timeout
            )

            if result.returncode == 0:
                log_msg(f"  → ✓ Layer {layer} completed successfully", level="INFO")

                # Verify output
                if output_file.exists():
                    size_mb = output_file.stat().st_size / 1e6
                    log_msg(f"  → Output verified: {output_file.name} ({size_mb:.1f} MB)")
                    successful_layers.append(layer)
                else:
                    log_msg(f"  → ✗ ERROR: Output file not found after execution", level="ERROR")
                    failed_layers.append(layer)
            else:
                log_msg(f"  → ✗ Layer {layer} FAILED (returncode={result.returncode})", level="ERROR")
                if result.stderr:
                    log_msg(f"  → stderr: {result.stderr[:500]}", level="ERROR")
                failed_layers.append(layer)

        except subprocess.TimeoutExpired:
            log_msg(f"  → ✗ Layer {layer} TIMEOUT (>3600s)", level="ERROR")
            failed_layers.append(layer)
        except Exception as e:
            log_msg(f"  → ✗ Layer {layer} EXCEPTION: {str(e)}", level="ERROR")
            failed_layers.append(layer)

    # ────────────────────────────────────────────────────────────────────────────────────
    # Summary
    # ────────────────────────────────────────────────────────────────────────────────────

    log_msg("")
    log_msg("=" * 80)
    log_msg("SUMMARY")
    log_msg("=" * 80)
    log_msg(f"Total layers: {len(LAYERS)}")
    log_msg(f"  Successful: {len(successful_layers)} {successful_layers}")
    log_msg(f"  Failed: {len(failed_layers)} {failed_layers}")
    log_msg(f"  Skipped (already done): {len(skipped_layers)} {skipped_layers}")
    log_msg("")

    if failed_layers:
        log_msg(f"FAILED LAYERS (needs re-run): {failed_layers}", level="WARN")

    if successful_layers or skipped_layers:
        log_msg(f"Ready for next step: prepare_layer_comparison_spm.py", level="INFO")

    log_msg("=" * 80)

if __name__ == "__main__":
    main()
