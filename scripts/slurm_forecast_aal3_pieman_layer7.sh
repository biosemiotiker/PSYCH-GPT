#!/bin/bash
# ============================================================
# SLURM Array Job: Forecast Score (AAL3) — pieman layer-7
# Ausführung: sbatch scripts/slurm_forecast_aal3_pieman_layer7.sh
# ============================================================

#SBATCH --partition=all
#SBATCH --job-name=forecast_aal3_l7
#SBATCH --time=600
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=10000
#SBATCH --array=1-82
#SBATCH --output=logs/slurm_forecast_aal3_layer7_%A_%a.log

# ── Setup ────────────────────────────────────────────────────
PYTHON=/home/olivergrimm/miniconda3/bin/python
WORKDIR=/data/PSYCH-GPT/narrative-dataset

cd "$WORKDIR" || { echo "ERROR: Cannot cd to $WORKDIR"; exit 1; }

# Subject ID aus Array-Index (1 → sub-001, 82 → sub-082)
printf -v SUBJ_NUM "%03d" "$SLURM_ARRAY_TASK_ID"
SUBJECT="sub-${SUBJ_NUM}"

# Output-Datei (Layer-7 spezifisch)
OUTPUT_JSON="analysis/pieman_forecast_score_roi_model-gpt2_layer-7_atlas-aal3_${SUBJECT}.json"

echo "========================================"
echo "Job:      $SLURM_JOB_ID (Array: $SLURM_ARRAY_TASK_ID)"
echo "Subject:  $SUBJECT"
echo "Layer:    7"
echo "Output:   $OUTPUT_JSON"
echo "Start:    $(date)"
echo "========================================"

# Schon fertig? Dann überspringen
if [ -f "$OUTPUT_JSON" ]; then
    echo "Output already exists — skipping $SUBJECT"
    exit 0
fi

# ── Analyse starten ─────────────────────────────────────────
export MPLBACKEND=Agg

$PYTHON analysis/forecast_score_roi.py \
    --task pieman \
    --atlas aal3 \
    --layer 7 \
    --pilot "$SUBJECT" \
    --d-range="-5,15" \
    --n-folds 2 \
    --n-pca 10 \
    --output-suffix "_${SUBJECT}"

EXIT_CODE=$?

echo "========================================"
echo "End:      $(date)"
echo "Status:   $EXIT_CODE"
echo "========================================"

exit $EXIT_CODE
