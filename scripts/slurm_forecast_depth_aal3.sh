#!/bin/bash
# ============================================================
# SLURM Array Job: Forecast Depth AAL3 Layer-Sweep — alle Tasks
#
# Array-Index → Task-Mapping:
#   1=21styear  2=black  3=bronx  4=forgot  5=lucy
#   6=merlin    7=notthefallintact  8=pieman  9=piemanpni
#   10=prettymouth  11=shapesphysical  12=shapessocial
#   13=sherlock  14=slumlordreach  15=tunnel
#
# Ausführung:
#   sbatch scripts/slurm_forecast_depth_aal3.sh
#   sbatch --array=1-3 scripts/slurm_forecast_depth_aal3.sh  # nur 3 Tasks
# ============================================================

#SBATCH --partition=all
#SBATCH --job-name=fc_depth_aal3
#SBATCH --time=480
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=12000
#SBATCH --array=1-15
#SBATCH --output=logs/slurm_forecast_depth_aal3_%A_%a.log

# ── Task-Mapping ─────────────────────────────────────────────
TASKS=(
    ""              # Index 0 (unused)
    "21styear"      # 1
    "black"         # 2
    "bronx"         # 3
    "forgot"        # 4
    "lucy"          # 5
    "merlin"        # 6
    "notthefallintact" # 7
    "pieman"        # 8
    "piemanpni"     # 9
    "prettymouth"   # 10
    "shapesphysical" # 11
    "shapessocial"  # 12
    "sherlock"      # 13
    "slumlordreach" # 14
    "tunnel"        # 15
)

TASK="${TASKS[$SLURM_ARRAY_TASK_ID]}"

# ── Setup ────────────────────────────────────────────────────
PYTHON=/home/olivergrimm/miniconda3/bin/python
WORKDIR=/data/PSYCH-GPT/narrative-dataset
OUTPUT_JSON="analysis/${TASK}_forecast_depth_aal3_pythia-1.4b_d-8.json"

cd "$WORKDIR" || { echo "ERROR: Cannot cd to $WORKDIR"; exit 1; }

echo "========================================"
echo "Job:    $SLURM_JOB_ID (Array: $SLURM_ARRAY_TASK_ID)"
echo "Task:   $TASK"
echo "Output: $OUTPUT_JSON"
echo "Start:  $(date)"
echo "========================================"

# Bereits fertig?
if [ -f "$OUTPUT_JSON" ]; then
    echo "Output already exists — skipping $TASK"
    exit 0
fi

export MPLBACKEND=Agg

$PYTHON analysis/forecast_depth_aal3.py \
    --task "$TASK" \
    --d 8 \
    --layers "0,24" \
    --w 7 \
    --n-pca 20

EXIT_CODE=$?

echo "========================================"
echo "End:    $(date)"
echo "Status: $EXIT_CODE"
echo "========================================"

exit $EXIT_CODE
