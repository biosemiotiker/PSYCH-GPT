#!/bin/bash
#SBATCH --job-name=pythia_aal3_subj
#SBATCH --output=/data/PSYCH-GPT/narrative-dataset/logs/pythia_aal3_subj_%A_%a.out
#SBATCH --error=/data/PSYCH-GPT/narrative-dataset/logs/pythia_aal3_subj_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --partition=all
#SBATCH --array=1-15

# ══════════════════════════════════════════════════════════════════════════════
# Re-run Pythia-1.4B AAL3 encoding (layers 1-23) for one task, now with
# per-subject ID logging (encoding_model_aal3.py modified to write
# "subjects" alongside "scores" in roi_brainscores).
#
# Usage: sbatch scripts/slurm_pythia_aal3_subjects_sweep.sh
# ══════════════════════════════════════════════════════════════════════════════

set -e

BASE_DIR="/data/PSYCH-GPT/narrative-dataset"
cd "${BASE_DIR}"

TASKS=(
    "pieman" "lucy" "slumlordreach" "notthefallintact" "merlin" "sherlock"
    "black" "bronx" "forgot" "21styear" "tunnel" "piemanpni" "prettymouth"
    "shapesphysical" "shapessocial"
)

TASK_IDX=$((SLURM_ARRAY_TASK_ID - 1))
TASK="${TASKS[TASK_IDX]}"
echo "SLURM Array Task ${SLURM_ARRAY_TASK_ID}: ${TASK}"

module load python/3.12 2>/dev/null || true
source /opt/miniconda/etc/profile/conda.sh 2>/dev/null || true
conda activate psych-gpt 2>/dev/null || true

export MPLBACKEND=Agg

for L in $(seq 1 23); do
    LAYER_PADDED=$(printf "%02d" "$L")
    OUT_JSON="analysis/${TASK}_aal3_brainscores_eleutherai_pythia_1.4b_layer${LAYER_PADDED}.json"

    # Skip if already re-run (contains "subjects" key)
    if python3 -c "
import json,sys
d=json.load(open('${OUT_JSON}'))
roi=next(iter(d['roi_brainscores'].values()))
sys.exit(0 if 'subjects' in roi else 1)
" 2>/dev/null; then
        echo "[SKIP] ${TASK} layer ${L} already has subject IDs"
        continue
    fi

    echo "=== ${TASK} layer ${L} ==="
    python analysis/encoding_model_aal3.py \
        --task "${TASK}" --model pythia --layer "${L}" --pca-dim 50 --folds 5
done

echo "DONE: ${TASK}"
