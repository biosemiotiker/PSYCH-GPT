#!/bin/bash
# ============================================================
# SLURM Array Job: Phonem-RSA (Phase A2+A3) — alle Stories × Probanden
# Ausführung: sbatch scripts/slurm_phoneme_rsa.sh
#
# Läuft 2 Phasen pro Subject×Story:
#   1. phoneme_glm.py  → β-Maps nach analysis/phoneme_betas/{story}/{subject}/
#   2. phoneme_rsa.py  → NDI + RDM, gespeichert als JSON
#
# Array-Design: Story × Subject flachgedrückt
#   Für pieman: 82 Subjekte → ARRAY=1-82
#   Für alle 26 Stories: 26×~75 = ~1950 Jobs → zu viel für 1 Run
#   Empfehlung: pro Story ein Array-Job, z.B.:
#     STORY=pieman sbatch scripts/slurm_phoneme_rsa.sh
# ============================================================

#SBATCH --partition=all
#SBATCH --job-name=phoneme_rsa
#SBATCH --time=120
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=12000
#SBATCH --array=1-82
#SBATCH --output=logs/slurm_phoneme_rsa_%A_%a.log

# ── Setup ────────────────────────────────────────────────────
PYTHON=/home/olivergrimm/miniconda3/bin/python
WORKDIR=/data/PSYCH-GPT/narrative-dataset
STORY="${STORY:-pieman}"

cd "$WORKDIR" || { echo "ERROR: Cannot cd to $WORKDIR"; exit 1; }

printf -v SUBJ_NUM "%03d" "$SLURM_ARRAY_TASK_ID"
SUBJECT="sub-${SUBJ_NUM}"
BETA_OUT="analysis/phoneme_betas/${STORY}/${SUBJECT}/phoneme_labels.txt"
RSA_OUT="analysis/phoneme_rsa_results/${STORY}_${SUBJECT}_rsa.json"

echo "========================================"
echo "Job:      $SLURM_JOB_ID (Array: $SLURM_ARRAY_TASK_ID)"
echo "Subject:  $SUBJECT  Story: $STORY"
echo "Start:    $(date)"
echo "========================================"

export MPLBACKEND=Agg

# ── Phase 1: GLM → β-Maps ────────────────────────────────────
if [ -f "$BETA_OUT" ]; then
    echo "[skip GLM] β-Maps already exist for $SUBJECT"
else
    echo "[GLM] Running phoneme_glm.py..."
    $PYTHON analysis/phoneme_glm.py --story "$STORY" --subject "$SUBJECT"
    if [ $? -ne 0 ]; then
        echo "ERROR: GLM failed for $SUBJECT"
        exit 1
    fi
fi

# ── Phase 2: RSA → RDM + NDI ─────────────────────────────────
if [ -f "$RSA_OUT" ]; then
    echo "[skip RSA] RSA results already exist for $SUBJECT"
else
    echo "[RSA] Running phoneme_rsa.py..."
    $PYTHON analysis/phoneme_rsa.py --story "$STORY" --subject "$SUBJECT" --save-json
    if [ $? -ne 0 ]; then
        echo "ERROR: RSA failed for $SUBJECT"
        exit 1
    fi
fi

echo "========================================"
echo "End:      $(date)"
echo "========================================"
exit 0
