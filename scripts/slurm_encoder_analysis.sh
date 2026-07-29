#!/bin/bash
#SBATCH --job-name=encoder_analysis
#SBATCH --output=/data/PSYCH-GPT/narrative-dataset/logs/encoder_analysis_%j.out
#SBATCH --error=/data/PSYCH-GPT/narrative-dataset/logs/encoder_analysis_%j.err
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --partition=normal
#SBATCH --constraint=cpu

# ══════════════════════════════════════════════════════════════════════════════
# Encoder Model Analysis: E5/XLM-R vs GPT-2 Layer 8
# ══════════════════════════════════════════════════════════════════════════════
#
# Usage:
#   sbatch scripts/slurm_encoder_analysis.sh
#
# Oder mit Parametern:
#   sbatch --array=1-28 scripts/slurm_encoder_analysis.sh
#
# ══════════════════════════════════════════════════════════════════════════════

set -e

# Basismverzeichnis
BASE_DIR="/data/PSYCH-GPT/narrative-dataset"
cd "${BASE_DIR}"

# Task-Liste (alle 28 Stories)
TASKS=(
    "pieman" "black" "bronx" "class" "easy" "following" "gauch"
    "good" "guess" "jack" "key" "luck" "memory" "merlin"
    "noise" "numbers" "orchestra" "prejudice" "recall"
    "sherlock" "silicon" "skeptic" "slow" "space"
    "stent" "tunnel" "wherever" "words"
)

# Wenn Array-Job, nur eine Task verarbeiten
if [[ -n "${SLURM_ARRAY_TASK_ID}" ]]; then
    TASK_IDX=$((SLURM_ARRAY_TASK_ID - 1))
    TASK="${TASKS[TASK_IDX]}"
    echo "SLURM Array Task ${SLURM_ARRAY_TASK_ID}: Verarbeite ${TASK}"
else
    # Kein Array-Job: Alle Tasks verarbeiten oder erste Task
    TASK="pieman"
    echo "Verarbeite ${TASK} (Single-Job)"
fi

# Python-Umgebung laden
# (Anpassen je nach Cluster-Konfiguration)
module load python/3.12 2>/dev/null || true
source /opt/miniconda/etc/profile/conda.sh 2>/dev/null || true
conda activate psych-gpt 2>/dev/null || true

# MPLBACKEND für headless Rendering
export MPLBACKEND=Agg

# ══════════════════════════════════════════════════════════════════════════════
# Schritt 1: Embedding-Extraktion
# ══════════════════════════════════════════════════════════════════════════════

echo ""
echo "=============================================================================="
echo "SCHRITT 1: Embedding-Extraktion für ${TASK}"
echo "=============================================================================="
echo ""

# E5-large
echo "[E5-large] Start..."
python analysis/extract_encoder_embeddings.py \
    --task "${TASK}" \
    --model e5

# XLM-R-large
echo ""
echo "[XLM-R-large] Start..."
python analysis/extract_encoder_embeddings.py \
    --task "${TASK}" \
    --model xlmr

# GPT-2-XL Layer 8
echo ""
echo "[GPT-2-XL Layer 8] Start..."
python analysis/extract_encoder_embeddings.py \
    --task "${TASK}" \
    --model gpt2

# ══════════════════════════════════════════════════════════════════════════════
# Schritt 2: Encoding-Modell für AAL3-Atlas
# ══════════════════════════════════════════════════════════════════════════════

echo ""
echo "=============================================================================="
echo "SCHRITT 2: Encoding-Modell (AAL3-Atlas) für ${TASK}"
echo "=============================================================================="
echo ""

# Alle Modelle verarbeiten
echo "[Encoding-Modell] Alle Modelle..."
python analysis/encoding_model_aal3.py \
    --task "${TASK}" \
    --model all \
    --pca-dim 100 \
    --folds 5

# ══════════════════════════════════════════════════════════════════════════════
# Schritt 3: Statistischer Vergleich
# ══════════════════════════════════════════════════════════════════════════════

echo ""
echo "=============================================================================="
echo "SCHRITT 3: Statistischer Vergleich"
echo "=============================================================================="
echo ""

# E5 vs GPT-2
echo "[Vergleich] E5 vs GPT-2..."
python analysis/compare_encoder_models.py \
    --task "${TASK}" \
    --model1 e5 \
    --model2 gpt2 \
    --permutations 1000

# XLM-R vs GPT-2
echo ""
echo "[Vergleich] XLM-R vs GPT-2..."
python analysis/compare_encoder_models.py \
    --task "${TASK}" \
    --model1 xlmr \
    --model2 gpt2 \
    --permutations 1000

# ══════════════════════════════════════════════════════════════════════════════
# Schritt 4: Visualisierung
# ══════════════════════════════════════════════════════════════════════════════

echo ""
echo "=============================================================================="
echo "SCHRITT 4: Visualisierung"
echo "=============================================================================="
echo ""

echo "[Visualisierung] Erstelle Plots..."
python analysis/plot_encoder_comparison.py \
    --task "${TASK}" \
    --all

echo ""
echo "=============================================================================="
echo "FERTIG: ${TASK}"
echo "=============================================================================="
echo ""
echo "Ergebnisse:"
ls -lh analysis/${TASK}_aal3_brainscores_*.json
ls -lh analysis/${TASK}_model_comparison_*.json
ls -lh analysis/encoder_comparison_${TASK}_*.png
