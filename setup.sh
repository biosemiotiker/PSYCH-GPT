#!/bin/bash
# PSYCH-GPT Setup Script
# Dieses Skript initialisiert das Projektverzeichnis und prüft Abhängigkeiten

set -e

echo "=== PSYCH-GPT Setup ==="

# 1. Verzeichnisstruktur erstellen
echo ""
echo "[1/5] Verzeichnisstruktur prüfen..."
mkdir -p analysis
mkdir -p analysis/logs
mkdir -p analysis/figures
mkdir -p analysis/figures_brain
mkdir -p analysis/figures_spm12
mkdir -p analysis/embeddings

# 2. Umgebungsvariablen testen
echo ""
echo "[2/5] Umgebungsvariablen prüfen..."
echo "  PSYCH_GPT_DATA_ROOT=${PSYCH_GPT_DATA_ROOT:-/data/PSYCH-GPT/narrative-dataset}"
echo "  PSYCH_GPT_ANALYSIS=${PSYCH_GPT_ANALYSIS:-/data/PSYCH-GPT/narrative-dataset/analysis}"
echo "  PSYCH_GPT_ROIS=${PSYCH_GPT_ROIS:-/data/PSYCH-GPT/narrative-dataset/rois}"

# 3. Python-Umgebung prüfen
echo ""
echo "[3/5] Python-Umgebung prüfen..."
python3 --version || { echo "Python 3 nicht gefunden!"; exit 1; }

# 4. Abhängigkeiten prüfen
echo ""
echo "[4/5] Python-Abhängigkeiten prüfen..."
python3 -c "import numpy" 2>/dev/null || { echo "numpy nicht installiert"; pip install numpy; }
python3 -c "import pandas" 2>/dev/null || { echo "pandas nicht installiert"; pip install pandas; }
python3 -c "import scipy" 2>/dev/null || { echo "scipy nicht installiert"; pip install scipy; }
python3 -c "import sklearn" 2>/dev/null || { echo "scikit-learn nicht installiert"; pip install scikit-learn; }
python3 -c "import torch" 2>/dev/null || { echo "torch nicht installiert"; pip install torch; }
python3 -c "import nibabel" 2>/dev/null || { echo "nibabel nicht installiert"; pip install nibabel; }
python3 -c "import matplotlib" 2>/dev/null || { echo "matplotlib nicht installiert"; pip install matplotlib; }

# 5. HuggingFace Transformers cache vorwarmen (optional)
echo ""
echo "[5/5] Transformers cache prüfen..."
python3 -c "from transformers import AutoTokenizer, AutoModel; print('transformers OK')" 2>/dev/null || \
    { echo "transformers nicht installiert"; pip install transformers; }

echo ""
echo "=== Setup abgeschlossen ==="
echo ""
echo "Nächste Schritte:"
echo "  1. Python-Script ausführen: python analysis/encoding_model_roi.py --task pieman --pilot sub-002"
echo "  2. SLURM-Job absenden: sbatch scripts/slurm_encoder_analysis.sh"
echo ""
echo "Dokumentation:"
echo "  - README.md: Hauptdokumentation"
echo "  - narrative-dataset/CLAUDE.md: Narrative Dataset Details"
echo "  - Studienplan.md: Studienprotokoll"
