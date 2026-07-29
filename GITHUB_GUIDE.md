# PSYCH-GPT GitHub Repository Guide

## Repository Structure

```
PSYCH-GPT/
├── README.md                 # Diese Datei
├── setup.sh                  # Einrichtungsskript
├── requirements.txt          # Python-Abhängigkeiten
├── LICENSE                   # MIT License
├── narrative-dataset/        # Hauptanalyse-Code
│   ├── analysis/            # Python-Skripte
│   │   ├── encoding_model_roi.py
│   │   ├── forecast_score_roi.py
│   │   ├── encoding_model_aal3.py
│   │   ├── compare_encoder_models.py
│   │   └── ...
│   ├── scripts/             # SLURM-Batch-Skripte
│   │   └── slurm_encoder_analysis.sh
│   ├── narratives/          # BIDS-Datensatz (exkludiert in .gitignore)
│   └── rois/                # ROI-Masken (exkludiert in .gitignore)
├── ketnet_conn/             # KETNET Connectivity (exkludiert)
├── paper/                   # Manuskripte (exkludiert)
└── word_embeddings/         # Wort-Embedding-Analysen
```

## Installation & Setup

### 1. Klonen des Repositories

```bash
git clone https://github.com/ihh- Frankfurt/PSYCH-GPT.git
cd PSYCH-GPT
```

### 2. Python-Umgebung erstellen

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Datenverzeichnis konfigurieren

Die Analyse-Skripte erwarten folgende Umgebungsvariablen:

```bash
export PSYCH_GPT_DATA_ROOT="/data/PSYCH-GPT/narrative-dataset"
export PSYCH_GPT_ANALYSIS="${PSYCH_GPT_DATA_ROOT}/analysis"
export PSYCH_GPT_ROIS="${PSYCH_GPT_DATA_ROOT}/rois"
export PSYCH_GPT_LOGS="${PSYCH_GPT_DATA_ROOT}/logs"
```

Alternativ kann das Setup-Skript verwendet werden:

```bash
chmod +x setup.sh
./setup.sh
```

## Analyse-Skripte

### Encoding Model (ROI-basiert)

```bash
python analysis/encoding_model_roi.py \
    --task pieman \
    --model gpt2 \
    --layer 8 \
    --pilot sub-002
```

Optionen:
- `--task`: Task-Name (pieman, black, bronx, etc.)
- `--model`: LM-Modell (gpt2, pythia, e5, xlmr)
- `--layer`: Transformer-Layer (1-12 für GPT-2)
- `--pilot`: Single-Subject-Test
- `--no-plot`: Überspringt Visualisierung
- `--nosmooth`: Nutzt unglättete BOLD-Daten

### Forecast Score

```bash
python analysis/forecast_score_roi.py \
    --task pieman \
    --model gpt2 \
    --layer 8 \
    --d-range "-10,30" \
    --w 7 \
    --n-folds 2
```

### Encoder-Vergleich (AAL3)

```bash
python analysis/encoding_model_aal3.py \
    --task pieman \
    --model all \
    --pca-dim 100 \
    --folds 5
```

## SLURM Cluster Jobs

```bash
# Encoder-Analysis Job
sbatch scripts/slurm_encoder_analysis.sh

# Forecast Score Job (pieman)
sbatch scripts/slurm_forecast_aal3_pieman.sh
```

## Wichtige Datenquellen

Die folgenden Daten sind **nicht im Repository** (exkludiert in `.gitignore`):

| Datentyp | Verzeichnis | Beschreibung |
|----------|-------------|--------------|
| fMRI-Daten | `narratives/` | BIDS-Datensatz (OpenNeuro ds002345) |
| ROI-Masken | `rois/` | AAL3- und individuelle ROI-Masken |
| Embeddings | `analysis/embeddings/` | LM-Hidden-States (`.npy`) |
| Logs | `analysis/logs/` | SLURM-Job-Logs |
| Ergebnisse | `analysis/` | JSON + CSV + Plots |

## Wissenschaftliche Grundlagen

### Hauptmethoden

1. **Encoding Model**: Ridge regression (LM-Hidden-States → BOLD)
2. **Forecast Score**: Caucheteux et al. (2023) prädiktiver Kodierungs-Score
3. **ROI-Vergleich**: 15 anatomisch definierte Regionen

### LLM-Modelle

- GPT-2 / GPT-2-XL
- EleutherAI Pythia (1.4B)
- multilingual-e5-large
- XLM-R-large

### Gehirn-ROIs

- Dopaminerge: VTA, Accumbens, Caudate, Putamen, Amygdala
- Memory/Emotion: Hippocampus, ACC, mPFC
- Language: Heschl, STG, IFG, Supramarginal
- Control: Precentral, V1

## Lizenz

MIT License - siehe `LICENSE` Datei.

## Kontakt

Oliver Grimm  
Goethe-Universität Frankfurt  
biosemiotik@googlemail.com

## Citation

Wenn Sie diesen Code für Ihre Forschung verwenden, bitte zitieren Sie:

> Grimm et al. (2026). PSYCH-GPT: Alignment between natural language processing and large language models in psychiatric disorders. *Journal Name*, *volume*, pages. https://doi.org...
