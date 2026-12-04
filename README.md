# PSYCH-GPT

**Alignment zwischen natürlicher Sprachverarbeitung und großen KI-Sprachmodellen bei psychiatrischen Störungen**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

PSYCH-GPT untersucht die Konvergenz zwischen natürlicher Sprachverarbeitung im menschlichen Gehirn und der Verarbeitung durch moderne große KI-Sprachmodell (LLMs) bei psychiatrischen Störungen (ADHS, Depression, Schizophrenie) im Vergleich zu gesunden Kontrollpersonen.

### Hauptforschungsfragen

1. **Hirn-LLM-Alignment**: Wie ähneln sich neuronale Repräsentationen und LLM-Hidden-States?
2. **Predictive Coding**: Wie zeigt sich prädiktives Kodieren im Gehirn vs. in LLMs?
3. **Pharmakologische Modulation**: Wie beeinflussen Esketamin/Midazolam das Alignment?

## Installation

```bash
# Python 3.10+ empfohlen
python -m venv venv
source venv/bin/activate

# Abhängigkeiten installieren
pip install -r requirements.txt

# Projektverzeichnis konfigurieren
export PSYCH_GPT_DATA_ROOT="/data/PSYCH-GPT/narrative-dataset"
export PSYCH_GPT_ANALYSIS="${PSYCH_GPT_DATA_ROOT}/analysis"
export PSYCH_GPT_ROIS="${PSYCH_GPT_DATA_ROOT}/rois"
export PSYCH_GPT_LOGS="${PSYCH_GPT_DATA_ROOT}/logs"

# Oder setup.sh verwenden
chmod +x setup.sh
./setup.sh
```

### Abhängigkeiten

- Python 3.10+
- numpy, scipy, pandas, scikit-learn
- torch + transformers (HuggingFace)
- nibabel, nilearn (Neuroimaging)
- matplotlib, seaborn (Visualisierung)

## Projektstruktur

```
PSYCH-GPT/
├── narrative-dataset/          # Narratives fMRI Dataset (OpenNeuro ds002345)
│   ├── analysis/              # Python-Skripte (Hauptanalyse)
│   │   ├── encoding_model_roi.py         # Encoding Model ROI
│   │   ├── forecast_score_roi.py         # Forecast Score
│   │   ├── encoding_model_aal3.py        # AAL3-Atlas Encoding
│   │   ├── extract_encoder_embeddings.py # Embedding-Extraktion
│   │   ├── compare_encoder_models.py     # Encoder-Vergleich
│   │   └── plot_*.py                     # Visualisierung
│   ├── narratives/            # BIDS-Datensatz (exkludiert)
│   ├── rois/                  # ROI-Masken (exkludiert)
│   └── logs/                  # Job-Logs
├── scripts/                   # SLURM-Batch-Skripte
│   ├── slurm_encoder_analysis.sh
│   ├── slurm_forecast_*.sh
│   ├── run_forecast_parallel.py
│   └── run_encoder_all_tasks_parallel.py
├── ki-index/                  # Persönlicher KI-Index für Texte (siehe ki-index/README.md)
├── paper/                     # Manuskripte (exkludiert)
├── setup.sh                   # Installations-Skript
├── requirements.txt           # Python-Abhängigkeiten
├── LICENSE                    # MIT License
└── GITHUB_GUIDE.md            # Detailed GitHub Guide
```

## Quick Start

### 1. Encoding Model (ROI-basiert)

```bash
cd narrative-dataset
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
- `--confounds`: Confound-Strategie (none, motion_deriv, motion24, acompcor5, spike, full)

### 2. Forecast Score

```bash
python analysis/forecast_score_roi.py \
    --task pieman \
    --model gpt2 \
    --layer 8 \
    --d-range "-10,30" \
    --w 7 \
    --pilot sub-002
```

### 3. SLURM Cluster Jobs

```bash
# Encoder-Analysis Job
sbatch scripts/slurm_encoder_analysis.sh

# Forecast Score Job (pieman, 82 Probanden)
sbatch scripts/slurm_forecast_aal3_pieman.sh

# Parallel Runner (lokal)
python scripts/run_forecast_parallel.py --workers 10
```

## KI-Index für eigene Texte

Das eigenständige Paket `ki-index/` schätzt mit Stilometrie, Burrows' Delta, Exzessvokabular, Fast-DetectGPT und Binoculars, wie stark ein Text vom eigenen Schreibprofil in Richtung typischer Sprachmodell-Ausgaben abweicht. Der Index wird kalibriert und verschachtelt validiert. Installation, Methodik und Grenzen beschreibt `ki-index/README.md`.

## Umgebungsvariablen

Die Analyse-Skripte unterstützen folgende Umgebungsvariablen für Portabilität:

| Variable | Standard | Beschreibung |
|----------|----------|-------------|
| `PSYCH_GPT_DATA_ROOT` | `/data/PSYCH-GPT/narrative-dataset` | Root data directory |
| `PSYCH_GPT_ANALYSIS` | `${DATA_ROOT}/analysis` | Analysis output directory |
| `PSYCH_GPT_ROIS` | `${DATA_ROOT}/rois` | ROI masks directory |
| `PSYCH_GPT_LOGS` | `${DATA_ROOT}/logs` | Job logs directory |
| `PSYCH_GPT_PYTHON` | `python` | Python interpreter path |
| `PSYCH_GPT_TASK_META` | `${DATA_ROOT}/narratives/code/task_meta.json` | Task metadata file |

## Wichtige Datenquellen

Die folgenden Daten sind **nicht im Repository** (exkludiert in `.gitignore`):

| Datentyp | Verzeichnis | Beschreibung |
|----------|-------------|-------------|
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

- **Dopaminerge**: VTA, Accumbens, Caudate, Putamen, Amygdala
- **Memory/Emotion**: Hippocampus, ACC, mPFC
- **Language**: Heschl, STG, IFG, Supramarginal
- **Control**: Precentral, V1

## Dokumentation

- **GITHUB_GUIDE.md**: Detailed GitHub Repository Guide
- **Studienplan.md**: Studienprotokoll und Methodik
- **narrative-dataset/CLAUDE.md**: Narrative Dataset Details
- **narrative-dataset/analysis/berichte/**: Analyseberichte

## Lizenz

MIT License - siehe `LICENSE` Datei.

## Kontakt

Oliver Grimm  
Goethe-Universität Frankfurt  
biosemiotik@googlemail.com

## Citation

Wenn Sie diesen Code für Ihre Forschung verwenden, bitte zitieren Sie:

> Grimm et al. (2026). PSYCH-GPT: Alignment between natural language processing and large language models in psychiatric disorders. *Journal Name*, *volume*, pages. https://doi.org...

---

*Work in progress - Project PSYCH-GPT*
