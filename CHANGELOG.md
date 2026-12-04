# Changelog

Alle wichtigen Änderungen an PSYCH-GPT sind in dieser Datei dokumentiert.

## [Unreleased]

### Hinzugefügt

- `ki-index/`: persönlicher, kalibrierter Index für KI-generierte Texte (Stilometrie, Burrows' Delta, General Impostors, log-odds-Exzessvokabular, Fast-DetectGPT, Binoculars; verschachtelte Gruppen-Kreuzvalidierung mit Bericht)
- GitHub-ready Repository mit vollständiger Dokumentation
- Portable Analyse-Skripte mit Umgebungsvariablen
- Setup-Skript für einfache Einrichtung
- requirements.txt für Abhängigkeiten
- MIT License

### Geändert

- Alle Python-Skripte wurden angepasst:
  - Hardcoded Pfade durch Umgebungsvariablen ersetzt
  - `PSYCH_GPT_DATA_ROOT`, `PSYCH_GPT_ANALYSIS`, `PSYCH_GPT_ROIS` support
  - Flexiblere Konfiguration für verschiedene Installationen

### Hinzugefügte Haupt-Skripte

**Analysis (Python)**
- `encoding_model_roi.py` - ROI-basierter Encoding Model
- `forecast_score_roi.py` - Forecast Score Analysis
- `encoding_model_aal3.py` - AAL3-Atlas Encoding
- `extract_encoder_embeddings.py` - Embedding-Extraktion
- `compare_encoder_models.py` - Encoder-Vergleich
- `plot_encoder_comparison.py` - Encoder-Visualisierung
- `plot_forecast_roi.py` - Forecast-Score-Visualisierung
- `plot_aal3_subcortex_vis_extended.py` - Extended Subcortex Visualisierung
- `plot_aal3_complete_report.py` - AAL3 Complete Report
- `run_all_tasks_parallel.py` - Parallel Task Runner
- `run_encoder_pipeline.py` - Encoder Pipeline
- `run_e5_full_pipeline.py` - E5 Full Pipeline
- `run_forecast_pipeline.py` - Forecast Pipeline
- `run_full_layer_sweep.py` - Layer Sweep

**Batch Scripts (SLURM)**
- `slurm_encoder_analysis.sh` - Encoder Analysis Job
- `slurm_forecast_aal3_pieman.sh` - Forecast Score Job
- `slurm_forecast_aal3_pieman_layer7.sh` - Layer 7 Variant
- `slurm_forecast_depth_aal3.sh` - Depth Forecast Job
- `slurm_phoneme_rsa.sh` - Phoneme RSA Job
- `slurm_pythia_aal3_subjects_sweep.sh` - Pythia Subjects Sweep

**Runner Scripts (Python)**
- `run_forecast_parallel.py` - Lokaler Parallel-Runner
- `run_encoder_all_tasks_parallel.py` - Encoder All Tasks Runner
- `run_forecast_all_tasks.py` - Forecast All Tasks Runner

**Documentation**
- `README.md` - Hauptdokumentation
- `GITHUB_GUIDE.md` - Detailed GitHub Guide
- `DATA_ACCESS.md` - Datenzugriff
- `setup.sh` - Installations-Skript

## Versions-Historie

### [v1.0.0] - 2026-07-29

- Erstveröffentlichung
- GitHub-taugliches Repository formatiert
- Alle Haupt-Skripte portabel gemacht
- Full Dokumentation hinzugefügt
