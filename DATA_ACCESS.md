# DATA ACCESS - PSYCH-GPT

## Wichtiger Hinweis zu den Daten

Das Repository enthält **nur den Analysecode**, nicht die originalen fMRI-Daten.

### Zugriff auf die originalen Daten

Die originalen fMRI-Daten sind in folgenden Verzeichnissen gespeichert (exkludiert in `.gitignore`):

```
/data/PSYCH-GPT/narrative-dataset/
├── narratives/           # BIDS-Datensatz (OpenNeuro ds002345)
├── rois/                 # ROI-Masken
├── derivatives/          # Preprocessing-Ausgaben
└── analysis/             # Analyse-Ergebnisse
```

### Voraussetzungen für die Daten

1. **Narratives Dataset** (OpenNeuro ds002345)
   - 345 Probanden
   - 28 naturalistische englische Stories
   - 3T fMRI, TR = 1.5s
   - Lizenz: CC0 (OpenNeuro)

2. **ROI-Masken**
   - AAL3-Atlas (116 Regionen)
   - 15 individuelle ROIs (VTA, ACC, Amygdala, etc.)
   - MNI152NLin2009cAsym space, 2mm resolution

3. **Preprocessing**
   - fMRIPrep v20.0.5 → MNI152NLin2009cAsym
   - AFNI-Smoothing (6mm FWHM)
   - Confound Regression (6 motion + aCompCor)

### Daten-Lizenz

- **Narratives Dataset**: OpenNeuro ds002345, CC0
- **KETNET/DYNAMIC**: Eigener Datensatz (nicht öffentlich)

### Setup-Anleitung

1. **Daten herunterladen** (OpenNeuro)
   ```bash
   datalad install -r ///openneuro/ds002345
   cd ds002345
   datalad get -r sub-*/
   ```

2. **Vorverarbeitung durchführen**
   ```bash
   # fMRIPrep via Singularity
   singularity run -B $PWD:/data fmriprep.simg \
       /data /data/derivatives participant --level participant
   ```

3. **ROI-Masken kopieren**
   ```bash
   cp /path/to/rois/* narratives/rois/
   ```

4. **Umgebungsvariablen setzen**
   ```bash
   export PSYCH_GPT_DATA_ROOT="/path/to/PSYCH-GPT/narrative-dataset"
   export PSYCH_GPT_ANALYSIS="${PSYCH_GPT_DATA_ROOT}/analysis"
   export PSYCH_GPT_ROIS="${PSYCH_GPT_DATA_ROOT}/rois"
   ```

5. **Analyse starten**
   ```bash
   python analysis/encoding_model_roi.py --task pieman
   ```

### Daten-Export aus dem Repository

Das Repository enthält keine exportierten Daten (Embeddings, Ergebnisse, etc.):

```bash
# Git-Annex (optional für große Dateien)
git annex add analysis/embeddings/
git annex copy --to remote
```

### Daten-Schutz

Bitte beachten Sie die **Datenschutzrichtlinien**:

- **Keine PHI (Protected Health Information)** im Repository
- **Pseudonymisierte IDs** verwenden (sub-001, sub-002, etc.)
- **Keine Rohdaten** in Git-Commits

---

*Für Zugriff auf die originalen Daten kontaktieren Sie bitte: Oliver Grimm*
