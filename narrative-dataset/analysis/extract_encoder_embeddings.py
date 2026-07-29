"""
Encoder Embeddings Extraktion: Multilingual-E5-large, XLM-R-large, GPT-2
=========================================================================

Extrahiert Utterance-level Embeddings aus drei Modellen:
1. Multilingual-E5-large (1024-dim, sentence-transformers)
2. XLM-R-large (1024-dim, pooler_output)
3. GPT-2 Layer 8 (1600-dim, mean-pool hidden states)

Output: analysis/embeddings/{task}_{model}_utterance_embeds.npy

Usage:
    python analysis/extract_encoder_embeddings.py --task pieman [--model e5|xlmr|gpt2]
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

warnings.filterwarnings("ignore", category=FutureWarning)

# Pfade (umgebungsvariable basierend für Portabilität)
_BASE_DIR = os.environ.get("PSYCH_GPT_DATA_ROOT", "/data/PSYCH-GPT/narrative-dataset")
BASE_DIR = os.path.join(_BASE_DIR, "narratives")
ANALYSIS_DIR = os.environ.get("PSYCH_GPT_ANALYSIS", os.path.join(_BASE_DIR, "analysis"))
TASK_META = os.path.join(BASE_DIR, "code/task_meta.json")

# Embedding output directory
EMBEDDINGS_DIR = os.path.join(ANALYSIS_DIR, "embeddings")
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# Modell-Konfigurationen
# ══════════════════════════════════════════════════════════════════════════════

MODEL_CONFIGS = {
    "e5": {
        "name": "intfloat/multilingual-e5-large",
        "dim": 1024,
        "type": "encoder",
        "prefix": "passage: ",  # Für Passage-Encoding
        "normalize": True,
    },
    "xlmr": {
        "name": "xlm-roberta-large",
        "dim": 1024,
        "type": "encoder",
        "prefix": "",
        "normalize": False,
    },
    "gpt2": {
        "name": "gpt2-xl",
        "dim": 1600,
        "type": "decoder",
        "layer": 8,  # Default layer
        "prefix": "",
        "normalize": False,
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# Helper: Utterance-Segmentierung aus Gentle align.csv
# ══════════════════════════════════════════════════════════════════════════════

def load_word_timing(align_csv: str):
    """Load Gentle forced-alignment output."""
    df = pd.read_csv(align_csv, header=None, names=["word", "aligned", "start", "end"])
    df = df.dropna(subset=["start"])
    words = df["word"].tolist()
    word_onsets = df["start"].values.astype(float)
    return words, word_onsets


def segment_utterances(words: list, word_onsets: np.ndarray,
                       max_utterance_len: int = 128,
                       overlap: int = 0) -> tuple[list[str], np.ndarray]:
    """
    Segmentiere Wörter in Utterances für Encoder-Modelle.

    Für E5/XLM-R: kurze Utterances (1-3 Sätze), max 128 Wörter
    Für GPT-2: längere Kontexte möglich

    Parameters
    ----------
    words : list of str - aligne Wörter
    word_onsets : np.ndarray - Wort-Onset Zeiten in Sekunden
    max_utterance_len : int - maximale Wörter pro Utterance
    overlap : int - Überlappung zwischen Utterances

    Returns
    -------
    utterances : list of str - Text pro Utterance
    utterance_onsets : np.ndarray - Onset-Zeit pro Utterance (erster Wort-Onset)
    """
    utterances = []
    utterance_onsets = []

    i = 0
    while i < len(words):
        # Utterance-Start
        start = i
        end = min(i + max_utterance_len, len(words))

        # Utterance-Text
        utterance_text = " ".join(words[start:end])
        utterance_onset = word_onsets[start]

        utterances.append(utterance_text)
        utterance_onsets.append(utterance_onset)

        # Nächste Utterance (mit Overlap falls spezifiziert)
        i = end - overlap

    return utterances, np.array(utterance_onsets)


# ══════════════════════════════════════════════════════════════════════════════
# E5-large Embedding-Extraktion
# ══════════════════════════════════════════════════════════════════════════════

def extract_e5_embeddings(utterances: list, batch_size: int = 32) -> np.ndarray:
    """
    Extrahiere Multilingual-E5-large Embeddings.

    SentenceTransformers mit Prefix "passage: " für optimale Retrieval-Quality.
    Ausgabe: normalisierte Embeddings (cosine similarity ready).
    """
    from sentence_transformers import SentenceTransformer

    print("[E5] Loading model: intfloat/multilingual-e5-large ...")
    model = SentenceTransformer('intfloat/multilingual-e5-large')

    # Prefix hinzufügen für passage encoding
    prefixed_utterances = ["passage: " + u for u in utterances]

    print(f"[E5] Encoding {len(utterances)} utterances (batch_size={batch_size})...")
    embeddings = model.encode(
        prefixed_utterances,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    print(f"[E5] Output shape: {embeddings.shape}")
    return embeddings


# ══════════════════════════════════════════════════════════════════════════════
# XLM-R-large Embedding-Extraktion
# ══════════════════════════════════════════════════════════════════════════════

def extract_xlmr_embeddings(utterances: list, batch_size: int = 32) -> np.ndarray:
    """
    Extrahiere XLM-R-large Embeddings via pooler_output.

    XLM-RoBERTa-large hat keinen speziellen pooler, daher verwenden wir
    das [CLS] token (erste Position) als Satzrepräsentation.
    """
    print("[XLM-R] Loading tokenizer and model ...")
    tokenizer = AutoTokenizer.from_pretrained('xlm-roberta-large')
    model = AutoModel.from_pretrained('xlm-roberta-large')
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    embeddings = []

    print(f"[XLM-R] Encoding {len(utterances)} utterances in batches...")
    for start_idx in range(0, len(utterances), batch_size):
        end_idx = min(start_idx + batch_size, len(utterances))
        batch = utterances[start_idx:end_idx]

        encoding = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt'
        )

        with torch.no_grad():
            outputs = model(**encoding)

        # Pooler output verwenden (oder CLS token als Fallback)
        # XLM-R hat keinen trainierten pooler, also CLS token
        cls_embeddings = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        embeddings.append(cls_embeddings.numpy())

        if (start_idx // batch_size) % 10 == 0:
            print(f"[XLM-R] Progress: {start_idx}/{len(utterances)}")

    embeddings = np.vstack(embeddings)
    print(f"[XLM-R] Output shape: {embeddings.shape}")
    return embeddings


# ══════════════════════════════════════════════════════════════════════════════
# GPT-2 Layer 8 Embedding-Extraktion
# ══════════════════════════════════════════════════════════════════════════════

def extract_gpt2_embeddings(utterances: list, layer: int = 8,
                            max_length: int = 1024) -> np.ndarray:
    """
    Extrahiere GPT-2 Layer 8 hidden states mit mean-pooling.

    Für längere Utterances wird auf max_length trunciert.
    Mean-pool über alle Token (außer Padding) für Utterance-Repräsentation.
    """
    print(f"[GPT-2] Loading tokenizer and model (layer={layer})...")
    tokenizer = AutoTokenizer.from_pretrained('gpt2-xl')
    model = AutoModel.from_pretrained('gpt2-xl', output_hidden_states=True)
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    embeddings = []

    print(f"[GPT-2] Encoding {len(utterances)} utterances...")
    for i, utterance in enumerate(utterances):
        encoding = tokenizer(
            utterance,
            return_tensors='pt',
            truncation=True,
            max_length=max_length
        )

        with torch.no_grad():
            outputs = model(**encoding)

        # Hidden states: Tuple von (n_layers + 1) Tensoren
        # Layer 0 = Embeddings, Layer 1-48 = Transformer blocks
        # Wir wollen Layer `layer` (1-indexed im Paper, 0-indexed hier)
        hidden_states = outputs.hidden_states

        # Layer-Auswahl: layer 8 bedeutet index 8 (nach Embeddings)
        layer_idx = min(layer, len(hidden_states) - 1)
        layer_hidden = hidden_states[layer_idx]  # (1, n_tokens, 1600)

        # Mean-pool über Token (außer Padding)
        attention_mask = encoding['attention_mask']  # (1, n_tokens)
        mask_expanded = attention_mask.unsqueeze(-1).float()  # (1, n_tokens, 1)
        sum_embeddings = (layer_hidden * mask_expanded).sum(dim=1)  # (1, 1600)
        sum_mask = mask_expanded.sum(dim=1)  # (1, 1)
        mean_embedding = sum_embeddings / (sum_mask + 1e-9)  # (1, 1600)

        embeddings.append(mean_embedding.numpy())

        if (i + 1) % 100 == 0:
            print(f"[GPT-2] Progress: {i+1}/{len(utterances)}")

    embeddings = np.vstack(embeddings)
    print(f"[GPT-2] Output shape: {embeddings.shape}")
    return embeddings


# ══════════════════════════════════════════════════════════════════════════════
# Hauptfunktion
# ══════════════════════════════════════════════════════════════════════════════

def run_embedding_extraction(task: str, model: str = "e5",
                             utterance_segmentation: str = "fixed",
                             pilot: str | None = None):
    """
    Führe Embedding-Extraktion für eine Story/Task durch.

    Parameters
    ----------
    task : str - Task name (z.B. "pieman", "sherlock", "merlin")
    model : str - Modell Typ ("e5", "xlmr", "gpt2")
    utterance_segmentation : str - "fixed" (Wort-basiert) oder "spacy" (Satz-basiert)
    pilot : str - Optionaler Subject ID für Testlauf
    """
    print(f"\n{'='*80}")
    print(f"Embedding-Extraktion: {task} → {model}")
    print(f"{'='*80}\n")

    config = MODEL_CONFIGS[model]

    # 1. Lade Word Timing
    align_csv = os.path.join(BASE_DIR, "stimuli", "gentle", task, "align.csv")
    if not os.path.exists(align_csv):
        print(f"[FEHLER] align.csv nicht gefunden: {align_csv}")
        return None

    print(f"[1] Lade Word Timing aus {align_csv}...")
    words, word_onsets = load_word_timing(align_csv)
    print(f"    {len(words)} Wörter, {word_onsets[0]:.1f}-{word_onsets[-1]:.1f}s\n")

    # 2. Utterance-Segmentierung
    print(f"[2] Segmentiere in Utterances ({utterance_segmentation})...")
    if utterance_segmentation == "fixed":
        # Feste Wort-basierte Segmentierung (ca. 10-20s pro Utterance)
        max_words = 20  # ~20 Wörter ≈ 10-15s bei normaler Sprechrate
        utterances, utterance_onsets = segment_utterances(
            words, word_onsets,
            max_utterance_len=max_words,
            overlap=0
        )
    else:
        # TODO: spaCy satz-basierte Segmentierung
        print("[WARNUNG] spaCy-Segmentierung nicht implementiert, verwende fixed...")
        utterances, utterance_onsets = segment_utterances(words, word_onsets)

    print(f"    {len(utterances)} Utterances\n")

    # 3. Embedding-Extraktion
    print(f"[3] Extrahiere {model.upper()} Embeddings...")
    if model == "e5":
        embeddings = extract_e5_embeddings(utterances, batch_size=32)
    elif model == "xlmr":
        embeddings = extract_xlmr_embeddings(utterances, batch_size=32)
    elif model == "gpt2":
        embeddings = extract_gpt2_embeddings(utterances, layer=8)
    else:
        raise ValueError(f"Unbekanntes Modell: {model}")

    # 4. Speichern
    output_file = os.path.join(EMBEDDINGS_DIR, f"{task}_{model}_layer8_utterance_embeds.npy")
    np.save(output_file, embeddings)
    print(f"\n[4] Embeddings gespeichert: {output_file}")
    print(f"    Shape: {embeddings.shape}")
    print(f"    Dtype: {embeddings.dtype}")
    print(f"    Size: {os.path.getsize(output_file) / 1024 / 1024:.2f} MB")

    # Metadaten speichern
    meta_file = os.path.join(EMBEDDINGS_DIR, f"{task}_{model}_layer8_meta.json")
    meta = {
        "task": task,
        "model": config["name"],
        "model_key": model,
        "dim": config["dim"],
        "n_utterances": len(utterances),
        "embedding_dim": embeddings.shape[1],
        "utterance_onsets": utterance_onsets.tolist(),
        "utterance_max_words": 20 if utterance_segmentation == "fixed" else "spacy",
    }
    with open(meta_file, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"    Metadaten: {meta_file}")

    return embeddings


def main():
    parser = argparse.ArgumentParser(
        description="Extrahiere Encoder-Embeddings (E5, XLM-R, GPT-2) für Narratives Dataset"
    )
    parser.add_argument("--task", type=str, default="pieman",
                       help="Task/Story name (z.B. pieman, sherlock, merlin)")
    parser.add_argument("--model", type=str, default="e5",
                       choices=["e5", "xlmr", "gpt2"],
                       help="Encoder-Modell: e5 (Multilingual-E5-large), xlmr (XLM-R-large), gpt2 (GPT-2xl Layer 8)")
    parser.add_argument("--segmentation", type=str, default="fixed",
                       choices=["fixed", "spacy"],
                       help="Utterance-Segmentierung: fixed (Wort-basiert) oder spacy (Satz-basiert)")
    parser.add_argument("--pilot", type=str, default=None,
                       help="Subject ID für Pilot-Lauf (optional)")

    args = parser.parse_args()

    run_embedding_extraction(
        task=args.task,
        model=args.model,
        utterance_segmentation=args.segmentation,
        pilot=args.pilot
    )


if __name__ == "__main__":
    main()
