"""Korpus einlesen und Merkmale je Abschnitt (Chunk) extrahieren.

Erwartete Korpusstruktur::

    korpus/
      human/            # nachweislich eigene Texte, möglichst vor Ende 2022 entstanden
        manuskript/     # optional: Unterordner = Gattung
          text01.txt
        mail/
          ...
      ai/               # KI-generierte Texte zu denselben Themen und Gattungen
        manuskript/
        mail/

Jede Datei gilt als ein Dokument. Abschnitte desselben Dokuments werden bei
Kreuzvalidierung und Kalibrierung immer gemeinsam einer Partition zugeordnet.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import pandas as pd

from .lexicon import LLM_MARKERS_DE, load_phrase_file
from .stylometry import style_features
from .textproc import chunk_text, ngram_counts, normalize, tokenize

LABELS = {"human": 0, "ai": 1}
META_COLUMNS = ("doc_id", "label", "genre", "chunk_idx", "n_words", "text", "counts")
TEXT_SUFFIXES = {".txt", ".md"}


@dataclass
class ExtractionConfig:
    chunk_words: int = 250
    min_chunk_words: int = 150
    markers: tuple[str, ...] = field(default_factory=lambda: LLM_MARKERS_DE)
    lm: dict | None = None  # Konfiguration des LMScorer oder None

    def key(self) -> str:
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


@dataclass
class Document:
    doc_id: str
    text: str
    label: int | None = None
    genre: str = "allgemein"


def load_corpus(root: str | Path) -> list[Document]:
    root = Path(root)
    docs: list[Document] = []
    for name, label in LABELS.items():
        base = root / name
        if not base.is_dir():
            raise FileNotFoundError(f"Ordner fehlt: {base}")
        for f in sorted(base.rglob("*")):
            if f.suffix.lower() not in TEXT_SUFFIXES or not f.is_file():
                continue
            rel = f.relative_to(base)
            genre = rel.parts[0] if len(rel.parts) > 1 else "allgemein"
            docs.append(Document(doc_id=f"{name}/{rel.as_posix()}", text=f.read_text(encoding="utf-8"),
                                 label=label, genre=genre))
    if not docs:
        raise ValueError(f"Keine Textdateien in {root}")
    return docs


def load_documents(paths: Iterable[str | Path], genre: str = "allgemein") -> list[Document]:
    return [Document(doc_id=str(p), text=Path(p).read_text(encoding="utf-8"), genre=genre) for p in paths]


class _Cache:
    """Einfacher JSON-Lines-Cache für teure LM-Merkmale."""

    def __init__(self, path: Path | None):
        self.path = path
        self.data: dict[str, dict] = {}
        if path and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.data[rec["k"]] = rec["v"]

    def get(self, k: str):
        return self.data.get(k)

    def put(self, k: str, v: dict) -> None:
        self.data[k] = v
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"k": k, "v": v}) + "\n")


def extract(docs: list[Document], config: ExtractionConfig, scorer=None,
            cache_dir: str | Path | None = None, progress: bool = True) -> pd.DataFrame:
    """Erzeugt einen DataFrame mit einer Zeile je Abschnitt."""
    if config.lm is not None and scorer is None:
        from .lm_scores import LMScorer
        scorer = LMScorer(**config.lm)
    cache = _Cache(Path(cache_dir) / "lm_cache.jsonl" if cache_dir and scorer is not None else None)
    lm_key = json.dumps(config.lm, sort_keys=True) if config.lm else ""

    rows = []
    for d_i, doc in enumerate(docs):
        chunks = chunk_text(normalize(doc.text), config.chunk_words, config.min_chunk_words)
        for c_i, chunk in enumerate(chunks):
            toks = tokenize(chunk)
            row = {"doc_id": doc.doc_id, "label": doc.label, "genre": doc.genre, "chunk_idx": c_i,
                   "n_words": len(toks), "text": chunk, "counts": ngram_counts(toks, 2)}
            row.update(style_features(chunk, config.markers))
            if scorer is not None:
                k = hashlib.sha1((lm_key + chunk).encode()).hexdigest()
                lm = cache.get(k)
                if lm is None:
                    lm = scorer.score(chunk)
                    cache.put(k, lm)
                row.update(lm)
            rows.append(row)
        if progress:
            print(f"\r[{d_i + 1}/{len(docs)}] {doc.doc_id[:60]:<60}", end="", flush=True)
    if progress:
        print()
    return pd.DataFrame(rows)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLUMNS and pd.api.types.is_numeric_dtype(df[c])]


def resolve_markers(marker_file: str | None) -> tuple[str, ...]:
    return load_phrase_file(marker_file) if marker_file else LLM_MARKERS_DE
