"""Textvorverarbeitung: Normalisierung, Satzsegmentierung, Tokenisierung, Chunking.

Die Satzsegmentierung ist regelbasiert und auf deutsche Abkürzungskonventionen
abgestimmt (z. B., d. h., vgl., Ordinalzahlen). Sie ist bewusst ohne externe
Abhängigkeiten gehalten, damit die stilometrischen Merkmale reproduzierbar und
unabhängig von Modellversionen eines Parsers bleiben.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

# Häufige deutsche (und einige englische) Abkürzungen, nach denen kein Satzende folgt.
_ABBREVIATIONS = {
    "z", "b", "d", "h", "u", "a", "o", "ä", "s", "vgl", "bzw", "ca", "dr", "prof",
    "nr", "abb", "tab", "kap", "bd", "hrsg", "jh", "jhd", "evtl", "ggf", "inkl",
    "max", "min", "mio", "mrd", "usw", "etc", "sog", "zzgl", "allg", "bspw", "dipl",
    "ing", "med", "phil", "rer", "nat", "str", "tel", "vs", "et", "al", "e", "i",
    "dt", "engl", "frz", "lat", "geb", "gest", "st", "ff", "f", "anm", "aufl",
    "mr", "mrs", "ms", "fig", "eq", "no", "pp", "vol", "ed", "eds", "approx",
}

_DOT = "․"  # Platzhalter (ONE DOT LEADER) für geschützte Punkte

_WORD_RE = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*", re.UNICODE)


def normalize(text: str) -> str:
    """Unicode-NFC, typografische Anführungszeichen vereinheitlichen, Whitespace bereinigen."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("­", "")  # weiches Trennzeichen
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\r\n?", "\n", text)
    return text.strip()


def _protect(text: str) -> str:
    # Abkürzungen: "z. B." / "z.B." / "vgl." – Punkt nach bekanntem Kürzel schützen
    def repl(m: re.Match) -> str:
        word = m.group(1)
        if word.lower() in _ABBREVIATIONS:
            return word + _DOT
        return m.group(0)

    text = re.sub(r"\b([^\W\d_]{1,6})\.(?=\s*\S)", repl, text)
    # Ordinalzahlen und Datumsangaben: "3. Auflage", "12.04.2021"
    text = re.sub(r"(\d)\.(?=\s*[\da-zäöüß])", r"\1" + _DOT, text)
    # ein- bis zweistellige Ordinalzahl vor Großschreibung ("3. Mai", "2. Auflage");
    # vierstellige Jahreszahlen am Satzende bleiben Satzgrenzen
    text = re.sub(r"(?<![\d.])(\d{1,2})\.(?=\s+[A-ZÄÖÜ])", r"\1" + _DOT, text)
    # Initialen: "J. Burrows"
    text = re.sub(r"\b([A-ZÄÖÜ])\.(?=\s+[A-ZÄÖÜ])", r"\1" + _DOT, text)
    # Auslassungspunkte
    text = text.replace("...", _DOT * 3).replace("…", _DOT * 3)
    return text


def split_sentences(text: str) -> list[str]:
    """Zerlegt einen Text in Sätze. Zeilenumbrüche mit Leerzeile gelten als Satzgrenze,
    ebenso Aufzählungszeilen."""
    text = normalize(text)
    blocks = re.split(r"\n\s*\n|\n(?=\s*(?:[-*•–]|\d+[.)])\s)", text)
    sentences: list[str] = []
    for block in blocks:
        block = _protect(block.replace("\n", " ").strip())
        if not block:
            continue
        parts = re.split(r"(?<=[.!?])[\"“”»«')\]]*\s+(?=[\"„“»«(\[]?[A-ZÄÖÜ0-9*•\-–])", block)
        for p in parts:
            p = p.replace(_DOT, ".").strip()
            if p:
                sentences.append(p)
    return sentences


def tokenize(text: str) -> list[str]:
    """Wort-Tokens in Kleinschreibung (nur alphabetische Wortformen, inkl. Bindestrichkomposita)."""
    return [m.group(0).lower().replace("’", "'") for m in _WORD_RE.finditer(text)]


def ngram_counts(tokens: list[str], max_n: int = 2) -> Counter:
    """Uni- und Bigramme (Schlüssel mit Leerzeichen getrennt)."""
    c: Counter = Counter(tokens)
    for n in range(2, max_n + 1):
        c.update(" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    return c


def chunk_text(text: str, target_words: int = 250, min_words: int = 150) -> list[str]:
    """Zerlegt einen Text satzweise in Abschnitte von etwa ``target_words`` Wörtern.

    Ein zu kurzer Rest-Abschnitt wird dem vorherigen zugeschlagen. Texte unterhalb von
    ``min_words`` ergeben genau einen (dann verrauschten) Abschnitt.
    """
    sentences = split_sentences(text)
    chunks: list[list[str]] = []
    cur: list[str] = []
    n = 0
    for s in sentences:
        cur.append(s)
        n += len(tokenize(s))
        if n >= target_words:
            chunks.append(cur)
            cur, n = [], 0
    if cur:
        if chunks and n < min_words:
            chunks[-1].extend(cur)
        else:
            chunks.append(cur)
    return [" ".join(c) for c in chunks]
