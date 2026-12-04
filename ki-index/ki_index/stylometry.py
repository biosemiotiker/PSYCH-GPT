"""Stilometrische Oberflächenmerkmale (ohne Sprachmodell).

Alle Raten sind auf 1000 Wort-Tokens bzw. pro Satz normiert, damit sie zwischen
Abschnitten unterschiedlicher Länge vergleichbar sind.
"""
from __future__ import annotations

import re
import statistics as st

from .lexicon import CONNECTORS_DE, FIRST_PERSON_DE, FUNCTION_WORDS_DE, LLM_MARKERS_DE
from .textproc import split_sentences, tokenize


def mtld(tokens: list[str], threshold: float = 0.72, min_tokens: int = 10) -> float:
    """Measure of Textual Lexical Diversity (McCarthy & Jarvis, 2010), bidirektional."""
    if len(tokens) < min_tokens:
        return float("nan")

    def one_pass(seq: list[str]) -> float:
        factors, types, n = 0.0, set(), 0
        for w in seq:
            n += 1
            types.add(w)
            if len(types) / n <= threshold:
                factors += 1.0
                types, n = set(), 0
        if n > 0:
            ttr = len(types) / n
            factors += (1.0 - ttr) / (1.0 - threshold)
        return len(seq) / factors if factors > 0 else float(len(seq))

    return (one_pass(tokens) + one_pass(tokens[::-1])) / 2.0


def count_phrases(tokens: list[str], phrases: tuple[str, ...]) -> int:
    """Zählt Vorkommen (auch Mehrwortphrasen) mit Wortgrenzen."""
    joined = " " + " ".join(tokens) + " "
    return sum(joined.count(" " + p + " ") for p in phrases)


_TRIAD_RE = re.compile(
    r"\b[^\W\d_]+(?:\s[^\W\d_]+)?,\s[^\W\d_]+(?:\s[^\W\d_]+)?,?\s(?:und|sowie|oder)\s[^\W\d_]+", re.UNICODE
)
_DASH_RE = re.compile(r"\s[–—]\s|—")
_LIST_LINE_RE = re.compile(r"^\s*(?:[-*•–]|\d+[.)])\s", re.MULTILINE)


def style_features(text: str, markers: tuple[str, ...] = LLM_MARKERS_DE) -> dict[str, float]:
    """Berechnet die stilometrischen Merkmale eines Abschnitts."""
    tokens = tokenize(text)
    sentences = split_sentences(text)
    n_tok = max(len(tokens), 1)
    n_sent = max(len(sentences), 1)
    per_k = 1000.0 / n_tok
    sent_lens = [len(tokenize(s)) for s in sentences] or [0]
    mean_len = st.fmean(sent_lens)
    fw = set(FUNCTION_WORDS_DE)

    return {
        "mtld": mtld(tokens),
        "sent_len_mean": mean_len,
        "sent_len_cv": (st.pstdev(sent_lens) / mean_len) if mean_len > 0 else 0.0,
        "word_len_mean": st.fmean(len(t) for t in tokens) if tokens else 0.0,
        "long_word_rate": sum(len(t) >= 13 for t in tokens) * per_k,
        "comma_per_sent": text.count(",") / n_sent,
        "dash_rate": len(_DASH_RE.findall(text)) * per_k,
        "colon_rate": text.count(":") * per_k,
        "semicolon_rate": text.count(";") * per_k,
        "paren_rate": text.count("(") * per_k,
        "question_rate": text.count("?") / n_sent,
        "exclam_rate": text.count("!") / n_sent,
        "triad_rate": len(_TRIAD_RE.findall(text)) / n_sent,
        "list_line_rate": len(_LIST_LINE_RE.findall(text)) / n_sent,
        "markdown_rate": (text.count("**") + text.count("##")) * per_k,
        "connector_rate": count_phrases(tokens, CONNECTORS_DE) * per_k,
        "first_person_rate": count_phrases(tokens, FIRST_PERSON_DE) * per_k,
        "function_word_ratio": sum(t in fw for t in tokens) / n_tok,
        "marker_rate_prior": count_phrases(tokens, markers) * per_k,
    }
