"""Wortlisten für die stilometrischen Merkmale (Deutsch).

``LLM_MARKERS_DE`` ist eine *heuristische Startliste* typischer Formulierungen
großer Sprachmodelle im Deutschen. Sie ist nicht empirisch validiert und dient nur als
A-priori-Merkmal; das empirisch belastbare Gegenstück ist das datengetriebene
Exzessvokabular, das ``reference.ReferenceFeatures`` aus Ihrem eigenen Human- und
KI-Korpus lernt (log-odds mit informativem Dirichlet-Prior, Monroe et al., 2008).
Über ``--marker-file`` lässt sich die Liste durch eine eigene ersetzen
(eine Phrase pro Zeile, ``#`` leitet Kommentare ein).
"""
from __future__ import annotations

from pathlib import Path

LLM_MARKERS_DE: tuple[str, ...] = (
    "darüber hinaus", "zudem", "nicht zuletzt", "insgesamt lässt sich", "zusammenfassend lässt sich",
    "abschließend lässt sich", "es ist wichtig zu beachten", "es ist wichtig zu betonen",
    "es ist entscheidend", "spielt eine zentrale rolle", "spielt eine entscheidende rolle",
    "eine zentrale rolle", "eine entscheidende rolle", "von zentraler bedeutung",
    "von entscheidender bedeutung", "vielschichtig", "facettenreich", "nahtlos", "maßgeblich",
    "ganzheitlich", "tiefgreifend", "umfassend", "fundiert", "wertvolle einblicke",
    "einen wertvollen beitrag", "im hinblick auf", "in diesem zusammenhang", "vor diesem hintergrund",
    "dabei ist", "letztlich", "letztendlich", "gleichzeitig", "nicht nur", "sondern auch",
    "sowohl als auch", "im kern", "zentrale erkenntnis", "ein tieferes verständnis",
    "ein besseres verständnis", "unterstreicht", "verdeutlicht", "beleuchtet", "eintauchen",
    "spannungsfeld", "landschaft", "dynamisch", "robust", "innovative", "innovativen",
    "zahlreiche", "vielfältige", "potenzial", "herausforderungen", "chancen und herausforderungen",
    "es lässt sich festhalten", "kurz gesagt", "im folgenden", "schritt für schritt",
)

CONNECTORS_DE: tuple[str, ...] = (
    "darüber hinaus", "zudem", "außerdem", "ferner", "überdies", "des weiteren", "weiterhin",
    "somit", "folglich", "demnach", "daher", "deshalb", "deswegen", "infolgedessen",
    "jedoch", "allerdings", "dennoch", "gleichwohl", "hingegen", "dagegen", "trotzdem",
    "insgesamt", "zusammenfassend", "abschließend", "letztlich", "schließlich",
    "beispielsweise", "insbesondere", "namentlich", "gleichzeitig", "zugleich",
)

FIRST_PERSON_DE: tuple[str, ...] = (
    "ich", "mich", "mir", "mein", "meine", "meinen", "meinem", "meiner", "meines",
    "wir", "uns", "unser", "unsere", "unseren", "unserem", "unserer", "unseres",
)

# Synsemantika / Funktionswörter (Grundlage für Burrows' Delta wird datengetrieben
# als MFW-Liste gelernt; diese Liste dient nur der Funktionswortdichte).
FUNCTION_WORDS_DE: tuple[str, ...] = (
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "einer", "eines",
    "und", "oder", "aber", "denn", "doch", "sondern", "dass", "ob", "weil", "wenn", "als", "wie",
    "da", "während", "obwohl", "damit", "nachdem", "bevor", "bis", "seit", "sodass",
    "in", "an", "auf", "aus", "bei", "mit", "nach", "von", "zu", "für", "über", "unter", "vor",
    "hinter", "neben", "zwischen", "durch", "gegen", "ohne", "um", "ab", "trotz", "wegen",
    "nicht", "auch", "nur", "noch", "schon", "sehr", "so", "eben", "halt", "ja", "mal", "wohl",
    "etwa", "zwar", "eher", "gar", "kaum", "fast", "ganz", "immer", "wieder", "dann", "nun",
    "hier", "dort", "dabei", "dazu", "davon", "darauf", "daran", "darin", "dadurch", "damit",
    "es", "er", "sie", "ihr", "ihm", "ihn", "sich", "man", "wer", "was", "welche", "welcher",
    "dieser", "diese", "dieses", "diesen", "diesem", "jener", "jede", "jeder", "jedes", "alle",
    "ist", "sind", "war", "waren", "sein", "hat", "haben", "hatte", "wird", "werden", "wurde",
    "wurden", "kann", "können", "muss", "müssen", "soll", "sollte", "würde", "würden",
)


def load_phrase_file(path: str | Path) -> tuple[str, ...]:
    """Liest eine Phrasenliste (eine Phrase pro Zeile, ``#``-Kommentare)."""
    phrases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip().lower()
        if line:
            phrases.append(" ".join(line.split()))
    return tuple(dict.fromkeys(phrases))
