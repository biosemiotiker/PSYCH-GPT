import random
from pathlib import Path

import pytest

_NOUNS = ("Studie Patient Befund Hypothese Modell Gehirn Sprache Analyse Methode Ergebnis Theorie Daten "
          "Probe Kohorte Region Signal Netzwerk Effekt Faktor Prozess Struktur Verlauf Therapie").split()
_VERBS = "zeigt untersucht bestätigt widerlegt beschreibt erklärt misst verändert beeinflusst prüft".split()
_ADJ = "neue klinische starke schwache frühe späte zentrale kleine große auffällige".split()
_FW = "und aber doch eben halt ja wohl zwar eher noch schon nur auch".split()


def _sentence(rng: random.Random, n_words: int, style: str) -> str:
    words = []
    for i in range(n_words):
        r = rng.random()
        if style == "human" and r < 0.18:
            words.append(rng.choice(_FW))
        elif r < 0.5:
            words.append(rng.choice(_NOUNS).lower())
        elif r < 0.7:
            words.append(rng.choice(_VERBS))
        else:
            words.append(rng.choice(_ADJ))
    if style == "ai":
        words = rng.choice(["darüber hinaus", "zudem", "insgesamt lässt sich festhalten",
                            "es ist wichtig zu beachten"]).split() + words
        if rng.random() < 0.4:
            words += ["vielschichtig", "nahtlos", "und", "ganzheitlich"]
    s = " ".join(words)
    return s[0].upper() + s[1:] + "."


def make_doc(rng: random.Random, style: str, n_sent: int = 40) -> str:
    out = []
    for _ in range(n_sent):
        n = rng.randint(4, 30) if style == "human" else rng.randint(14, 18)
        out.append(_sentence(rng, n, style))
    return " ".join(out)


@pytest.fixture
def synthetic_corpus(tmp_path: Path) -> Path:
    rng = random.Random(1)
    for label in ("human", "ai"):
        d = tmp_path / label / "essay"
        d.mkdir(parents=True)
        for i in range(10):
            (d / f"{label}_{i:02d}.txt").write_text(make_doc(rng, label), encoding="utf-8")
    return tmp_path


@pytest.fixture
def null_corpus(tmp_path: Path) -> Path:
    """Beide Klassen stammen aus demselben Generator: der Index darf nichts lernen."""
    rng = random.Random(7)
    for label in ("human", "ai"):
        d = tmp_path / label
        d.mkdir(parents=True)
        for i in range(12):
            (d / f"{label}_{i:02d}.txt").write_text(make_doc(rng, "human"), encoding="utf-8")
    return tmp_path
