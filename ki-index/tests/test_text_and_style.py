import math

from ki_index.stylometry import count_phrases, mtld, style_features
from ki_index.textproc import chunk_text, split_sentences, tokenize


def test_sentence_split_respects_german_abbreviations():
    text = ("Das zeigt z. B. die Studie von Dr. Meier. Am 3. Mai 2021 begann sie. "
            "Vgl. dazu Kap. 4, d. h. den Methodenteil! Ist das klar? Ja.")
    s = split_sentences(text)
    assert s == ["Das zeigt z. B. die Studie von Dr. Meier.", "Am 3. Mai 2021 begann sie.",
                 "Vgl. dazu Kap. 4, d. h. den Methodenteil!", "Ist das klar?", "Ja."]


def test_list_lines_are_sentences():
    s = split_sentences("Einleitung:\n- erster Punkt\n- zweiter Punkt")
    assert len(s) == 3


def test_tokenize_keeps_umlauts_and_compounds():
    assert tokenize("Die Ärztin prüft Bio-Marker, 2021.") == ["die", "ärztin", "prüft", "bio-marker"]


def test_chunking_merges_short_tail():
    text = " ".join(["Das ist ein kurzer Satz mit neun Wörtern hier."] * 70)  # 630 Wörter
    chunks = chunk_text(text, target_words=250, min_words=150)
    lens = [len(tokenize(c)) for c in chunks]
    assert sum(lens) == 630 and all(l >= 150 for l in lens) and len(chunks) == 2


def test_mtld_orders_diversity():
    low = ["a", "b"] * 100
    high = [f"w{i}" for i in range(200)]
    assert mtld(high) > 10 * mtld(low)
    assert math.isnan(mtld(["a"] * 3))


def test_phrase_counting_uses_word_boundaries():
    toks = tokenize("Darüber hinaus gilt: zudem, aber nicht zudemals. Darüber hinaus!")
    assert count_phrases(toks, ("darüber hinaus", "zudem")) == 3


def test_style_features_are_finite():
    f = style_features("Wir prüfen – vorsichtig – die Hypothese. Daten, Modelle und Theorien helfen; "
                       "darüber hinaus ist es wichtig zu beachten, dass Effekte klein sind.")
    assert f["dash_rate"] > 0 and f["triad_rate"] > 0 and f["marker_rate_prior"] > 0
    assert f["first_person_rate"] > 0
    assert all(isinstance(v, float) for v in f.values())
