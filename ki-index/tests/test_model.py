import json

import numpy as np
import pytest

from ki_index import cli
from ki_index.evaluate import nested_cv, summarize
from ki_index.features import ExtractionConfig, extract, load_corpus
from ki_index.model import KIIndex
from ki_index.reference import ReferenceFeatures, excess_vocabulary

FAST = {"C": 0.5, "cal_folds": 3, "ref_params": {"gi_iterations": 20, "n_mfw": 60, "marker_min_docs": 2}}


def _df(corpus):
    return extract(load_corpus(corpus), ExtractionConfig(chunk_words=120, min_chunk_words=60), progress=False)


def test_excess_vocabulary_finds_planted_markers(synthetic_corpus):
    df = _df(synthetic_corpus)
    ev = excess_vocabulary(list(df["counts"]), df["label"].to_numpy(), df["doc_id"].to_numpy())
    top_ai = set(ev.head(15).ngram)
    assert {"zudem", "nahtlos"} & top_ai
    top_h = set(ev.sort_values("z").head(15).ngram)
    assert {"eben", "halt", "doch", "zwar"} & top_h


def test_reference_features_crossfit_differs_from_full(synthetic_corpus):
    df = _df(synthetic_corpus)
    y = df["label"].to_numpy()
    rf = ReferenceFeatures(gi_iterations=10, n_mfw=50, marker_min_docs=2)
    Ztr = rf.fit_transform(df, y)
    Zfull = rf.transform(df)
    assert Ztr.shape == Zfull.shape == (len(df), len(rf.feature_names_))
    j = rf.feature_names_.index("delta_mfw")
    # In-sample-Delta der eigenen Texte ist kleiner als das cross-gefittete (Leckage-Effekt)
    h = y == 0
    assert Zfull[h, j].mean() < Ztr[h, j].mean()
    # Basismerkmale sind an den eigenen Texten standardisiert
    k = rf.feature_names_.index("sent_len_cv")
    assert abs(Ztr[h, k].mean()) < 1e-9 and abs(Ztr[h, k].std() - 1) < 1e-9


def test_separable_corpus_gets_high_auc(synthetic_corpus):
    df = _df(synthetic_corpus)
    pred = nested_cv(df, FAST, folds=3)
    s = summarize(pred, n_boot=50)
    assert s["auc_doc"] > 0.95 and s["auc_chunk"] > 0.9
    assert 0 <= s["brier_chunk"] < 0.15
    # Regression: Gleichstände an der Clipping-Grenze dürfen keine Fehlalarme erzeugen
    assert s["fpr_threshold"] <= 0.2


def test_null_corpus_shows_no_leakage(null_corpus):
    """Identisch verteilte Klassen: eine AUC deutlich über 0,5 wiese auf Leckage hin."""
    df = _df(null_corpus)
    pred = nested_cv(df, FAST, folds=4)
    s = summarize(pred, n_boot=50)
    assert s["auc_chunk"] < 0.7


def test_model_roundtrip_and_explanations(synthetic_corpus, tmp_path):
    df = _df(synthetic_corpus)
    m = KIIndex(**FAST).fit(df)
    p = m.predict_proba(df)
    assert np.all((p > 0) & (p < 1))
    contrib = m.explain(df)
    clf = m.pipeline_.named_steps["clf"]
    np.testing.assert_allclose(contrib.sum(axis=1) + clf.intercept_[0], m.decision_function(df), rtol=1e-8)
    path = tmp_path / "m.joblib"
    m.save(path)
    m2 = KIIndex.load(path)
    np.testing.assert_allclose(m2.predict_proba(df), p)
    assert json.loads((tmp_path / "m.joblib.json").read_text())["meta"]["n_docs_ai"] == 10
    res = m.score_documents(df[df.doc_id == df.doc_id.iloc[0]])
    assert res[0]["n_chunks"] >= 1 and "delta_mfw_z" in res[0]


def test_cli_end_to_end(synthetic_corpus, tmp_path, capsys):
    feats = tmp_path / "f.pkl"
    model = tmp_path / "m.joblib"
    cli.main(["extract", "--corpus", str(synthetic_corpus), "--out", str(feats), "--chunk-words", "120",
              "--min-chunk-words", "60"])
    common = ["--features", str(feats), "--cal-folds", "3", "--gi-iterations", "10", "--marker-min-docs", "2"]
    cli.main(["train", *common, "--out", str(model)])
    cli.main(["evaluate", *common, "--out-dir", str(tmp_path / "rep"), "--folds", "3", "--n-boot", "20"])
    assert (tmp_path / "rep" / "bericht.md").exists() and (tmp_path / "rep" / "roc.png").exists()
    target = next((synthetic_corpus / "ai" / "essay").glob("*.txt"))
    capsys.readouterr()
    cli.main(["score", "--model", str(model), "--json", str(target)])
    out = json.loads(capsys.readouterr().out)
    assert out[0]["index_mean"] > 0.5
    cli.main(["markers", "--features", str(feats), "--top", "5", "--marker-min-docs", "2"])


def test_training_requires_both_classes(synthetic_corpus):
    df = _df(synthetic_corpus)
    with pytest.raises(ValueError):
        KIIndex(**FAST).fit(df[df.label == 0])
