"""Kommandozeile: ``python -m ki_index <befehl> ...``"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np


def _lm_config(a) -> dict | None:
    if not a.lm:
        return None
    return {"observer": a.observer, "performer": None if a.no_binoculars else a.performer,
            "max_tokens": a.max_tokens, "device": a.device}


def _ref_params(a) -> dict:
    return {"n_mfw": a.n_mfw, "n_markers": a.n_markers, "marker_min_docs": a.marker_min_docs,
            "gi_iterations": a.gi_iterations}


def _model_kwargs(a) -> dict:
    return {"C": a.C, "calibration": a.calibration, "cal_folds": a.cal_folds,
            "target_fpr": a.target_fpr, "ref_params": _ref_params(a)}


def _load_features(path: str, genre: str | None):
    bundle = joblib.load(path)
    df = bundle["df"]
    if genre:
        df = df[df["genre"] == genre]
        if df.empty:
            sys.exit(f"Keine Abschnitte der Gattung '{genre}'.")
    return df, bundle["config"]


def cmd_extract(a) -> None:
    from .features import ExtractionConfig, extract, load_corpus, resolve_markers

    cfg = ExtractionConfig(chunk_words=a.chunk_words, min_chunk_words=a.min_chunk_words,
                           markers=resolve_markers(a.marker_file), lm=_lm_config(a))
    docs = load_corpus(a.corpus)
    df = extract(docs, cfg, cache_dir=a.cache)
    joblib.dump({"df": df, "config": asdict(cfg)}, a.out)
    n = df.groupby("label")["doc_id"].nunique().to_dict()
    print(f"{len(df)} Abschnitte aus {n.get(0, 0)} eigenen und {n.get(1, 0)} KI-Dokumenten → {a.out}")


def cmd_train(a) -> None:
    from .model import KIIndex

    df, cfg = _load_features(a.features, a.genre)
    m = KIIndex(random_state=a.seed, **_model_kwargs(a)).fit(df)
    m.extraction_config = cfg
    m.save(a.out)
    print(f"Modell gespeichert: {a.out}")
    print(f"Schwelle (Dokument, Ziel-FPR {a.target_fpr:.0%}): {m.threshold_:.3f} "
          f"– empirische FPR-Auflösung {m.meta['fpr_resolution']:.3f}")
    print("\nWichtigste Gewichte (β je SD der eigenen Texte):")
    for k, v in m.coefficients().head(12).items():
        print(f"  {k:<22} {v:+.3f}")


def cmd_evaluate(a) -> None:
    from .evaluate import run

    df, _ = _load_features(a.features, a.genre)
    s = run(df, a.out_dir, _model_kwargs(a), folds=a.folds, n_boot=a.n_boot, random_state=a.seed)
    print(f"AUC Abschnitt {s['auc_chunk']:.3f} [{s['auc_chunk_ci'][0]:.3f}, {s['auc_chunk_ci'][1]:.3f}], "
          f"AUC Dokument {s['auc_doc']:.3f}; FPR/TPR bei Vorab-Schwelle "
          f"{s['fpr_threshold']:.3f}/{s['tpr_threshold']:.3f}")
    print(f"Bericht: {s['report']}")


def cmd_score(a) -> None:
    from .features import ExtractionConfig, extract, load_documents
    from .model import KIIndex

    m = KIIndex.load(a.model)
    cfg_d = dict(m.extraction_config)
    cfg_d["markers"] = tuple(cfg_d["markers"])
    if cfg_d.get("lm") and a.device:
        cfg_d["lm"]["device"] = a.device
    cfg = ExtractionConfig(**cfg_d)
    df = extract(load_documents(a.files), cfg, cache_dir=a.cache, progress=False)
    res = m.score_documents(df)
    if a.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return
    for r in res:
        flag = "AUFFÄLLIG" if r["above_threshold"] else "unauffällig"
        print(f"\n{r['doc_id']}  ({r['n_words']} Wörter, {r['n_chunks']} Abschnitte)")
        print(f"  KI-Index: {r['index_mean']:.3f} (max. {r['index_max']:.3f}) – Schwelle {r['threshold']:.3f} → {flag}")
        if "delta_mfw_z" in r:
            print(f"  Stilistische Entfernung vom eigenen Profil (Delta, z): {r['delta_mfw_z']:+.2f}")
        print("  Verlauf je Abschnitt: " + " ".join(f"{v:.2f}" for v in r["chunk_index"]))
        print("  Größte Beiträge zum Logit: " + ", ".join(f"{k} {v:+.2f}" for k, v in r["top_contributions"].items()))
        if r["n_words"] < 150:
            print("  Hinweis: Unter ca. 150 Wörtern sind die Merkmale stark verrauscht.")


def cmd_markers(a) -> None:
    from .reference import excess_vocabulary

    df, _ = _load_features(a.features, a.genre)
    ev = excess_vocabulary(list(df["counts"]), df["label"].to_numpy(), df["doc_id"].to_numpy(), a.marker_min_docs)
    with np.printoptions(precision=2):
        print("Im KI-Korpus überrepräsentiert:")
        print(ev.head(a.top).to_string(index=False))
        print("\nIm eigenen Korpus überrepräsentiert:")
        print(ev.sort_values("z").head(a.top).to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ki_index", description="Persönlicher, kalibrierter KI-Index für Texte.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def model_args(sp):
        sp.add_argument("--genre", help="nur diese Gattung (Unterordner) verwenden")
        sp.add_argument("--C", type=float, default=0.5, help="inverse L2-Regularisierung")
        sp.add_argument("--calibration", choices=["sigmoid", "isotonic"], default="sigmoid")
        sp.add_argument("--cal-folds", type=int, default=5)
        sp.add_argument("--target-fpr", type=float, default=0.01)
        sp.add_argument("--n-mfw", type=int, default=150)
        sp.add_argument("--n-markers", type=int, default=40)
        sp.add_argument("--marker-min-docs", type=int, default=3)
        sp.add_argument("--gi-iterations", type=int, default=100)
        sp.add_argument("--seed", type=int, default=0)

    e = sub.add_parser("extract", help="Merkmale aus einem Korpus extrahieren")
    e.add_argument("--corpus", required=True)
    e.add_argument("--out", default="features.pkl")
    e.add_argument("--chunk-words", type=int, default=250)
    e.add_argument("--min-chunk-words", type=int, default=150)
    e.add_argument("--marker-file")
    e.add_argument("--lm", action="store_true", help="Sprachmodell-Merkmale berechnen")
    e.add_argument("--observer", default="Qwen/Qwen2.5-1.5B")
    e.add_argument("--performer", default="Qwen/Qwen2.5-1.5B-Instruct")
    e.add_argument("--no-binoculars", action="store_true")
    e.add_argument("--max-tokens", type=int, default=1024)
    e.add_argument("--device")
    e.add_argument("--cache", default=".ki_index_cache")
    e.set_defaults(func=cmd_extract)

    t = sub.add_parser("train", help="Index trainieren und kalibrieren")
    t.add_argument("--features", required=True)
    t.add_argument("--out", default="ki_index_model.joblib")
    model_args(t)
    t.set_defaults(func=cmd_train)

    v = sub.add_parser("evaluate", help="verschachtelte Kreuzvalidierung mit Bericht")
    v.add_argument("--features", required=True)
    v.add_argument("--out-dir", default="bericht")
    v.add_argument("--folds", type=int, default=5)
    v.add_argument("--n-boot", type=int, default=1000)
    model_args(v)
    v.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("score", help="neue Texte bewerten")
    s.add_argument("--model", required=True)
    s.add_argument("files", nargs="+")
    s.add_argument("--json", action="store_true")
    s.add_argument("--device")
    s.add_argument("--cache", default=".ki_index_cache")
    s.set_defaults(func=cmd_score)

    mk = sub.add_parser("markers", help="datengetriebenes Exzessvokabular anzeigen")
    mk.add_argument("--features", required=True)
    mk.add_argument("--genre")
    mk.add_argument("--top", type=int, default=30)
    mk.add_argument("--marker-min-docs", type=int, default=3)
    mk.set_defaults(func=cmd_markers)
    return p


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
