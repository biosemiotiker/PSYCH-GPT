"""Merkmale aus den Token-Wahrscheinlichkeiten kausaler Sprachmodelle.

Implementiert werden

* die mittlere Surprisal bzw. Log-Perplexität unter dem Beobachtermodell,
* die „Burstiness“ als Variationskoeffizient der satzweisen mittleren Surprisal,
* Fast-DetectGPT in der analytischen Form (Bao et al., 2024): die normalisierte
  Diskrepanz zwischen der Log-Likelihood des Textes und ihrem Erwartungswert unter der
  bedingten Verteilung des Modells,
* Binoculars (Hans et al., 2024): das Verhältnis aus Log-Perplexität und
  Kreuz-Perplexität zweier Modelle mit identischem Tokenizer. Die Rollen von Observer
  und Performer folgen der Referenzimplementierung der Autoren: Zähler ist die
  Log-Perplexität unter dem Performer, Nenner die Kreuzentropie der Performer-Log-
  Wahrscheinlichkeiten gegenüber der Observer-Verteilung.

Die Rechenkerne sind reine Funktionen auf Log-Wahrscheinlichkeiten und damit ohne
Modell-Download testbar. ``torch`` und ``transformers`` werden erst bei Bedarf geladen.
"""
from __future__ import annotations

import math
import warnings
from typing import Any

from .textproc import split_sentences

DEFAULT_OBSERVER = "Qwen/Qwen2.5-1.5B"
DEFAULT_PERFORMER = "Qwen/Qwen2.5-1.5B-Instruct"


# --------------------------------------------------------------------------- Rechenkerne
def fast_detect_from_logprobs(logp_score, logp_sample, target) -> float:
    """Analytische Fast-DetectGPT-Diskrepanz.

    ``logp_score``, ``logp_sample``: Tensoren [T, V] mit Log-Wahrscheinlichkeiten für die
    Positionen, die ``target`` [T] vorhersagen. Höhere Werte sprechen für maschinell
    erzeugten Text.
    """
    import torch

    ll = logp_score.gather(-1, target.unsqueeze(-1)).squeeze(-1).sum()
    p_sample = logp_sample.exp()
    mu = (p_sample * logp_score).sum(-1)
    var = (p_sample * logp_score.pow(2)).sum(-1) - mu.pow(2)
    denom = torch.sqrt(var.sum().clamp_min(1e-12))
    return float((ll - mu.sum()) / denom)


def binoculars_from_logprobs(logp_observer, logp_performer, target) -> float:
    """Binoculars-Score (niedrigere Werte sprechen für maschinell erzeugten Text)."""
    nll = -logp_performer.gather(-1, target.unsqueeze(-1)).squeeze(-1).mean()
    x_ent = -(logp_observer.exp() * logp_performer).sum(-1).mean()
    return float(nll / x_ent.clamp_min(1e-12))


def burstiness(token_nll: list[float], token_sentence: list[int], min_tokens: int = 3) -> float:
    """Variationskoeffizient der satzweisen mittleren Surprisal."""
    by_sent: dict[int, list[float]] = {}
    for v, s in zip(token_nll, token_sentence):
        by_sent.setdefault(s, []).append(v)
    means = [sum(v) / len(v) for v in by_sent.values() if len(v) >= min_tokens]
    if len(means) < 2:
        return float("nan")
    m = sum(means) / len(means)
    sd = math.sqrt(sum((x - m) ** 2 for x in means) / len(means))
    return sd / m if m > 0 else float("nan")


def _sentence_index_for_tokens(text: str, offsets: list[tuple[int, int]] | None, n_tokens: int,
                               window: int = 16) -> list[int]:
    """Ordnet jedem Token einen Satzindex zu (über Zeichen-Offsets, sonst feste Fenster)."""
    if offsets is not None:
        spans, pos = [], 0
        for s in split_sentences(text):
            i = text.find(s, pos)
            if i < 0:
                spans = []
                break
            spans.append((i, i + len(s)))
            pos = i + len(s)
        if spans:
            idx, k = [], 0
            for start, _ in offsets[:n_tokens]:
                while k < len(spans) - 1 and start >= spans[k][1]:
                    k += 1
                idx.append(k)
            return idx
    return [i // window for i in range(n_tokens)]


# --------------------------------------------------------------------------- Scorer
class LMScorer:
    """Berechnet alle LM-basierten Merkmale eines Abschnitts.

    Für Tests können bereits geladene Objekte übergeben werden
    (``tokenizer``, ``observer_model``, ``performer_model``).
    """

    def __init__(self, observer: str = DEFAULT_OBSERVER, performer: str | None = DEFAULT_PERFORMER,
                 device: str | None = None, max_tokens: int = 1024, dtype: str = "auto",
                 tokenizer: Any = None, observer_model: Any = None, performer_model: Any = None):
        self.observer_name = observer
        self.performer_name = performer
        self.max_tokens = max_tokens
        self.dtype = dtype
        self._device = device
        self.tokenizer = tokenizer
        self.observer = observer_model
        self.performer = performer_model
        self._loaded = observer_model is not None

    @property
    def config(self) -> dict:
        return {"observer": self.observer_name, "performer": self.performer_name,
                "max_tokens": self.max_tokens}

    def _load(self) -> None:
        if self._loaded:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = self._device or ("cuda" if torch.cuda.is_available() else
                                  "mps" if torch.backends.mps.is_available() else "cpu")
        if self.dtype == "auto":
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
        else:
            dtype = getattr(torch, self.dtype)
        self._device = device
        self.tokenizer = AutoTokenizer.from_pretrained(self.observer_name)
        self.observer = AutoModelForCausalLM.from_pretrained(self.observer_name, torch_dtype=dtype).to(device).eval()
        if self.performer_name:
            ptok = AutoTokenizer.from_pretrained(self.performer_name)
            if ptok.get_vocab() != self.tokenizer.get_vocab():
                raise ValueError("Observer und Performer müssen denselben Tokenizer verwenden (Binoculars).")
            self.performer = AutoModelForCausalLM.from_pretrained(self.performer_name, torch_dtype=dtype).to(device).eval()
        self._loaded = True

    def _encode(self, text: str):
        tok = self.tokenizer
        try:
            enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=self.max_tokens)
            offsets = [tuple(o) for o in enc["offset_mapping"]]
        except (NotImplementedError, TypeError, KeyError):
            enc = tok(text, truncation=True, max_length=self.max_tokens)
            offsets = None
        ids = list(enc["input_ids"])
        bos = getattr(tok, "bos_token_id", None)
        if bos is not None and (not ids or ids[0] != bos):
            ids = [bos] + ids[: self.max_tokens - 1]
            if offsets is not None:
                offsets = [(0, 0)] + offsets[: self.max_tokens - 1]
        return ids, offsets

    def score(self, text: str) -> dict[str, float]:
        import torch

        self._load()
        ids, offsets = self._encode(text)
        nan = float("nan")
        if len(ids) < 8:
            return {"lm_log_ppl": nan, "lm_surprisal_sd": nan, "lm_burstiness": nan,
                    "lm_fast_detect": nan, "lm_binoculars": nan}
        dev = next(self.observer.parameters()).device
        input_ids = torch.tensor([ids], device=dev)
        with torch.no_grad():
            lo = self.observer(input_ids).logits[0, :-1].float()
            lp = None
            if self.performer is not None:
                lp = self.performer(input_ids.to(next(self.performer.parameters()).device)).logits[0, :-1].float().to(dev)
        if lp is not None and lp.shape[-1] != lo.shape[-1]:
            v = min(lp.shape[-1], lo.shape[-1])
            warnings.warn("Vokabulargrößen von Observer und Performer weichen ab; kürze auf gemeinsame Größe.")
            lo, lp = lo[:, :v], lp[:, :v]
        target = input_ids[0, 1:]
        logp_o = torch.log_softmax(lo, -1)
        nll = (-logp_o.gather(-1, target.unsqueeze(-1)).squeeze(-1)).tolist()

        tgt_offsets = offsets[1:] if offsets is not None else None
        sent_idx = _sentence_index_for_tokens(text, tgt_offsets, len(nll))
        mean_nll = sum(nll) / len(nll)
        sd_nll = math.sqrt(sum((x - mean_nll) ** 2 for x in nll) / len(nll))
        out = {
            "lm_log_ppl": mean_nll,
            "lm_surprisal_sd": sd_nll,
            "lm_burstiness": burstiness(nll, sent_idx),
            "lm_fast_detect": fast_detect_from_logprobs(logp_o, logp_o, target),
            "lm_binoculars": nan,
        }
        if lp is not None:
            logp_p = torch.log_softmax(lp, -1)
            out["lm_binoculars"] = binoculars_from_logprobs(logp_o, logp_p, target)
        return out
