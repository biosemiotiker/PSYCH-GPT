import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from ki_index.lm_scores import (LMScorer, binoculars_from_logprobs, burstiness,  # noqa: E402
                                fast_detect_from_logprobs)


def test_fast_detect_matches_monte_carlo():
    g = torch.Generator().manual_seed(0)
    T, V = 12, 7
    logp = torch.log_softmax(torch.randn(T, V, generator=g) * 2, -1)
    target = torch.randint(0, V, (T,), generator=g)
    analytic = fast_detect_from_logprobs(logp, logp, target)
    samples = torch.distributions.Categorical(logits=logp).sample((200_000,))  # [N, T]
    ll_s = logp.gather(-1, samples.T).T.sum(-1)
    ll_x = logp.gather(-1, target[:, None]).sum()
    mc = (ll_x - ll_s.mean()) / ll_s.std()
    assert analytic == pytest.approx(float(mc), abs=0.02)


def test_binoculars_identity_and_ordering():
    g = torch.Generator().manual_seed(1)
    logp = torch.log_softmax(torch.randn(20, 9, generator=g) * 3, -1)
    likely = logp.argmax(-1)
    unlikely = logp.argmin(-1)
    # identische Modelle: Nenner = Entropie; wahrscheinliche Tokens → kleinerer Score
    assert binoculars_from_logprobs(logp, logp, likely) < binoculars_from_logprobs(logp, logp, unlikely)
    ent = -(logp.exp() * logp).sum(-1).mean()
    nll = -logp.gather(-1, likely[:, None]).mean()
    assert binoculars_from_logprobs(logp, logp, likely) == pytest.approx(float(nll / ent), rel=1e-6)


def test_burstiness():
    assert burstiness([1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1]) == 0
    assert burstiness([1, 1, 1, 3, 3, 3], [0, 0, 0, 1, 1, 1]) == pytest.approx(0.5)
    assert math.isnan(burstiness([1, 2], [0, 0]))


class _CharTokenizer:
    """Minimaler Tokenizer mit Offsets (Zeichen → ID), nur für Tests."""
    bos_token_id = 1

    def __call__(self, text, return_offsets_mapping=False, truncation=True, max_length=512):
        ids = [2 + (ord(c) % 60) for c in text][:max_length]
        enc = {"input_ids": ids}
        if return_offsets_mapping:
            enc["offset_mapping"] = [(i, i + 1) for i in range(len(ids))]
        return enc


def test_scorer_with_tiny_random_models():
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=64, n_positions=512, n_embd=32, n_layer=2, n_head=2)
    obs = transformers.GPT2LMHeadModel(cfg).eval()
    perf = transformers.GPT2LMHeadModel(cfg).eval()
    sc = LMScorer(tokenizer=_CharTokenizer(), observer_model=obs, performer_model=perf, max_tokens=400)
    out = sc.score("Das ist ein Satz. Hier folgt ein zweiter, etwas längerer Satz! Und noch einer?")
    assert set(out) == {"lm_log_ppl", "lm_surprisal_sd", "lm_burstiness", "lm_fast_detect", "lm_binoculars"}
    assert all(math.isfinite(v) for v in out.values())
    # Zufallsmodell ≈ Gleichverteilung: mittlere Surprisal nahe log(64)
    assert out["lm_log_ppl"] == pytest.approx(math.log(64), rel=0.15)
