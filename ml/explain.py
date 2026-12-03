"""Explainable-AI utilities.

* Monte-Carlo permutation Shapley values (interventional SHAP) on the raw clinical variables -
  model-agnostic, so the same explanation is available for tree ensembles, transformers and the
  multimodal fusion model. Antithetic permutations are used for variance reduction.
* Integrated Gradients over clinical-language-model token embeddings -> word and sentence level
  evidence highlighting in the note.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import torch


def shapley_values(predict_fn, x_row: dict, background: pd.DataFrame, features: list[str],
                   n_perm: int = 24, seed: int = 0):
    rng = np.random.default_rng(seed)
    nf = len(features)
    x = np.array([x_row.get(f) for f in features], dtype=object)
    bg = background[features].astype(object).where(background[features].notna(), None).values
    perms = []
    for _ in range(n_perm):
        p = rng.permutation(nf)
        perms.extend([p, p[::-1]])
    perms = np.array(perms)
    ranks = np.argsort(perms, axis=1)                                     # position of each feature
    steps = np.arange(nf + 1)[None, :, None]
    mask = ranks[:, None, :] < steps                                      # [P, F+1, F]
    base_rows = bg[rng.integers(0, len(bg), size=len(perms))]             # [P, F]
    blocks = np.where(mask, x[None, None, :], base_rows[:, None, :])
    flat = pd.DataFrame(blocks.reshape(-1, nf), columns=features)
    preds = np.asarray(predict_fn(flat), dtype=float).reshape(len(perms), nf + 1)
    phi = np.zeros(nf)
    diffs = np.diff(preds, axis=1)                                        # [P, F]
    for k in range(len(perms)):
        phi[perms[k]] += diffs[k]
    phi /= len(perms)
    return phi, float(preds[:, 0].mean()), float(preds[:, -1].mean())


def integrated_gradients_text(net, x_tab, emb, mask, steps: int = 32) -> np.ndarray:
    """Signed per-token attribution of the risk logit w.r.t. the language-model embeddings."""
    net.eval()
    emb_t = torch.as_tensor(emb, dtype=torch.float32)
    mask_t = torch.as_tensor(mask, dtype=torch.bool)
    alphas = torch.linspace(1.0 / steps, 1.0, steps).view(-1, 1, 1)
    inp = (alphas * emb_t).detach().requires_grad_(True)
    m = mask_t.expand(steps, -1)
    xt = torch.as_tensor(x_tab, dtype=torch.float32).expand(steps, -1) if x_tab is not None else torch.zeros(steps, 1)
    logits, _ = net(xt, inp, m)
    grads = torch.autograd.grad(logits.sum(), inp)[0]
    return (emb_t[0] * grads.mean(0)).sum(-1).detach().numpy()


def attention_scores(net, x_tab, emb, mask) -> np.ndarray:
    """Per-token attention; pooled positions are expanded back to the original tokens."""
    with torch.no_grad():
        xt = torch.as_tensor(x_tab, dtype=torch.float32) if x_tab is not None else torch.zeros(1, 1)
        _, aux = net(xt, torch.as_tensor(emb, dtype=torch.float32), torch.as_tensor(mask, dtype=torch.bool))
    key = "cross_attention" if "cross_attention" in aux else "text_attention"
    att = aux[key][0].numpy()
    stride = getattr(getattr(net, "projector", None), "pool_stride", 1)
    return np.repeat(att / max(stride, 1), stride)[: np.asarray(emb).shape[1]]


def words_from_tokens(text: str, offsets, scores) -> list[list]:
    words: list[list] = []
    for (s, e), sc in zip(offsets, scores):
        if e <= s:
            continue
        if words and s == words[-1][1]:
            words[-1][1] = e
            words[-1][2] += float(sc)
        else:
            words.append([s, e, float(sc)])
    return words


STOPWORDS = set("""a an and are as at be been but by for from had has have he her his in into is it its of on or she
status post the their there this to was were with within without per plan note patient day""".split())


def text_evidence(text: str, offsets, scores, sentence_spans, top_k: int = 8) -> dict:
    words = words_from_tokens(text, offsets, scores)
    scale = max((abs(w[2]) for w in words), default=0.0) or 1.0
    spans = [dict(start=s, end=e, score=round(sc / scale, 4)) for s, e, sc in words]
    seen, pos, neg = set(), [], []
    for s, e, sc in sorted(words, key=lambda w: -abs(w[2])):
        token = re.sub(r"[^\w+/\-.]", "", text[s:e]).strip(".").lower()
        if len(token) < 2 or token in seen or token in STOPWORDS or not re.search(r"[a-z]", token):
            continue
        seen.add(token)
        (pos if sc > 0 else neg).append(dict(word=text[s:e].strip(".,;()"), score=round(sc / scale, 4)))
    sentences = []
    for s0, s1 in sentence_spans:
        total = sum(sc for s, e, sc in words if s >= s0 and e <= s1)
        sentences.append(dict(start=s0, end=s1, text=text[s0:s1].strip(), score=round(total / scale, 4)))
    ranked = sorted(sentences, key=lambda x: -abs(x["score"]))
    return dict(spans=spans, top_risk_words=pos[:top_k], top_protective_words=neg[:top_k], sentences=ranked[:6])
