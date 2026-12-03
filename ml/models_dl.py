"""Proposed deep-learning models (PyTorch).

* FTTransformer        - Feature-Tokenizer Transformer for the structured transplant record.
* ClinicalTextNet      - Bio_ClinicalBERT token embeddings -> Transformer layer -> attention pooling.
* GraftFusionNet       - multimodal model: tabular feature tokens cross-attend to clinical-note tokens,
                         gated fusion of both modalities, modality dropout for missing notes.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split


def _encoder(d: int, heads: int, layers: int, dropout: float) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=2 * d, dropout=dropout,
                                       activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class NumericTokenizer(nn.Module):
    """x[B, F] -> [CLS] + one d-dim token per feature (value * W_f + b_f)."""

    def __init__(self, n_features: int, d: int):
        super().__init__()
        bound = 1 / math.sqrt(d)
        self.weight = nn.Parameter(torch.empty(n_features, d).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(n_features, d).uniform_(-bound, bound))
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)

    def forward(self, x):
        tok = x.unsqueeze(-1) * self.weight + self.bias
        return torch.cat([self.cls.expand(x.shape[0], -1, -1), tok], dim=1)


class TextProjector(nn.Module):
    """Projects frozen language-model embeddings and prepends a learned always-valid null token.

    A PCA basis (fit on training-split tokens, stored as buffers) first reduces the 768-d
    embeddings to ``pca_k`` dims. Inputs that are already reduced skip that step, which lets
    training run on pre-reduced tensors while inference/IG work on raw embeddings.
    """

    def __init__(self, in_dim: int, d: int, pca_k: int = 96, pool_stride: int = 2):
        super().__init__()
        self.pca_k = pca_k
        self.pool_stride = pool_stride
        self.register_buffer("pca_mean", torch.zeros(in_dim))
        self.register_buffer("pca_components", torch.eye(pca_k, in_dim))
        self.proj = nn.Sequential(nn.Dropout(0.1), nn.Linear(pca_k, d), nn.LayerNorm(d))
        self.null = nn.Parameter(torch.randn(1, 1, d) * 0.02)

    def reduce(self, emb):
        return (emb - self.pca_mean) @ self.pca_components.T

    def pool(self, emb, mask):
        """Masked mean-pooling of neighbouring tokens (differentiable, so token-level IG still works)."""
        s = self.pool_stride
        if s <= 1:
            return emb, mask
        b, n, k = emb.shape
        pad = (-n) % s
        if pad:
            emb = F.pad(emb, (0, 0, 0, pad))
            mask = F.pad(mask, (0, pad), value=False)
        m = mask.to(emb.dtype).view(b, -1, s)
        total = (emb * mask.to(emb.dtype).unsqueeze(-1)).view(b, -1, s, k).sum(2)
        cnt = m.sum(2)
        return total / cnt.clamp(min=1.0).unsqueeze(-1), cnt > 0

    def forward(self, emb, mask):
        if emb.shape[-1] != self.pca_k:
            emb = self.reduce(emb)
        emb, mask = self.pool(emb, mask)
        b = emb.shape[0]
        t = torch.cat([self.null.expand(b, -1, -1), self.proj(emb)], dim=1)
        m = torch.cat([torch.ones(b, 1, dtype=torch.bool, device=mask.device), mask], dim=1)
        return t, m


class TokenFFN(nn.Module):
    """Residual position-wise refinement of language-model tokens (they are already contextual)."""

    def __init__(self, d: int, dropout: float):
        super().__init__()
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))

    def forward(self, t):
        return t + self.ff(t)


class AttentionPool(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))

    def forward(self, h, m):
        s = self.score(h).squeeze(-1).masked_fill(~m, float("-inf"))
        a = torch.softmax(s, dim=-1)
        return torch.bmm(a.unsqueeze(1), h).squeeze(1), a


def _head(d: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))


class _Base(nn.Module):
    uses_tab = True
    uses_text = False

    def encode_text(self, text, mask):
        return None, None

    def predict_from(self, x_tab, t, m):
        raise NotImplementedError

    def forward(self, x_tab, text=None, mask=None):
        t, m = self.encode_text(text, mask) if self.uses_text else (None, None)
        return self.predict_from(x_tab, t, m)


class FTTransformer(_Base):
    def __init__(self, n_features: int, d: int = 48, heads: int = 4, layers: int = 3, dropout: float = 0.15, **_):
        super().__init__()
        self.tokenizer = NumericTokenizer(n_features, d)
        self.encoder = _encoder(d, heads, layers, dropout)
        self.norm = nn.LayerNorm(d)
        self.out = _head(d, dropout)

    def predict_from(self, x_tab, t, m):
        h = self.encoder(self.tokenizer(x_tab))
        return self.out(self.norm(h[:, 0])).squeeze(-1), {}


class ClinicalTextNet(_Base):
    uses_tab = False
    uses_text = True

    def __init__(self, n_features: int = 0, bert_dim: int = 768, d: int = 64, heads: int = 4, dropout: float = 0.2,
                 pca_k: int = 96, **_):
        super().__init__()
        self.projector = TextProjector(bert_dim, d, pca_k)
        self.refine = TokenFFN(d, dropout)
        self.pool = AttentionPool(d)
        self.norm = nn.LayerNorm(d)
        self.out = _head(d, dropout)

    def encode_text(self, text, mask):
        t, m = self.projector(text, mask)
        return self.refine(t), m

    def predict_from(self, x_tab, t, m):
        v, a = self.pool(t, m)
        logit = self.out(self.norm(v)).squeeze(-1)
        if x_tab is not None and x_tab.shape[0] != logit.shape[0]:
            logit = logit.expand(x_tab.shape[0])
        return logit, {"text_attention": a[:, 1:]}


class GraftFusionNet(_Base):
    uses_text = True

    def __init__(self, n_features: int, bert_dim: int = 768, d: int = 64, heads: int = 4, tab_layers: int = 2,
                 dropout: float = 0.2, modality_dropout: float = 0.25, pca_k: int = 96, **_):
        super().__init__()
        self.modality_dropout = modality_dropout
        self.tokenizer = NumericTokenizer(n_features, d)
        self.tab_encoder = _encoder(d, heads, tab_layers, dropout)
        self.projector = TextProjector(bert_dim, d, pca_k)
        self.refine = TokenFFN(d, dropout)
        self.cross_norm = nn.LayerNorm(d)
        self.cross = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.cross_ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.pool = AttentionPool(d)
        self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.Sigmoid())
        self.norm = nn.LayerNorm(d)
        self.out = _head(d, dropout)

    def encode_text(self, text, mask):
        t, m = self.projector(text, mask)
        if self.training and self.modality_dropout > 0:
            drop = torch.rand(m.shape[0], device=m.device) < self.modality_dropout
            if bool(drop.any()):
                m = m.clone()
                m[drop, 1:] = False
        return self.refine(t), m

    def predict_from(self, x_tab, t, m):
        b = x_tab.shape[0]
        if t.shape[0] != b:
            t, m = t.expand(b, -1, -1), m.expand(b, -1)
        tab = self.tab_encoder(self.tokenizer(x_tab))
        c, w = self.cross(self.cross_norm(tab), t, t, key_padding_mask=~m, need_weights=True, average_attn_weights=True)
        tab = tab + c
        tab = tab + self.cross_ff(tab)
        v = tab[:, 0]
        s, a = self.pool(t, m)
        g = self.gate(torch.cat([v, s], dim=-1))
        z = self.norm(g * v + (1 - g) * s)
        return self.out(z).squeeze(-1), {"text_attention": a[:, 1:], "cross_attention": w[:, 0, 1:], "tab_weight": g.mean(-1)}


ARCHS = {"ft_transformer": FTTransformer, "clinical_text": ClinicalTextNet, "graft_fusion": GraftFusionNet}

DEFAULT_TRAIN = dict(epochs=200, lr=1e-3, weight_decay=1e-4, batch_size=32, patience=30, val_frac=0.15)
ARCH_TRAIN = {"ft_transformer": dict(lr=5e-4), "clinical_text": dict(lr=5e-4), "graft_fusion": dict(lr=5e-4)}


class TorchModel:
    """sklearn-style wrapper with stratified early stopping, MC-dropout and serialisation."""

    def __init__(self, arch: str, n_features: int, params: dict | None = None, train: dict | None = None, seed: int = 42):
        self.arch = arch
        self.n_features = n_features
        self.params = dict(params or {})
        self.train_cfg = {**DEFAULT_TRAIN, **ARCH_TRAIN.get(arch, {}), **(train or {})}
        self.seed = seed
        self.net: _Base | None = None
        self.epochs_trained = 0

    @property
    def uses_text(self) -> bool:
        return ARCHS[self.arch].uses_text

    @property
    def uses_tab(self) -> bool:
        return ARCHS[self.arch].uses_tab

    def _build(self):
        torch.manual_seed(self.seed)
        self.net = ARCHS[self.arch](n_features=self.n_features, **self.params)

    def _batch(self, X, T, M, idx):
        x = torch.as_tensor(X[idx], dtype=torch.float32)
        if not self.uses_text:
            return x, None, None
        mask = M[idx]
        n = max(1, int(mask.any(axis=0).nonzero()[0].max()) + 1) if mask.any() else 1
        return x, torch.as_tensor(T[idx, :n], dtype=torch.float32), torch.as_tensor(mask[:, :n], dtype=torch.bool)

    def fit(self, X, y, T=None, M=None):
        cfg = self.train_cfg
        y = np.asarray(y).astype(np.float32)
        idx = np.arange(len(y))
        tr, va = train_test_split(idx, test_size=cfg["val_frac"], stratify=y, random_state=self.seed)
        self._build()
        if self.uses_text:
            T, M = self._fit_pca(T, M, tr)
        opt = torch.optim.AdamW(self.net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        rng = np.random.default_rng(self.seed)
        xv, tv, mv = self._batch(X, T, M, va)
        yv = torch.as_tensor(y[va])
        best, best_state, wait = float("inf"), None, 0
        for epoch in range(cfg["epochs"]):
            self.net.train()
            perm = tr[rng.permutation(len(tr))]
            for s in range(0, len(perm), cfg["batch_size"]):
                b = perm[s:s + cfg["batch_size"]]
                if len(b) < 2:
                    continue
                xb, tb, mb = self._batch(X, T, M, b)
                logits, _ = self.net(xb, tb, mb)
                loss = F.binary_cross_entropy_with_logits(logits, torch.as_tensor(y[b]))
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            self.net.eval()
            with torch.no_grad():
                vl = F.binary_cross_entropy_with_logits(self.net(xv, tv, mv)[0], yv).item()
            if vl < best - 1e-4:
                best, best_state, wait = vl, copy.deepcopy(self.net.state_dict()), 0
            else:
                wait += 1
                if wait >= cfg["patience"]:
                    break
        self.epochs_trained = epoch + 1
        self.best_val_loss = best
        self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def _fit_pca(self, T, M, train_idx, max_tokens: int = 20000):
        """Fit the token PCA on training-split tokens only; return pre-reduced (T, M) for fast training."""
        proj = self.net.projector
        n_len = max(1, int(M.any(axis=0).nonzero()[0].max()) + 1)
        tokens = T[train_idx, :n_len][M[train_idx, :n_len]]
        rng = np.random.default_rng(self.seed)
        if len(tokens) > max_tokens:
            tokens = tokens[rng.choice(len(tokens), max_tokens, replace=False)]
        tokens = torch.as_tensor(tokens, dtype=torch.float32)
        mean = tokens.mean(0)
        _, _, vh = torch.linalg.svd(tokens - mean, full_matrices=False)
        with torch.no_grad():
            proj.pca_mean.copy_(mean)
            proj.pca_components.copy_(vh[:proj.pca_k])
        reduced = np.empty((len(T), n_len, proj.pca_k), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(T), 32):
                reduced[s:s + 32] = proj.reduce(torch.as_tensor(T[s:s + 32, :n_len], dtype=torch.float32)).numpy()
        return reduced, M[:, :n_len]

    def predict_proba(self, X, T=None, M=None, mc_samples: int = 0, batch_size: int = 128):
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        means, stds = [], []
        for s in range(0, n, batch_size):
            idx = np.arange(s, min(n, s + batch_size))
            xb, tb, mb = self._batch(X, T, M, idx)
            with torch.no_grad():
                if mc_samples:
                    enable_mc_dropout(self.net)
                    ps = torch.stack([torch.sigmoid(self.net(xb, tb, mb)[0]) for _ in range(mc_samples)])
                    self.net.eval()
                    means.append(ps.mean(0).numpy())
                    stds.append(ps.std(0).numpy())
                else:
                    means.append(torch.sigmoid(self.net(xb, tb, mb)[0]).numpy())
        mean = np.concatenate(means)
        return (mean, np.concatenate(stds)) if mc_samples else mean

    def state(self) -> dict:
        return dict(arch=self.arch, n_features=self.n_features, params=self.params, train=self.train_cfg,
                    seed=self.seed, epochs_trained=self.epochs_trained, state_dict=self.net.state_dict())

    @classmethod
    def from_state(cls, st: dict) -> "TorchModel":
        m = cls(st["arch"], st["n_features"], st["params"], st.get("train"), st.get("seed", 42))
        m._build()
        m.net.load_state_dict(st["state_dict"])
        m.net.eval()
        m.epochs_trained = st.get("epochs_trained", 0)
        return m


def enable_mc_dropout(net: nn.Module):
    net.eval()
    for mod in net.modules():
        if isinstance(mod, nn.Dropout):
            mod.train()
