"""Frozen clinical language-model encoder (Bio_ClinicalBERT) producing contextual token embeddings."""
from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict

import numpy as np

from config import CLINICAL_BERT, MAX_TEXT_TOKENS


class ClinicalBERTEncoder:
    dim = 768

    def __init__(self, name: str = CLINICAL_BERT, max_len: int = MAX_TEXT_TOKENS, cache_size: int = 64):
        self.name = name
        self.max_len = max_len
        self._tok = None
        self._model = None
        self._lock = threading.Lock()
        self.error: str | None = None
        self._cache: OrderedDict = OrderedDict()
        self._cache_size = cache_size

    def load(self) -> bool:
        if self._model is not None:
            return True
        if self.error:
            return False
        with self._lock:
            if self._model is not None:
                return True
            try:
                from transformers import AutoModel, AutoTokenizer
                from transformers.utils import logging as hf_logging
                hf_logging.set_verbosity_error()
                # use_safetensors=False skips the Hub probe for an automatic safetensors conversion
                try:
                    tok = AutoTokenizer.from_pretrained(self.name, local_files_only=True)
                    model = AutoModel.from_pretrained(self.name, local_files_only=True, use_safetensors=False)
                except Exception:
                    tok = AutoTokenizer.from_pretrained(self.name)
                    model = AutoModel.from_pretrained(self.name, use_safetensors=False)
                model.eval()
                self._tok, self._model = tok, model
            except Exception as exc:  # network / install problems degrade to tabular-only models
                self.error = f"{type(exc).__name__}: {exc}"
                return False
        return True

    @property
    def available(self) -> bool:
        return self.load()

    def encode(self, texts: list[str], batch_size: int = 8):
        """Return (embeddings [N, max_len, 768] float32, mask [N, max_len] bool, offsets list, truncated list)."""
        import torch
        if not self.load():
            raise RuntimeError(f"Clinical language model unavailable: {self.error}")
        embs, masks, offsets, truncated = [], [], [], []
        for i in range(0, len(texts), batch_size):
            chunk = [t or "" for t in texts[i:i + batch_size]]
            enc = self._tok(chunk, padding="max_length", truncation=True, max_length=self.max_len,
                            return_offsets_mapping=True, return_overflowing_tokens=False, return_tensors="pt")
            off = enc.pop("offset_mapping")
            with torch.inference_mode():
                out = self._model(**enc).last_hidden_state
            embs.append(out.float().numpy())
            masks.append(enc["attention_mask"].bool().numpy())
            offsets.extend(off.tolist())
            for t in chunk:
                truncated.append(len(self._tok(t, add_special_tokens=True)["input_ids"]) > self.max_len)
        return np.concatenate(embs), np.concatenate(masks), offsets, truncated

    def encode_one(self, text: str):
        key = hashlib.sha1((text or "").encode("utf-8")).hexdigest()
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        emb, mask, offsets, truncated = self.encode([text])
        n = int(mask[0].sum())
        item = (emb[:, :n], mask[:, :n], offsets[0][:n], truncated[0])
        with self._lock:
            self._cache[key] = item
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return item
