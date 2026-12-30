"""P4/P5: Sentence-BERT embeddings with plain transformers.

Reproduces the sentence-transformers pipeline of all-MiniLM-L6-v2 (its modules.json): the
transformer, mean pooling over real tokens, then L2 normalisation, reading at most 256 tokens.
"""
from __future__ import annotations

import numpy as np


def load(name: str, revision: str):
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModel.from_pretrained(name, revision=revision).eval()
    return tokenizer, model


def embed(texts: list[str], tokenizer, model, batch_size: int = 256, max_length: int = 256,
          progress=None) -> np.ndarray:
    """One unit-length float32 row per text, in input order. Batches go shortest first."""
    import torch

    order = np.argsort([len(t) for t in texts], kind="stable")
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    batches = range(0, len(texts), batch_size)
    with torch.inference_mode():
        for start in (progress(batches) if progress else batches):
            idx = order[start:start + batch_size]
            enc = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                            max_length=max_length, return_tensors="pt")
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            out[idx] = torch.nn.functional.normalize(pooled, p=2, dim=1).numpy()
    return out
