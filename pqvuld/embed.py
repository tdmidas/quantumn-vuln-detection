"""Classical code encoder: GraphCodeBERT mean-pooled embeddings, cached to disk.

Embeddings are computed ONCE for every unique code/patch snippet and stored in
a sha1-keyed .npz so the quantum training loop only ever touches 768-d vectors.
"""
from __future__ import annotations
import os
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

from . import data as D

MODEL_NAME = "microsoft/graphcodebert-base"
CACHE = os.path.join(os.path.dirname(__file__), "..", "cache")
EMB_FILE = os.path.join(CACHE, "graphcodebert_emb.npz")
MAXLEN = 256
BATCH = 64


@torch.no_grad()
def _encode(texts: list[str], device: str) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()
    out = []
    for i in range(0, len(texts), BATCH):
        batch = texts[i:i + BATCH]
        enc = tok(batch, padding=True, truncation=True, max_length=MAXLEN,
                  return_tensors="pt").to(device)
        h = model(**enc).last_hidden_state            # (B, T, 768)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)  # masked mean
        out.append(pooled.float().cpu().numpy())
        if (i // BATCH) % 20 == 0:
            print(f"  embedded {i+len(batch)}/{len(texts)}", flush=True)
    return np.concatenate(out, 0)


def build_cache(force: bool = False) -> None:
    os.makedirs(CACHE, exist_ok=True)
    if os.path.exists(EMB_FILE) and not force:
        print("cache exists:", EMB_FILE)
        return
    df = D.load()
    texts, _ = D.texts_for_embedding(df)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"encoding {len(texts)} unique snippets on {device} ...")
    emb = _encode(texts, device)
    keys = np.array([D.sha(t) for t in texts])
    np.savez_compressed(EMB_FILE, keys=keys, emb=emb.astype(np.float32))
    print("saved", EMB_FILE, emb.shape)


_CACHE = None


def _load_cache() -> dict:
    global _CACHE
    if _CACHE is None:
        z = np.load(EMB_FILE, allow_pickle=True)
        _CACHE = {k: i for i, k in enumerate(z["keys"])}
        _CACHE["__emb__"] = z["emb"]
    return _CACHE


def get_matrix(texts) -> np.ndarray:
    """Return (N, 768) embeddings for the given list of code strings."""
    c = _load_cache()
    emb = c["__emb__"]
    idx = [c[D.sha(t)] for t in texts]
    return emb[idx]


if __name__ == "__main__":
    build_cache()
