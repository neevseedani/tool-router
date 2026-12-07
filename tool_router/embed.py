"""Deterministic bag-of-words embeddings for CI-safe routing.

Uses hashed character n-grams and term frequency with L2 normalization.
No network, no model weights, no paid APIs.
"""

from __future__ import annotations

import hashlib
import re
from typing import Iterable, Sequence

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    text = text.lower().replace("-", " ").replace("/", " ")
    tokens = _TOKEN_RE.findall(text)
    # Add character 3-grams of the raw lowercased text for fuzzy match.
    compact = re.sub(r"[^a-z0-9]", "", text.lower())
    grams = [compact[i : i + 3] for i in range(max(0, len(compact) - 2))]
    return tokens + grams


class HashEmbedder:
    """Signed hashing trick embedder. Deterministic across platforms."""

    def __init__(self, dim: int = 256) -> None:
        if dim < 16:
            raise ValueError("dim must be >= 16")
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float64)
        for tok in tokenize(text):
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if (h[4] & 1) == 0 else -1.0
            vec[bucket] += sign
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def embed_many(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self.embed(t) for t in texts])


def cosine_topk(
    query: np.ndarray,
    matrix: np.ndarray,
    k: int,
) -> list[tuple[int, float]]:
    if matrix.size == 0 or k <= 0:
        return []
    scores = matrix @ query
    k = min(k, scores.shape[0])
    # argpartition then sort the top-k for stable ordering
    idx = np.argpartition(-scores, kth=k - 1)[:k]
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    # tie-break by index for full determinism when scores equal
    pairs = [(int(i), float(scores[i])) for i in idx]
    pairs.sort(key=lambda p: (-p[1], p[0]))
    return pairs


def fit_tool_matrix(
    texts: Iterable[str],
    embedder: HashEmbedder | None = None,
) -> tuple[HashEmbedder, np.ndarray]:
    emb = embedder or HashEmbedder()
    matrix = emb.embed_many(list(texts))
    return emb, matrix
