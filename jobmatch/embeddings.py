"""Pluggable embedders. Default is an offline hashing embedder (no downloads, no API key)."""
import zlib
import numpy as np
from .textutil import tokenize, CONCEPTS
from . import config

DIM = 1024


class HashingEmbedder:
    name = "hashing"
    dim = DIM

    def _add(self, v, key, w):
        h = zlib.crc32(key.encode())
        v[h % DIM] += w if (h >> 16) & 1 else -w

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = tokenize(t)
            counts: dict[str, float] = {}
            for tok in toks:
                counts[tok] = counts.get(tok, 0) + 1
            for tok, c in counts.items():
                self._add(out[i], tok, 1 + np.log(c))
                for concept, members in CONCEPTS.items():
                    if tok in members:
                        self._add(out[i], "concept:" + concept, 1.5)
            for a, b in zip(toks, toks[1:]):
                self._add(out[i], f"{a}_{b}", 0.5)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class SentenceTransformerEmbedder:
    name = "sentence-transformers"

    def __init__(self, model="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # pip install sentence-transformers
        self.model = SentenceTransformer(model)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts):
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def get_embedder(name: str | None = None):
    name = name or config.EMBEDDER
    return SentenceTransformerEmbedder() if name == "sentence-transformers" else HashingEmbedder()
