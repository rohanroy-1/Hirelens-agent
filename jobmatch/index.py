"""Hybrid retrieval: BM25 (lexical) + dense vectors (semantic), fused with Reciprocal Rank Fusion.
Index is rebuilt lazily when the store version changes (new/updated/removed jobs)."""
import math
import numpy as np
from .textutil import tokenize
from .ingest import embed_text


class JobIndex:
    def __init__(self, store, embedder, k1=1.5, b=0.75):
        self.store, self.embedder, self.k1, self.b = store, embedder, k1, b
        self._version = -1
        self.jobs: list[dict] = []

    def refresh(self):
        v = self.store.version()
        if v == self._version:
            return
        self.jobs = self.store.active_jobs()
        self.by_id = {j["id"]: j for j in self.jobs}
        docs = [tokenize(embed_text(j)) for j in self.jobs]
        self.doc_len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if len(docs) else 1.0
        self.postings: dict[str, list] = {}
        for i, d in enumerate(docs):
            tf: dict[str, int] = {}
            for t in d:
                tf[t] = tf.get(t, 0) + 1
            for t, c in tf.items():
                self.postings.setdefault(t, []).append((i, c))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}
        self.matrix = np.vstack([j["embedding"] for j in self.jobs]) if self.jobs else np.zeros((0, 1))
        self._version = v

    def bm25(self, query: str) -> np.ndarray:
        self.refresh()
        scores = np.zeros(len(self.jobs), dtype=np.float32)
        for t in set(tokenize(query)):
            for i, tf in self.postings.get(t, []):
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                scores[i] += self.idf[t] * tf * (self.k1 + 1) / denom
        return scores

    def dense(self, query: str) -> np.ndarray:
        self.refresh()
        if not len(self.jobs):
            return np.zeros(0, dtype=np.float32)
        return self.matrix @ self.embedder.embed([query])[0]

    @staticmethod
    def _ranks(scores: np.ndarray) -> np.ndarray:
        order = np.argsort(-scores, kind="stable")
        ranks = np.empty(len(scores), dtype=np.int32)
        ranks[order] = np.arange(1, len(scores) + 1)
        return ranks

    def hybrid(self, query: str, k: int = 50, rrf_k: int = 60, w_bm25=1.0, w_dense=1.0):
        """Returns [(job, rrf_score)] best-first."""
        self.refresh()
        if not self.jobs:
            return []
        s_b, s_d = self.bm25(query), self.dense(query)
        fused = np.zeros(len(self.jobs), dtype=np.float32)
        if s_b.max() > 0:  # skip lexical vote if the query has no lexical overlap at all
            fused += w_bm25 / (rrf_k + self._ranks(s_b))
        fused += w_dense / (rrf_k + self._ranks(s_d))
        top = np.argsort(-fused, kind="stable")[:k]
        return [(self.jobs[i], float(fused[i])) for i in top]

    def rank_with(self, method: str, query: str, k: int = 50):
        self.refresh()
        if method == "bm25":
            s = self.bm25(query)
        elif method == "dense":
            s = self.dense(query)
        else:
            return self.hybrid(query, k)
        top = np.argsort(-s, kind="stable")[:k]
        return [(self.jobs[i], float(s[i])) for i in top]
