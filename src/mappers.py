"""Concept mappers: each returns, for a list of query strings, the indices of the
top-k candidate concepts and their scores."""
import re

import numpy as np
from rapidfuzz import process, fuzz
from sklearn.feature_extraction.text import TfidfVectorizer

SEMANTIC_TAG = re.compile(r"\s*\((disorder|finding|procedure|situation|regime/therapy|observable entity|"
                          r"qualifier value|morphologic abnormality|event|person|substance|product)\)\s*$", re.I)


def normalize(s):
    s = SEMANTIC_TAG.sub("", str(s))
    s = s.lower()
    s = re.sub(r"[^a-z0-9./%\[\]# ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


class ExactMapper:
    name = "exact (normalized)"

    def fit(self, names):
        """Map each normalized name to the first concept with that name.
        Concepts whose normalized names collide are counted in self.collisions
        (only the first can be returned by an exact match)."""
        self.index, self.collisions = {}, 0
        for i, n in enumerate(names):
            key = normalize(n)
            if key in self.index:
                self.collisions += 1
            else:
                self.index[key] = i
        return self

    def topk(self, queries, k=5):
        idx = np.full((len(queries), k), -1)
        sc = np.zeros((len(queries), k))
        for j, q in enumerate(queries):
            i = self.index.get(normalize(q))
            if i is not None:
                idx[j, 0], sc[j, 0] = i, 1.0
        return idx, sc


class FuzzyMapper:
    name = "fuzzy (RapidFuzz WRatio)"

    def fit(self, names):
        self.names = [normalize(n) for n in names]
        return self

    def topk(self, queries, k=5):
        idx = np.full((len(queries), k), -1)
        sc = np.zeros((len(queries), k))
        for j, q in enumerate(queries):
            res = process.extract(normalize(q), self.names, scorer=fuzz.WRatio, limit=k)
            for r, (_, s, i) in enumerate(res):
                idx[j, r], sc[j, r] = i, s / 100
        return idx, sc


class TfidfMapper:
    name = "TF-IDF char 3-5 grams"

    def fit(self, names):
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.M = self.vec.fit_transform([normalize(n) for n in names])
        return self

    def scores(self, queries):
        return (self.vec.transform([normalize(q) for q in queries]) @ self.M.T).toarray()

    def topk(self, queries, k=5):
        return _topk(self.scores(queries), k)


class EmbeddingMapper:
    """Dense retrieval with a sentence-transformers model (cosine similarity)."""

    def __init__(self, model_name, label=None, batch_size=64):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device="cpu")
        self.name = label or model_name
        self.bs = batch_size

    def encode(self, texts):
        return self.model.encode([normalize(t) for t in texts], batch_size=self.bs,
                                 normalize_embeddings=True, show_progress_bar=False)

    def fit(self, names):
        self.E = self.encode(names)
        return self

    def scores(self, queries):
        return self.encode(queries) @ self.E.T

    def topk(self, queries, k=5):
        return _topk(self.scores(queries), k)


class HybridMapper:
    """Exact match first; otherwise reciprocal rank fusion of TF-IDF and a dense model."""

    def __init__(self, exact, tfidf, dense, rrf_k=60):
        self.exact, self.tfidf, self.dense, self.rrf_k = exact, tfidf, dense, rrf_k
        self.name = f"hybrid (exact, then RRF of TF-IDF + {dense.name})"

    def fit(self, names):
        return self

    def topk(self, queries, k=5):
        s1 = self.tfidf.scores(queries)
        s2 = self.dense.scores(queries)
        r1 = (-s1).argsort(1).argsort(1)
        r2 = (-s2).argsort(1).argsort(1)
        fused = 1 / (self.rrf_k + r1 + 1) + 1 / (self.rrf_k + r2 + 1)
        idx, sc = _topk(fused, k)
        e_idx, _ = self.exact.topk(queries, 1)
        for j in range(len(queries)):
            if e_idx[j, 0] >= 0:
                rest = [i for i in idx[j] if i != e_idx[j, 0]][: k - 1]
                idx[j] = [e_idx[j, 0]] + rest
                sc[j] = [np.inf] + [fused[j, i] for i in rest]  # inf marks an exact match
        return idx, sc


def _topk(S, k):
    idx = np.argsort(-S, axis=1)[:, :k]
    return idx, np.take_along_axis(S, idx, 1)
