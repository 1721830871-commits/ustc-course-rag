"""Review-level ranking and global-statistics BM25 scoped to candidate rows."""
import numpy as np
from .hybrid_retrieval_v1 import BM25Index

def best_review_fragments(chunks, indices, scores):
    best = {}
    for index, score in zip(indices, scores, strict=True):
        row = chunks[index]
        key = (-float(score), row["chunk_id"])
        rid = row["review_id"]
        if rid not in best or key < best[rid][0]:
            best[rid] = (key, int(index))
    ordered = sorted(best, key=lambda rid: (best[rid][0][0], rid))
    return ordered, {rid: best[rid][1] for rid in best}


class ScopedBM25Index(BM25Index):
    """Keep global IDF and document lengths, score only the eligible CSR rows."""

    def score_in_scope(self, query, indices):
        if self._weights is None or not query.strip() or not len(indices):
            return np.zeros(len(indices), dtype=np.float64)
        terms = self._vectorizer.transform([query])
        terms.data.fill(1.0)
        return (self._weights[indices] @ terms.T).toarray().ravel()

