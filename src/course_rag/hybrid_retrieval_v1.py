"""Offline BM25 and reciprocal-rank fusion for a fixed fragment corpus.

Callers keep their frozen fragment order, filter scores to the requested scope,
and aggregate fragments with ``rank_reviews`` before recall or fusion. This
module has no production routing, model loading, or persistent side effects.
"""

from collections.abc import Iterable, Sequence
from numbers import Integral, Real

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


VERSION = 'char-bm25-review-rrf-v1'
BM25_SETTINGS = {
    'version': VERSION,
    'analyzer': 'char',
    'ngram_range': [1, 3],
    'lowercase': True,
    'min_df': 1,
    'max_df': 1.0,
    'max_features': 40000,
    'k1': 1.5,
    'b': 0.75,
    'idf': 'log(1 + (N - df + 0.5) / (df + 0.5))',
    'document_length': 'retained character-ngram occurrences',
    'query_term_frequency': 'binary',
    'review_score': 'maximum fragment score',
    'score_tie_break': 'ascending numeric review_id',
}
RRF_SETTINGS = {
    'version': VERSION,
    'rank_constant': 60,
    'recall_depth_per_channel': 20,
    'channel_weights': [1.0, 1.0],
    'rank_origin': 1,
    'output_limit': 20,
    'score_tie_break': 'ascending numeric review_id',
}


def _limit(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return int(value)


def _review_id(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError('review IDs must be positive integers')
    return int(value)


class BM25Index:
    """Fit corpus-wide BM25 and return scores in the original document order.

    The analyzer matches the existing TF-IDF character 1-to-3-gram setup,
    including lowercase and sklearn whitespace normalization. Corpus statistics
    are computed once, before a caller applies course or term filters. Empty
    documents remain in the corpus denominator. A repeated query feature is
    counted once, as in binary-query BM25.
    """

    def __init__(self, texts: Sequence[str], *, k1=1.5, b=0.75, max_features=40000):
        if isinstance(texts, (str, bytes)):
            raise ValueError('texts must be a sequence of document strings')
        documents = list(texts)
        if any(not isinstance(text, str) for text in documents):
            raise ValueError('each document must be a string')
        if (isinstance(k1, bool) or not isinstance(k1, Real)
                or not np.isfinite(k1) or k1 <= 0):
            raise ValueError('k1 must be a finite positive number')
        if (isinstance(b, bool) or not isinstance(b, Real)
                or not np.isfinite(b) or not 0 <= b <= 1):
            raise ValueError('b must be a finite number between zero and one')
        if max_features is not None:
            max_features = _limit(max_features, 'max_features')
            if max_features == 0:
                raise ValueError('max_features must be positive or None')

        self.document_count = len(documents)
        self._weights = None
        self._vectorizer = None
        self.settings = {
            **BM25_SETTINGS,
            'ngram_range': [1, 3],
            'k1': float(k1),
            'b': float(b),
            'max_features': max_features,
            'document_count': self.document_count,
            'vocabulary_size': 0,
            'average_document_length': 0.0,
        }
        if not any(text.strip() for text in documents):
            return

        # Production cleaning already strips empty whitespace. Preserve normal
        # text verbatim while accepting whitespace-only documents as empty.
        documents = [text if text.strip() else '' for text in documents]
        vectorizer = CountVectorizer(
            analyzer='char', ngram_range=(1, 3), min_df=1,
            max_features=max_features, lowercase=True, dtype=np.float64,
        )
        weights = vectorizer.fit_transform(documents)
        lengths = np.asarray(weights.sum(axis=1)).ravel()
        average_length = float(lengths.mean())
        document_frequency = np.asarray(weights.getnnz(axis=0)).ravel()
        inverse_document_frequency = np.log1p(
            (self.document_count - document_frequency + 0.5)
            / (document_frequency + 0.5)
        )
        normalization = float(k1) * (1 - float(b) + float(b) * lengths / average_length)
        denominator = weights.data.copy()
        denominator += np.repeat(normalization, np.diff(weights.indptr))
        weights.data *= float(k1) + 1
        weights.data /= denominator
        weights.data *= inverse_document_frequency[weights.indices]

        self._vectorizer = vectorizer
        self._weights = weights
        self.settings.update(
            vocabulary_size=len(vectorizer.vocabulary_),
            average_document_length=average_length,
        )

    def score(self, query: str) -> np.ndarray:
        """Return finite nonnegative fragment scores, including zero-score ties."""
        if not isinstance(query, str):
            raise ValueError('query must be a string')
        if self._weights is None or not query.strip():
            return np.zeros(self.document_count, dtype=np.float64)
        query_terms = self._vectorizer.transform([query])
        query_terms.data.fill(1.0)
        return (self._weights @ query_terms.T).toarray().ravel()


def rank_reviews(chunk_review_ids: Iterable[int], chunk_scores, *, limit=None):
    """Rank distinct reviews by their best fragment, then numeric review ID.

    Pass only the fragments in the selected course and term scope. Negative
    scores are accepted for dense-model callers. Nonfinite scores are rejected.
    """
    review_ids = [_review_id(value) for value in chunk_review_ids]
    scores = np.asarray(chunk_scores, dtype=np.float64)
    if scores.ndim != 1 or len(review_ids) != len(scores):
        raise ValueError('fragment review IDs and scores must be aligned one-dimensional inputs')
    if not np.isfinite(scores).all():
        raise ValueError('fragment scores must all be finite')
    if limit is not None:
        limit = _limit(limit, 'limit')
    best = {}
    for review_id, score in zip(review_ids, scores):
        best[review_id] = max(best.get(review_id, -np.inf), float(score))
    ranked = sorted(best.items(), key=lambda item: (-item[1], item[0]))
    return ranked if limit is None else ranked[:limit]


def reciprocal_rank_fusion(bm25_ranked_ids, bge_ranked_ids, *, k=60, limit=20):
    """Fuse equal-budget review recall lists and return ``(ID, RRF score)``.

    Each channel contributes its first ``limit`` distinct review IDs, with equal
    weight and one-based ranks. The union has at most ``2 * limit`` candidates.
    Return the best ``limit`` candidates, breaking score ties by numeric ID.
    Duplicate IDs in one channel count once and do not consume recall positions.
    """
    limit = _limit(limit, 'limit')
    if (isinstance(k, bool) or not isinstance(k, Real)
            or not np.isfinite(k) or k < 0):
        raise ValueError('k must be a finite nonnegative rank constant')
    scores = {}
    for ranked_ids in (bm25_ranked_ids, bge_ranked_ids):
        unique_ids = dict.fromkeys(_review_id(value) for value in ranked_ids)
        for rank, review_id in enumerate(list(unique_ids)[:limit], start=1):
            scores[review_id] = scores.get(review_id, 0.0) + 1.0 / (float(k) + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
