"""Deterministic lexical scoring and review-level hybrid recall regressions."""
import math
import unittest

import numpy as np

from course_rag.hybrid_retrieval_v1 import (
    BM25Index, BM25_SETTINGS, RRF_SETTINGS, rank_reviews, reciprocal_rank_fusion,
)


class HybridRetrievalTests(unittest.TestCase):
    def test_bm25_matches_hand_computed_term_frequency_and_length_normalization(self):
        index = BM25Index(['甲甲', '乙', ''], max_features=None)
        # char 1–3 grams give lengths 3, 1, 0, so the average is 4/3.
        idf = math.log1p((3 - 1 + 0.5) / (1 + 0.5))
        expected = idf * 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 3 / (4 / 3)))
        np.testing.assert_allclose(index.score('甲'), [expected, 0, 0])
        self.assertEqual(index.settings['document_count'], 3)
        self.assertAlmostEqual(index.settings['average_document_length'], 4 / 3)

    def test_empty_corpora_and_empty_or_unknown_queries_produce_aligned_zero_scores(self):
        for documents in ([], ['', ''], ['', '  \t\n']):
            with self.subTest(documents=documents):
                index = BM25Index(documents)
                np.testing.assert_array_equal(index.score('作业'), np.zeros(len(documents)))
        index = BM25Index(['考试', '作业'])
        for query in ('', '  ', 'xyz'):
            with self.subTest(query=query):
                np.testing.assert_array_equal(index.score(query), [0, 0])

    def test_chinese_ascii_case_and_repeated_query_features_are_stable(self):
        index = BM25Index(['Python 作业', 'PYTHON\t\t作业', '实验考试'])
        np.testing.assert_allclose(index.score('Python 作业'), index.score('PYTHON\t\t作业'))
        self.assertAlmostEqual(index.score('python')[0], index.score('python')[1])
        # Corpus has only one-character features. Repetition in the query must
        # not multiply an existing term's contribution or create fake matches.
        repeated = BM25Index(['甲', '乙'])
        np.testing.assert_allclose(repeated.score('甲'), repeated.score('甲甲甲'))

    def test_review_scores_use_maximum_fragment_and_id_ties_include_zero(self):
        ranked = rank_reviews([9, 3, 9, 2, 8], [0.8, 0.8, 0.4, 0, 0])
        self.assertEqual(ranked, [(3, 0.8), (9, 0.8), (2, 0.0), (8, 0.0)])
        self.assertEqual(rank_reviews([1, 1], [-0.5, -0.1]), [(1, -0.1)])
        self.assertEqual(rank_reviews([], []), [])
        self.assertEqual(rank_reviews([1], [1], limit=0), [])

    def test_rrf_is_equal_budget_symmetric_and_uses_distinct_review_ranks(self):
        first, second = [9, 9, 2, 8], [2, 9, 3]
        result = reciprocal_rank_fusion(first, second, k=60, limit=2)
        self.assertEqual([rid for rid, _ in result], [2, 9])
        for _, score in result:
            self.assertAlmostEqual(score, 1 / 61 + 1 / 62)
        self.assertEqual(result, reciprocal_rank_fusion(second, first, k=60, limit=2))
        # Tail candidates outside either channel's budget cannot gain a rank.
        self.assertEqual(reciprocal_rank_fusion([1, 99], [2, 99], limit=1), [(1, 1 / 61)])
        self.assertEqual(reciprocal_rank_fusion([], []), [])
        self.assertEqual(reciprocal_rank_fusion([1], [], limit=0), [])

    def test_nonfinite_scores_invalid_ids_and_parameters_are_rejected(self):
        for kwargs in ({'k1': 0}, {'k1': math.inf}, {'b': -0.1}, {'b': math.nan}, {'max_features': 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                BM25Index(['正文'], **kwargs)
        for args in (([1], [math.nan]), ([True], [1]), ([1, 2], [1])):
            with self.subTest(args=args), self.assertRaises(ValueError):
                rank_reviews(*args)
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([1], [2], k=-1)
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([1], [2], limit=-1)

    def test_fixed_settings_describe_independent_channels_and_query_terms(self):
        self.assertEqual(BM25_SETTINGS['query_term_frequency'], 'binary')
        self.assertEqual(RRF_SETTINGS['recall_depth_per_channel'], 20)
        self.assertEqual(RRF_SETTINGS['rank_constant'], 60)


if __name__ == '__main__':
    unittest.main()
