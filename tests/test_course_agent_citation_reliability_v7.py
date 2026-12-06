import unittest

from course_agent_citation_reliability_v7 import summarize


def records():
    return [
        dict(arm=arm, family=f"F{i}", question_id=f"Q{i}", scope_correct=True,
             wrong_scope_evidence=0, semantic=[True], exact=[True],
             claims=[{"citations": [{}]}], citation_spans_located=[True])
        for i in range(88) for arm in ("legacy", "chosen")
    ]


class CitationReliabilityTests(unittest.TestCase):
    def test_matched_harm_is_per_course_and_disputes_remain_visible(self):
        data = records()
        for row in data[1:11:2]:
            row["semantic"][0] = False
        data[-1]["semantic"][0] = None
        report = summarize(data, "legacy", "chosen")
        self.assertFalse(report["passed"])
        self.assertEqual(report["exact_one_sided_p_for_harm"], 1/32)
        self.assertEqual(report["arms"]["chosen"]["courses_with_disputed"], 1)
        data[0]["semantic"][0] = False
        self.assertTrue(summarize(data, "legacy", "chosen")["passed"])

    def test_scope_and_literal_must_hold_even_with_semantic_support(self):
        for field, value in (("scope_correct", None), ("wrong_scope_evidence", 1),
                             ("exact", [False]), ("citation_spans_located", [False])):
            with self.subTest(field=field):
                data = records()
                data[1][field] = value
                self.assertFalse(summarize(data, "legacy", "chosen")["passed"])

    def test_matched_ids_and_source_span_accounting(self):
        for field, value in (("question_id", "wrong"), ("exact", []),
                             ("citation_spans_located", [])):
            with self.subTest(field=field):
                data = records()
                data[1][field] = value
                with self.assertRaises(ValueError):
                    summarize(data, "legacy", "chosen")
