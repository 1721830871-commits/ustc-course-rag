import unittest
from types import SimpleNamespace

from demo import DEFAULT_QUESTION, ROOT, run


def ask(question, expand=False):
    args = SimpleNamespace(data=ROOT / "examples/reviews.json", question=question, expand=expand,
                           encoder=None, reranker=None, strategy="fixed_fusion", generate=False)
    return run(args)


class PublicPipelineTests(unittest.TestCase):
    def test_same_course_teacher_and_term(self):
        result = ask(DEFAULT_QUESTION, True)
        self.assertEqual(result["action"], "evidence_ready")
        self.assertEqual(result["generation_calls"], 0)
        self.assertEqual(result["evidence"][0]["review_id"], 1)
        for row in result["evidence"]:
            self.assertEqual((row["teacher_group"], row["term"]), ("示例甲", "2025秋"))
            self.assertEqual(row["end"] - row["start"], len(row["excerpt"]))
        self.assertLessEqual(sum(len(row["excerpt"].encode()) for row in result["evidence"]), 3600)

    def test_ambiguous_teacher_and_uncovered_term(self):
        self.assertEqual(ask("《回声设计实验》2025秋作业要求是什么？")["action"], "clarify")
        self.assertEqual(ask("示例甲老师的《回声设计实验》2023秋作业要求是什么？")["action"], "insufficient")
