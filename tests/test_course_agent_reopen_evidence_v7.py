from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from course_agent_reopen_evidence_v7 import route


def plan():
    scope = {"course_id": 4, "teacher_group": "甲", "term": "2022秋"}
    text = "五十分钟。"
    return dict(
        strategy="fixed_fusion", action="insufficient", reason="evidence_gap",
        scope=scope, choices=[4], evidence=[dict(
            **scope, review_id=17, start=30, end=30 + len(text), excerpt=text,
            excerpt_sha256=sha256(text.encode()).hexdigest(),
        )],
    )


class ReaderDispatchTests(unittest.TestCase):
    def test_handoff_preserves_retrieval_and_does_not_claim_sufficiency(self):
        ret = plan()
        saved = deepcopy(ret)
        for q in ["讲几分钟？", "最后有几次作业？"]:
            self.assertEqual(route(q, ret), "answer")
            self.assertEqual(ret, saved)

    def test_existing_decisions_are_retained(self):
        for action, reason in [("answer", "retrieved_evidence"), ("clarify", "teacher_required"),
                               ("insufficient", "historical_boundary"), ("insufficient", "empty_scope")]:
            self.assertEqual(route("问", dict(plan(), action=action, reason=reason)), action)
        self.assertEqual(route("问", dict(plan(), strategy="adaptive")), "insufficient")

    def test_unique_choice_scope_and_evidence_required(self):
        for choices in [[], [4, 8], [3], [True], None]:
            self.assertEqual(route("问", dict(plan(), choices=choices)), "insufficient")
        for key, val in [("course_id", 2), ("teacher_group", "乙"), ("term", "2021秋"),
                         ("review_id", True), ("end", 31), ("excerpt_sha256", "x"), ("excerpt", "")]:
            ret = plan()
            ret["evidence"].append(dict(ret["evidence"][0], review_id=18))
            ret["evidence"][1][key] = val
            self.assertEqual(route("问", ret), "insufficient", key)
        self.assertEqual(route("问", dict(plan(), evidence=[])), "insufficient")

    def test_all_term_scope_requires_identified_historical_evidence(self):
        ret = plan()
        ret["scope"]["term"] = None
        self.assertEqual(route("问", ret), "answer")
        ret["evidence"][0]["term"] = None
        self.assertEqual(route("问", ret), "insufficient")

    def test_duplicates_limits_and_non_questions(self):
        ret = plan()
        self.assertEqual(route(" ", ret), "insufficient")
        self.assertEqual(route("问", dict(ret, evidence=ret["evidence"] * 2)), "insufficient")
        self.assertEqual(route("问", dict(ret, evidence=[
            dict(ret["evidence"][0], review_id=i) for i in range(5)
        ])), "insufficient")
        text = "测" * 1201
        ret["evidence"][0].update(start=0, end=len(text), excerpt=text,
                                  excerpt_sha256=sha256(text.encode()).hexdigest())
        self.assertEqual(route("问", ret), "insufficient")
