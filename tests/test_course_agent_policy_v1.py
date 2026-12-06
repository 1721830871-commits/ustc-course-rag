import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from course_agent_policy_v1 import CONFIG, CourseAgentPolicy, ScopeCatalog, merge_followup, query_slots


class FakeRetriever:
    def __init__(self, groups):
        self.groups = groups
        self.calls = []
        self.reranked = 0

    def retrieve(self, query, scope, limit):
        self.calls.append((query, dict(scope)))
        rows = self.groups[len(self.calls)-1]
        return rows[:limit], bool(rows)

    def rerank(self, query, candidates):
        self.reranked += 1
        return candidates[::-1]


def passage(rid, text):
    return {"review_id": rid, "excerpt": text, "start": 0, "end": len(text)}


class AgentPolicyTests(unittest.TestCase):
    def setUp(self):
        self.catalog = ScopeCatalog({
            1: {"name": "软件工程", "teacher_group": "教师甲"},
            2: {"name": "软件工程", "teacher_group": "教师乙"},
            3: {"name": "概率论", "teacher_group": "教师丙、教师甲"},
        }, {1: {"2019春"}, 2: {"2020秋"}, 3: {"2020秋", "2020春"}})
        self.q = "教师甲老师2019春的《软件工程》允许带书吗？"
        self.scope = {"course_id": 1, "teacher_group": "教师甲", "term": "2019春"}

    def agent(self, groups):
        self.ret = FakeRetriever(groups)
        return CourseAgentPolicy(catalog=self.catalog, retriever=self.ret)

    def test_exact_scope_and_placement(self):
        for q in [self.q, "2019年春季学期《软件工程》教师甲老师怎么考？",
                  "课程ID 1的2019春允许带书吗？"]:
            self.assertEqual(self.catalog.resolve(q, None), (self.scope, [1], None))

    def test_ambiguous_teacher_returns_choices_without_reading_evidence(self):
        r = self.agent([]).run("2019春《软件工程》怎么考？", strategy="adaptive")
        self.assertEqual((r["action"], r["choices"], r["counts"]["query_encoder_calls"]), ("clarify", [1, 2], 0))
        self.assertEqual(self.ret.calls, [])

    def test_conflict_never_broadens_to_wrong_teacher_or_term(self):
        for q in ["教师乙老师2019春《软件工程》如何考？", "《概率论》课程作业如何？",
                  "2020秋教师甲老师《软件工程》怎么考？", "《软件工程》教师丙老师怎么考？"]:
            self.assertEqual(self.agent([]).run(q, strategy="adaptive", provided_scope=self.scope)["action"], "clarify")
        self.assertIsNotNone(self.catalog.resolve("《概率论》2020年考试怎么样？", None)[2])

    def test_exact_teacher_group_precedes_membership_in_cotaught_course(self):
        catalog = ScopeCatalog({
            15: {"name": "软件工程", "teacher_group": "教师甲"},
            16: {"name": "软件工程", "teacher_group": "教师甲、教师乙"},
        }, {})
        self.assertEqual(catalog.resolve("教师甲老师的《软件工程》怎么教？", None)[0]["course_id"], 15)
        self.assertEqual(catalog.resolve("《软件工程》教师甲和教师乙老师那组怎么教？", None)[0]["course_id"], 16)

    def test_empty_term_stays_in_scope(self):
        r = self.agent([[]]).run("教师甲老师2025秋的《软件工程》如何考？", strategy="always_rerank")
        self.assertEqual((r["action"], r["scope"]["term"], r["counts"]["reranker_calls"]),
                         ("insufficient", "2025秋", 0))

    def test_modes_share_scope_and_no_rerank_when_cues_suffice(self):
        initial = [passage(i, "开卷考试。") for i in range(1, 8)]
        for mode in ("fixed_fusion", "always_rerank", "adaptive"):
            r = self.agent([initial]).run(self.q, strategy=mode)
            self.assertEqual(r["scope"], self.scope)
            self.assertEqual(r["action"], "answer")
            self.assertEqual(len(r["evidence"]), 4)
            self.assertEqual(r["counts"]["reranker_calls"], int(mode == "always_rerank"))
            self.assertEqual(len(self.ret.calls), 1)

    def test_use_original_candidates_for_rerank(self):
        initial = [passage(i, "作业每周交。") for i in range(1, 5)] + [passage(5, "开卷考试。")]
        r = self.agent([initial]).run(self.q, strategy="adaptive")
        self.assertEqual((r["trace"][1]["reason"], self.ret.reranked), ("topic_below_cutoff", 1))
        self.assertEqual(r["initial_candidate_ids"], [1, 2, 3, 4, 5])
        self.assertEqual(r["candidate_ids"][0], 5)
        self.assertEqual(r["action"], "answer")

    def test_supplement_only_one_missing_topic_preserves_scope(self):
        initial = [passage(i, "课堂讨论。") for i in range(1, 5)]
        extra = [passage(8, "期末闭卷考试。")]
        r = self.agent([initial, extra]).run(self.q, strategy="adaptive")
        self.assertEqual([s for q, s in self.ret.calls], [self.scope, self.scope])
        self.assertEqual(r["counts"], dict(retrieval_calls=2, query_encoder_calls=2, reranker_calls=0, supplement_calls=1))
        self.assertEqual((r["action"], r["evidence"][0]["review_id"]), ("answer", 8))
        self.assertEqual(set(r["evidence"][0]) >= {"start", "end", "excerpt"}, True)

    def test_anchor_is_requested_detail_not_generic_topic(self):
        initial = [passage(1, "上课时要点名。")]
        r = self.agent([initial, initial]).run("《概率论》的签到最迟几天可以补签？", strategy="adaptive")
        self.assertEqual(r["action"], "insufficient")
        self.assertIn("办理期限", r["missing_topics"])

    def test_course_name_not_mistaken_for_needs_evidence(self):
        scope = self.catalog.resolve(self.q, None)[0]
        self.assertNotIn("软件工程", self.catalog.focus(self.q, scope))
        asked = query_slots("这门课考试形式是开卷吗", json.loads(CONFIG.read_text())["slots"])
        self.assertEqual([x["name"] for x in asked], ["考试形式"])

    def test_supplement_can_swap_an_excerpt_for_same_review(self):
        a, b = passage(10, "作业"), passage(10, "开卷")
        merged = merge_followup([a], [b], {"evidence": ["开卷"]}, 20, 4)
        self.assertEqual(merged, [b])

    def test_current_rules_do_not_use_historical_evidence(self):
        r = self.agent([]).run("《概率论》今年的考核还允许带书吗？", strategy="adaptive")
        self.assertEqual((r["reason"],r["counts"]["retrieval_calls"]), ("historical_boundary",0))

    def test_unsupported_input(self):
        for question, mode in [("", "adaptive"), ("统计", "unbounded")]:
            with self.assertRaises(ValueError):
                self.agent([]).run(question,strategy=mode)


if __name__ == "__main__":
    unittest.main()
