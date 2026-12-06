from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sqlite3
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from course_agent_context_window_v7 import expand


def digest(text):
    return sha256(text.encode()).hexdigest()


def fixture(texts, anchors):
    scope = {"course_id": 12, "teacher_group": "甲", "term": "2026秋"}
    seeds, sources = [], {}
    for i, (text, (left, right)) in enumerate(zip(texts, anchors), 1):
        meta = dict(**scope, review_id=i, source=f"mock://{i}")
        sources[i] = dict(**meta, text=text, text_sha=digest(text))
        seeds.append(dict(**meta, start=left, end=right, excerpt=text[left:right],
                          excerpt_sha256=digest(text[left:right]), chunk_id=f"{i}:{left}", fusion_rank=i,
                          fusion_score=1 / (60 + i)))
    return (dict(scope=scope, choices=[12], action="answer", reason="retrieved_evidence", strategy="fixed_fusion",
                 evidence=seeds, candidate_ids=list(sources), counts={"retrieval_calls": 1}), sources)


class SameReviewWindowTests(unittest.TestCase):
    def test_full_cleaned_text_offsets_hashes_and_immutable_original(self):
        plan, src = fixture(["上课。🦐九十分钟。", "两组。"], [(4, 7), (0, 3)])
        old = deepcopy(plan)
        new = expand("多长时间？", plan, src)
        self.assertEqual(plan, old)
        self.assertEqual({k:v for k,v in plan.items() if k != "evidence"},
                         {k:v for k,v in new.items() if k != "evidence"})
        a, b = new["evidence"]
        self.assertEqual((a["start"],a["end"],a["excerpt"],a["excerpt_sha256"]), (0, len(src[1]["text"]),src[1]["text"],src[1]["text_sha"]))
        self.assertEqual(a["context"], dict(policy="same-review-round-robin-utf8-v1", seed_chunk_id="1:4", seed_start=4,
                         seed_end=7, seed_sha256=plan["evidence"][0]["excerpt_sha256"], source_text_sha256=src[1]["text_sha"]))
        self.assertEqual(b, plan["evidence"][1])
        self.assertEqual(expand("替换问题", new, src), new)
        self.assertEqual([x["fusion_score"] for x in new["evidence"]],[x["fusion_score"] for x in plan["evidence"]])

    def test_byte_budget_and_round_robin_contiguous_four_reviews(self):
        texts=["哈"*1650 + "🦐" * 1000 + "秒" * 1500] * 4
        plan,src=fixture(texts,[(2000,2110)]*4)
        expanded=expand("",plan,src)["evidence"]
        self.assertLessEqual(sum(len(x["excerpt"].encode()) for x in expanded),3600)
        for row,text in zip(expanded,texts):
            self.assertEqual(row["excerpt"],text[row["start"]:row["end"]])
            self.assertLess(row["start"],2000)
            self.assertGreater(row["end"],2110)
        self.assertEqual([s["review_id"] for s in expanded], [1,2,3,4])

    def test_reject_corruption_and_cross_scope(self):
        base,src=fixture(["一二三。"],[(1,3)])
        for field,val in [("review_id",9),("course_id",13),("teacher_group","乙"),("term","2026春"),
                          ("source","mock://new"),("text","改写。"),("text_sha","x")]:
            bad = {1:dict(src[1],**{field:val})}
            with self.subTest(field=field), self.assertRaises(ValueError):
                expand("问",base,bad)
        for field,val in [("start",-1),("end",4),("excerpt_sha256","x"),("excerpt","改写")]:
            bad=deepcopy(base)
            bad["evidence"][0][field]=val
            with self.subTest(field=field), self.assertRaises(ValueError):
                expand("问",bad,src)
        with self.assertRaises(ValueError):
            expand("问",dict(base,choices=[11,12]),src)
        with self.assertRaises(ValueError):
            expand("问",dict(base,evidence=base["evidence"]*2),src)

    def test_empty_or_noneligible_policy_preserves_decision(self):
        plan,src=fixture(["甲乙。"],[(1,2)])
        for changed in [dict(plan,evidence=[]), dict(plan,action="clarify"),dict(plan,strategy="adaptive"),
                        dict(plan,action="insufficient",reason="historical_boundary")]:
            self.assertEqual(expand("问", changed,None),changed)
        opened=dict(plan,action="insufficient",reason="evidence_gap")
        self.assertEqual(expand("问",opened,src)["action"],"insufficient")
        self.assertEqual(expand("问",opened,src)["evidence"][0]["excerpt"],src[1]["text"])

    def test_sql_and_mapping_inputs_have_identical_offsets(self):
        plan,src=fixture(["原点评的写法。", "同课程其他点评。"],[(1,4),(2,5)])
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE course(course_id INTEGER,teacher_group TEXT)")
            db.execute("CREATE TABLE review(review_id INTEGER,course_id INTEGER,term TEXT,source TEXT,text TEXT,text_sha TEXT)")
            db.execute("INSERT INTO course VALUES(12,'甲')")
            for x in src.values():
                db.execute("INSERT INTO review VALUES(:review_id,:course_id,:term,:source,:text,:text_sha)",x)
            self.assertEqual(expand("问",plan,db),expand("问",plan,src))
            db.row_factory=sqlite3.Row
            self.assertEqual(expand("问",plan,db),expand("问",plan,src))
            db.execute("DELETE FROM review WHERE review_id=1")
            with self.assertRaises(ValueError):
                expand("问",plan,db)
