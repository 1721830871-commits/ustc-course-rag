from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import course_agent_grounded_generation_v3 as generation


def evidence(text, start=0, rid=1):
    return dict(excerpt=text, review_id=rid, start=start, term="2023秋")


class RequirementGroundingTests(unittest.TestCase):
    def test_request_split_removes_scope_and_metadata_directive(self):
        self.assertEqual(
            generation.requirements("看《示例》，材料去哪取？补交有几天？"),
            ["材料去哪取", "补交有几天"],
        )
        self.assertEqual(
            generation.requirements("哪种方案？举一个亲身例子，并写明修读学期。"),
            ["哪种方案"],
        )
        self.assertEqual(
            generation.requirements("住宿费用和交通费用分别是多少？"),
            ["住宿费用", "交通费用"],
        )

    def test_joint_support_has_one_claim_and_no_false_gap(self):
        parts = ["材料去哪取", "补交有几天"]
        units = generation.evidence_units(
            [evidence("材料去图书馆取，补交有三天。", 270)]
        )
        answer = generation.materialize("1.图书馆\n2.三天", parts, units)
        self.assertEqual(len(answer["claims"]), 1)
        self.assertEqual(answer["missing_requirements"], [])
        citation = answer["claims"][0]["citations"][0]
        self.assertEqual(citation["start"], 270)
        self.assertEqual(citation["end"] - citation["start"], len(citation["quote"]))

    def test_echoed_or_missing_rows_preserve_correct_gap(self):
        parts = ["材料去哪取", "补交有几天"]
        units = generation.evidence_units([evidence("补交有三天。")])
        for raw in ["1. 材料去哪取？\n未提及\n2. 补交有几天？\n三天", "2. 三天"]:
            with self.subTest(raw=raw):
                result = generation.materialize(raw, parts, units)
                self.assertEqual(result["action"], "answer")
                self.assertEqual(result["missing_requirements"], parts[:1])

    def test_false_measurement_and_untraceable_detail_stay_missing(self):
        units = generation.evidence_units([evidence("参加活动的同学有三人。")])
        parts = ["场地的直径有多长", "报名费要多少钱"]
        result = generation.materialize("1. 参加活动\n2. 三十元", parts, units)
        self.assertEqual(result["action"], "insufficient")
        self.assertEqual(result["missing_requirements"], parts)

    def test_unique_anchor_binds_the_actual_review_and_offsets(self):
        pieces = [evidence("课程有很多活动。"), evidence("补交有三天。", 55, 22)]
        units = generation.evidence_units(pieces)
        row = generation.materialize("补交有三天", ["补交有几天"], units)
        cite = row["claims"][0]["citations"][0]
        self.assertEqual((22, 55, 61), (cite["review_id"], cite["start"], cite["end"]))

    def test_short_nonverbatim_answer_cannot_invent_number(self):
        units = generation.evidence_units([evidence("在图书馆还书。")])
        row = generation.materialize("在图书馆交30元", ["还书要交多少元"], units)
        self.assertEqual(row["action"], "insufficient")
        self.assertFalse(row["claims"])

    def test_count_limit_and_missing_only_for_unrepresented_claims(self):
        parts = ["甲为何", "乙为何", "丙为何", "丁为何"]
        units = generation.evidence_units(
            [evidence("甲有原因。乙有缘由。丙有理由。丁有依据。")]
        )
        result = generation.materialize("1.原因\n2.缘由\n3.理由\n4.依据", parts, units)
        self.assertEqual(len(result["claims"]), 3)
        self.assertEqual(result["missing_requirements"], parts[-1:])

    def test_fabricated_named_examples_do_not_borrow_a_related_source(self):
        units = generation.evidence_units([evidence("平时活动中会读科普书籍。")])
        row = generation.materialize(
            "答：《春日百科》等科普书籍。", ["具体读了什么"], units
        )
        self.assertEqual(row["action"], "insufficient")

    def test_empty_and_overbudget_inputs_before_inference(self):
        self.assertEqual(generation.generate("怎么做？", [])["model_calls"], 0)
        for records in [[evidence("答。")] * 5, [evidence("答" * 1201)]]:
            with self.assertRaises(ValueError):
                generation.generate("怎么做？", records)

    def test_unparseable_multiple_answers_report_format_error(self):
        with self.assertRaises(ValueError):
            generation.materialize("无法辨别顺序", ["甲怎么做", "乙怎么做"], [])

    def test_shared_subject_required_to_fill_covered_yes_no_slot(self):
        self.assertTrue(
            generation.polar_answer_visible("场馆是开放的吗", "场馆是开放的。")
        )
        self.assertFalse(
            generation.polar_answer_visible("场馆是开放的吗", "车站是开放的。")
        )


if __name__ == "__main__":
    unittest.main()
