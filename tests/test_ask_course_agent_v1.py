import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ask_course_agent_v1 import ask, locate_claims, present_plan
from course_agent_generation_v1 import parse_answer, bounded_evidence


class TestLocalCourseAnswers(unittest.TestCase):
    row = dict(review_id=11,start=300,end=306,excerpt='这学期有作业',source='https://example.invalid/11',term='2025春')

    def test_unicode_offset(self):
        claim = {'text':'有作业','citations':[dict(review_id=11,quote='有作业')]}
        c = locate_claims([claim], [self.row])[0]
        self.assertTrue(c['quotes_located'])
        self.assertEqual((303,306), (c['citations'][0]['location']['start'], c['citations'][0]['location']['end']))

    def test_exact_sentence_offset_can_select_a_later_occurrence(self):
        row={**self.row,'excerpt':'签到。签到。'}
        citation=dict(review_id=11,quote='签到',start=303,end=305)
        claim={'text':'签到','citations':[citation]}
        c=locate_claims([claim],[row])[0]
        self.assertEqual(c['citations'][0]['location']['start'],303)
        citation['start']=302
        self.assertIsNone(locate_claims([claim],[row])[0]['citations'][0]['location'])

    def test_missing_quote_or_review_is_explicit(self):
        for citation in ({'review_id':11,'quote':'免修'}, {'review_id':99,'quote':'作业'},{'review_id':11,'quote':''}):
            c=locate_claims([dict(text='判断',citations=[citation])],[self.row])[0]
            self.assertFalse(c['quotes_located'])
            self.assertIsNone(c['citations'][0]['location'])

    def test_quotes_alias_retains_actual_output(self):
        raw='{"action":"answer","claims":[{"text":"有作业","citations":[{"review_id":11,"excerpt":"免修"}]}]}'
        c=parse_answer(raw)['claims'][0]
        self.assertEqual('免修', c['citations'][0]['quote'])
        self.assertFalse(locate_claims([c],[self.row])[0]['quotes_located'])

    def test_clarification_does_not_call_generator(self):
        engine=Mock()
        engine.run.return_value=dict(scope=None,action='clarify',message='哪位老师？',choices=[1,2],trace=[],counts={},evidence=[])
        generator=Mock()
        self.assertEqual(ask(engine,'问这门课','adaptive',generator)['generation_calls'],0)
        generator.assert_not_called()

    def test_partial_answer_names_missing_part_without_losing_evidence(self):
        plan = dict(scope=None, action='answer', message=None, choices=[], trace=[],
                    counts={}, evidence=[self.row])
        generated = dict(action='answer', model='local', missing_requirements=['作业次数'],
                         claims=[dict(text='这学期有作业', citations=[dict(review_id=11, quote='有作业')])])
        response = present_plan(plan, generated)
        self.assertEqual(['作业次数'], response['missing_requirements'])
        self.assertIn('作业次数', response['message'])
        self.assertTrue(response['claims'][0]['quotes_located'])
        self.assertEqual('answer', response['action'])

    def test_fully_missing_requirement_and_legacy_abstention(self):
        plan = dict(scope=None, action='answer', message=None, choices=[], trace=[], counts={}, evidence=[])
        generated = dict(action='insufficient', model='local', claims=[])
        self.assertIn('未提供足够依据', present_plan(plan, generated)['message'])
        response = present_plan(plan, dict(**generated, missing_requirements=['画布长宽']))
        self.assertIn('画布长宽', response['message'])
        self.assertEqual([], response['claims'])
        self.assertEqual('insufficient', response['action'])

    def test_empty_answer_is_invalid(self):
        with self.assertRaises(ValueError):
            parse_answer('{"action":"answer","claims":[]}')

    def test_context_bound_counts_bytes(self):
        with self.assertRaises(ValueError):
            bounded_evidence([{**self.row,'excerpt':'课'*1201}])
