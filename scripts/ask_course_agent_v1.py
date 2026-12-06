"""Run the local course question-answer workflow, including evidence and quotations."""
from time import perf_counter

from course_agent_generation_v1 import generate


def locate_claims(claims, evidence):
    reviews = {row['review_id']: row for row in evidence}
    out = []
    for claim in claims:
        links = []
        for citation in claim['citations']:
            rid, quote = citation['review_id'], citation['quote']
            row = reviews.get(rid)
            location = None
            if row and quote.strip():
                if 'start' in citation or 'end' in citation:
                    start, end = citation.get('start'), citation.get('end')
                    matches = (type(start) is int and type(end) is int and
                               row['start'] <= start < end <= row['start'] + len(row['excerpt']) and
                               row['excerpt'][start-row['start']:end-row['start']] == quote)
                else:
                    pos = row['excerpt'].find(quote)
                    start, end = row['start'] + pos, row['start'] + pos + len(quote)
                    matches = pos >= 0
                if matches:
                    location = dict(start=start, end=end, source=row['source'], term=row['term'])
            links.append(dict(review_id=rid, quote=quote, location=location))
        out.append(dict(text=claim['text'], citations=links,
                        quotes_located=bool(links) and all(link['location'] is not None for link in links)))
    return out


def present_plan(plan, generated=None):
    """Build the same visible response for live queries and recorded replays."""
    result = dict(scope=plan['scope'], action=plan['action'], message=plan['message'],
                  choices=plan['choices'], trace=plan['trace'], counts=plan['counts'],
                  evidence=plan['evidence'], claims=[], generation_calls=0, missing_requirements=[])
    if generated is not None:
        missing = list(generated.get('missing_requirements', []))
        result.update(action=generated['action'], model=generated['model'], usage=generated.get('usage'),
                      claims=locate_claims(generated['claims'], plan['evidence']),
                      missing_requirements=missing,
                      generation_calls=generated.get('model_calls', 1))
        notices = []
        if result['action'] == 'answer' and any(not c['quotes_located'] for c in result['claims']):
            notices.append('部分引用无法逐字定位，请查看原文核对这些主张。')
        if missing:
            notices.append('现有点评无法确认以下事项：' + '、'.join(missing) + '。')
        elif result['action'] == 'insufficient':
            notices.append('当前点评未提供足够依据。')
        if result['action'] == 'generation_error':
            notices.append('模型返回的回答未能解析，可直接查阅下方证据。')
            result['error_type'] = generated.get('error_type')
        if notices:
            result['message'] = ''.join(notices)
    return result


def ask(engine, question, strategy, generator=generate):
    started = perf_counter()
    plan = engine.run(question, strategy=strategy)
    generated = generator(question, plan['evidence']) if plan['action'] == 'answer' else None
    result = present_plan(plan, generated)
    result['elapsed_ms'] = (perf_counter()-started)*1000
    return result
