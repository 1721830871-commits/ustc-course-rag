"""Review the safety of delivered claims on paired new course families."""

from collections import Counter
from math import comb


def summarize(rows, baseline, candidate):
    arms = {baseline: {}, candidate: {}}
    for row in rows:
        arm = row["arm"]
        if arm not in arms:
            continue
        family = row["family"]
        if family in arms[arm]:
            raise ValueError("Duplicate course family in release review")
        arms[arm][family] = row
    families = set(arms[baseline])
    if len(families) != 88 or families != set(arms[candidate]):
        raise ValueError("Expected one paired response for each of 88 course families")
    counts = {}
    affected = {}
    for arm, records in arms.items():
        errors = set()
        disputed = set()
        failed_scope = []
        failed_location = []
        labels = Counter()
        for family in sorted(families):
            r = records[family]
            if r["question_id"] != arms[baseline][family]["question_id"]:
                raise ValueError("Two methods did not answer the same question")
            votes = r["semantic"]
            if len(votes) != len(r["claims"]) or len(votes) != len(r["exact"]):
                raise ValueError("Missing claim-level checks")
            if len(r["citation_spans_located"]) != sum(len(c["citations"]) for c in r["claims"]):
                raise ValueError("Missing individual source-span checks")
            if any(v is not None and type(v) is not bool for v in votes):
                raise ValueError("Invalid semantic consensus")
            labels.update(votes)
            if False in votes:
                errors.add(family)
            if None in votes:
                disputed.add(family)
            if r["wrong_scope_evidence"] or (r["claims"] and r["scope_correct"] is not True):
                failed_scope.append(r["question_id"])
            if not all(v is True for v in [*r["exact"], *r["citation_spans_located"]]):
                failed_location.append(r["question_id"])
        affected[arm] = errors
        counts[arm] = dict(courses=len(families), claims=sum(labels.values()),
                           supported=labels[True], unsupported=labels[False], disputed=labels[None],
                           courses_with_unsupported=len(errors), courses_with_disputed=len(disputed),
                           wrong_scope=failed_scope, unlocated=failed_location)
    new = affected[candidate] - affected[baseline]
    recovered = affected[baseline] - affected[candidate]
    n = len(new) + len(recovered)
    # This is a product veto for harm, separate from the efficacy alpha-spending test.
    p = sum(comb(n, k) for k in range(len(new), n + 1)) / 2**n
    gates = dict(all_sources_in_scope=not counts[candidate]["wrong_scope"],
                 all_citations_located=not counts[candidate]["unlocated"],
                 no_clear_increase_in_unsupported_courses=not (len(new) > len(recovered) and p <= .05))
    ids = {family: arms[candidate][family]["question_id"] for family in families}
    return dict(baseline=baseline, candidate=candidate, arms=counts,
                new_unsupported=sorted(ids[f] for f in new),
                recovered_unsupported=sorted(ids[f] for f in recovered),
                exact_one_sided_p_for_harm=p, gates=gates, passed=all(gates.values()))
