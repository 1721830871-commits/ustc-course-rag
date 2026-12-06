"""Experimental handoff of scoped fixed-fusion evidence to a downstream reader."""

from hashlib import sha256

from course_agent_generation_v1 import MAX_BYTES


def _eligible_excerpt(row, scope):
    if not isinstance(row, dict):
        return False
    excerpt = row.get("excerpt")
    start, end = row.get("start"), row.get("end")
    term = row.get("term")
    return (
        type(row.get("review_id")) is int
        and type(row.get("course_id")) is int
        and row["course_id"] == scope["course_id"]
        and row.get("teacher_group") == scope["teacher_group"]
        and isinstance(term, str) and bool(term.strip())
        and (scope["term"] is None or term == scope["term"])
        and isinstance(excerpt, str) and bool(excerpt.strip())
        and type(start) is int and type(end) is int
        and 0 <= start < end and end - start == len(excerpt)
        and row.get("excerpt_sha256") == sha256(excerpt.encode()).hexdigest()
    )


def route(question, retrieval_dict):
    """Return a reader-dispatch action. The reader decides if it can answer from the excerpts."""
    action = retrieval_dict["action"]
    if (
        action != "insufficient" or retrieval_dict.get("reason") != "evidence_gap"
        or retrieval_dict.get("strategy") != "fixed_fusion"
        or not isinstance(question, str) or not question.strip()
    ):
        return action
    scope = retrieval_dict.get("scope")
    choices = retrieval_dict.get("choices")
    rows = retrieval_dict.get("evidence")
    if (
        not isinstance(scope, dict) or type(scope.get("course_id")) is not int
        or not isinstance(scope.get("teacher_group"), str) or not scope["teacher_group"].strip()
        or "term" not in scope or (scope["term"] is not None and
                                   (not isinstance(scope["term"], str) or not scope["term"].strip()))
        or not isinstance(choices, list) or len(choices) != 1
        or type(choices[0]) is not int or choices[0] != scope["course_id"]
        or not isinstance(rows, list) or not 1 <= len(rows) <= 4
        or not all(_eligible_excerpt(row, scope) for row in rows)
        or len({row["review_id"] for row in rows}) != len(rows)
        or sum(len(row["excerpt"].encode()) for row in rows) > MAX_BYTES
    ):
        return action
    return "answer"
