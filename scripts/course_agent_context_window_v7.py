"""Expand retrieved intervals contiguously with no knowledge of the question or rubric."""
from collections.abc import Mapping
from hashlib import sha256
import sqlite3

LIMIT = 3600


def digest(text):
    return sha256(text.encode()).hexdigest()


def same_review_windows(seeds, sources, scope, limit=LIMIT):
    """Verify source and seed offsets, then grow one code point on each side, in retrieval order."""
    if len(seeds) > 4 or type(limit) is not int or not 0 < limit <= LIMIT:
        raise ValueError("Invalid evidence budget")
    if len({r["review_id"] for r in seeds}) != len(seeds):
        raise ValueError("Expected distinct reviews")
    if seeds and (type(scope.get("course_id")) is not int or not scope.get("teacher_group") or "term" not in scope):
        raise ValueError("Missing scope")
    bounds, texts = [], []
    for seed in seeds:
        source = sources[seed["review_id"]]
        text = source["text"]
        left, right = seed["start"], seed["end"]
        if (any(seed[k] != source[k] for k in ("review_id", "course_id", "teacher_group", "term", "source"))
                or source["course_id"] != scope["course_id"] or source["teacher_group"] != scope["teacher_group"]
                or (scope["term"] is not None and source["term"] != scope["term"])
                or type(left) is not int or type(right) is not int or not 0 <= left < right <= len(text)
                or not text[left:right].strip() or text[left:right] != seed["excerpt"]
                or digest(text) != source["text_sha"] or digest(seed["excerpt"]) != seed["excerpt_sha256"]):
            raise ValueError("Seed, source, or scope mismatch")
        bounds.append([left, right])
        texts.append(text)
    remaining = limit - sum(len(seed["excerpt"].encode()) for seed in seeds)
    if remaining < 0:
        raise ValueError("Seeds exceed budget")
    while remaining:
        progressed = False
        for idx, (left, right) in enumerate(bounds):
            text = texts[idx]
            if left:
                width = len(text[left - 1].encode())
                if width <= remaining:
                    remaining -= width
                    bounds[idx][0] -= 1
                    progressed = True
            if right < len(text):
                width = len(text[right].encode())
                if width <= remaining:
                    remaining -= width
                    bounds[idx][1] += 1
                    progressed = True
        if not progressed:
            break
    out = []
    for seed, source_text, (left, right) in zip(seeds, texts, bounds):
        if (left, right) == (seed["start"], seed["end"]):
            out.append(seed)
            continue
        excerpt = source_text[left:right]
        out.append({**seed, "start": left, "end": right, "excerpt": excerpt,
                    "excerpt_sha256": digest(excerpt),
                    "context": {"policy": "same-review-round-robin-utf8-v1", "seed_chunk_id": seed["chunk_id"],
                                "seed_start": seed["start"], "seed_end": seed["end"],
                                "seed_sha256": seed["excerpt_sha256"], "source_text_sha256": digest(source_text)}})
    return out

_FIELDS = ("review_id", "course_id", "teacher_group", "term", "source", "text", "text_sha")


def expand(question, retrieval_dict, reviews):
    """Return a plan with bounded same-review context. Accept a source mapping or a SQLite connection."""
    seeds = retrieval_dict["evidence"]
    action = retrieval_dict.get("action")
    if not seeds or retrieval_dict.get("strategy") != "fixed_fusion" or (
        action != "answer" and (action != "insufficient" or retrieval_dict.get("reason") != "evidence_gap")
    ):
        return dict(retrieval_dict)
    scope = retrieval_dict["scope"]
    choices = retrieval_dict.get("choices")
    if (not isinstance(scope, dict) or type(scope.get("course_id")) is not int
            or not isinstance(choices, list) or len(choices) != 1
            or type(choices[0]) is not int or choices[0] != scope["course_id"]):
        raise ValueError("Expected a uniquely resolved course")
    if not isinstance(seeds, list) or len(seeds) > 4 or any(type(s.get("review_id")) is not int for s in seeds):
        raise ValueError("Expected one to four identified evidence rows")
    if isinstance(reviews, sqlite3.Connection):
        ids = [s["review_id"] for s in seeds]
        placeholders = ",".join("?" for _ in ids)
        records = reviews.execute(
            "SELECT r.review_id,r.course_id,c.teacher_group,r.term,r.source,r.text,r.text_sha "
            "FROM review AS r JOIN course AS c USING(course_id) "
            f"WHERE r.review_id IN ({placeholders})", ids,
        )
        sources = {row[0]: dict(zip(_FIELDS, row)) for row in records}
    elif isinstance(reviews, Mapping):
        sources = reviews
    else:
        raise TypeError("Expected a review mapping or SQLite connection")
    if any(s["review_id"] not in sources for s in seeds):
        raise ValueError("Missing selected source review")
    return {**retrieval_dict, "evidence": same_review_windows(seeds, sources, scope)}
