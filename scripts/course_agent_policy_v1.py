"""Local scoped evidence agent. Resolve a course, retrieve and choose at most one extra action."""
import json
import re
from time import perf_counter

from course_rag.common import ROOT
from course_rag.scoped_search import best_review_fragments
from course_rag.evidence_plan_v1 import (
    _catalog_names, _compact, _course_references, _term_references, _RELATIVE_TERM, _TERM,
)
from course_rag.hybrid_retrieval_v1 import reciprocal_rank_fusion


CONFIG = ROOT / "config/course_agent_policy_v1.json"
STRATEGIES = ("fixed_fusion", "always_rerank", "adaptive")
_CURRENT = re.compile(r"今年|本学期|这学期|现行|下学期|明年|最新(?:课程|规定|安排)")
_COURSE_NUMBER = re.compile(r"课程(?:编号|id)[:#：]?([1-9][0-9]{0,8})(?![0-9])")
_FILLER = re.compile(
    r"20\d{2}年?[春夏秋冬](?:季)?(?:学期)?|课程(?:编号|id)[:#：]?\d+|"
    r"历史点评|历史评论|学生点评|有同学|有学生|评论|点评|反馈|评价|回忆|提到|"
    r"请问|请说明|老师|这门课|课程|学期|请根据|具体|如何|怎样|怎么|是否|什么|可以|有没有|哪些"
)


class ScopeCatalog:
    def __init__(self, courses, terms):
        self.courses = courses
        self.terms = terms
        self.by_name, self.teachers = _catalog_names(courses)
        self.all_teachers = {t for names in self.teachers.values() for t in names}

    def resolve(self, question, provided):
        text = _compact(question)
        if provided is not None:
            if not isinstance(provided, dict):
                raise ValueError("provided_scope must be an object")
            cid = provided.get("course_id")
            if type(cid) is not int or cid not in self.courses:
                return None, [], "course_required"
            teacher = provided.get("teacher_group")
            if teacher != self.courses[cid]["teacher_group"]:
                return None, [cid], "teacher_conflict"
            term = provided.get("term")
            if term is not None and (not isinstance(term, str) or not _TERM.fullmatch(term)):
                raise ValueError("term must be YYYY春/夏/秋/冬 or null")
        else:
            cid, term = None, None

        typed = {int(m[1]) for m in _COURSE_NUMBER.finditer(text)}
        quoted = [name for name in re.findall(r"《([^》]{1,100})》", text) if name in self.by_name]
        # Natural-language course names can occur next to dates, punctuation or teacher names.
        refs = quoted or [entry[2] for entry in _course_references(text, self.by_name)]
        if not refs and "《" not in text:
            names = sorted((name for name in self.by_name if name in text), key=len, reverse=True)
            refs = [name for name in names if not any(len(other) > len(name) and name in other for other in names)]
        refs = list(dict.fromkeys(refs))
        if len(refs) > 1 or len(typed) > 1:
            return None, [], "multiple_courses"
        if typed and not typed <= self.courses.keys():
            return None, [], "unknown_course_id"
        ids = set(self.by_name[refs[0]]) if refs else typed or ({cid} if cid else set())
        if typed:
            ids &= typed
        if cid is not None:
            ids &= {cid}
        if not ids:
            return None, [], "course_required"
        # Remove the title to avoid treating an embedded personal name as an instructor.
        context = text.replace(refs[0], " ") if refs else text
        teacher_names = {name for i in ids for name in self.teachers.get(i, ()) if name in context}
        # An explicitly named unrelated lecturer calls for clarification even for a unique title.
        foreign_teacher = any(
            f"{name}老师" in context or f"{name}教授" in context
            for name in self.all_teachers if name not in teacher_names and name in context
        )
        if foreign_teacher:
            return None, sorted(ids), "teacher_conflict"
        if teacher_names:
            # A named instructor group can be listed both alone and in co-taught records.
            # Prefer the exact named group. Partial membership is used only if unique.
            exact = {i for i in ids if set(self.teachers.get(i, ())) == teacher_names}
            ids = exact or {i for i in ids if teacher_names <= set(self.teachers.get(i, ()))}
        if len(ids) != 1:
            return None, sorted(ids), "teacher_required"
        cid = next(iter(ids))
        found, _ = _term_references(context, term, {cid: self.terms.get(cid, set())})
        if found is None or (not found and _RELATIVE_TERM.search(context) and term is None):
            return None, [cid], "term_required"
        requested = {v for _, _, v in found}
        if len(requested) > 1 or (term is not None and requested and requested != {term}):
            return None, [cid], "term_conflict"
        term = next(iter(requested), term)
        scope = {"course_id": cid, "teacher_group": self.courses[cid]["teacher_group"], "term": term}
        return scope, [cid], None

    def focus(self, question, scope):
        text = _compact(question)
        cid = scope["course_id"]
        for word in [_compact(self.courses[cid]["name"]), *self.teachers.get(cid, ())]:
            text = text.replace(word, " ")
        return _FILLER.sub(" ", text)


class CandidateRetriever:
    """Reuse the frozen branch scoring functions and expose passages for all twenty candidates."""
    def __init__(self, engine):
        self.engine = engine

    def retrieve(self, query, scope, limit):
        engine = self.engine
        indexes = []
        for index in engine.by_course.get(scope["course_id"], ()):
            review = engine.reviews[engine.chunks[index]["review_id"]]
            if review["teacher_group"] == scope["teacher_group"] and (
                    scope["term"] is None or review["term"] == scope["term"]):
                indexes.append(index)
        if not indexes:
            return [], False
        vector = engine.encoder.encode([query], query=True)[0]
        dense, chosen = best_review_fragments(engine.chunks, indexes, engine.vectors[indexes] @ vector)
        lexical, _ = best_review_fragments(engine.chunks, indexes, engine.bm25.score_in_scope(query, indexes))
        fused = reciprocal_rank_fusion(lexical, dense, limit=limit)
        candidates = []
        for rank, (rid, score) in enumerate(fused, 1):
            review = engine.reviews[rid]
            candidates.append({
                **engine.chunks[chosen[rid]], "course_id": review["course_id"],
                "teacher_group": review["teacher_group"], "source": review["source"],
                "term": review["term"], "fusion_rank": rank, "fusion_score": score,
            })
        return candidates, True

    def rerank(self, question, candidates):
        scores = self.engine.reranker.score(question, [c["excerpt"] for c in candidates])
        scored = [dict(c, rerank_score=float(s)) for c, s in zip(candidates, scores, strict=True)]
        return sorted(scored, key=lambda row: (-row["rerank_score"], row["review_id"]))


def matches_slot(slot, passage):
    text = _compact(passage["excerpt"])
    return any(keyword in text for keyword in slot["evidence"])


def query_slots(focus, configured):
    slots = [s for s in configured if any(x in focus for x in s["ask"])]
    # A precise request (e.g. open-book vs closed-book) subsumes the general exam topic.
    specific = {s["name"] for s in slots}
    redundant = set()
    if specific & {"考试形式", "考题内容"}:
        redundant.add("考试安排")
    if "成绩构成" in specific:
        redundant.add("给分反馈")
    if "提交与分组" in specific:
        redundant.add("作业要求")
    return [s for s in slots if s["name"] not in redundant]


def missing_slots(slots, passages):
    return [slot for slot in slots if not any(matches_slot(slot, p) for p in passages)]


def lexical_anchor(focus, rows):
    """Fallback for questions outside the domain vocabulary. A matching bigram is only a routing cue."""
    grams = set(re.findall(r"[a-z0-9]{2,}", focus))
    for part in re.findall(r"[\u3400-\u9fff]{2,}", focus):
        grams.update(part[i:i+2] for i in range(len(part)-1))
    grams -= {"老师", "同学", "一下", "的课", "课程", "内容", "可以", "知道", "自己", "有没", "没有", "时候", "这个"}
    return bool(grams) and any(any(g in _compact(row["excerpt"]) for g in grams) for row in rows)


def merge_followup(initial, followup, target, limit, evidence_limit):
    """Keep the original ranking when the focused query finds no new sign of the missing topic."""
    match = next((p for p in followup[:evidence_limit] if matches_slot(target, p)), None)
    if match is None:
        return initial
    first = {p["review_id"]: p for p in initial}
    second = {p["review_id"]: p for p in followup}
    order = reciprocal_rank_fusion(list(first), list(second), limit=limit)
    selected = [match]
    for rid, _ in order:
        if rid != match["review_id"]:
            selected.append(first[rid] if rid in first else second[rid])
    return selected[:limit]


class CourseAgentPolicy:
    def __init__(self, *, catalog, retriever):
        self.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        self.catalog = catalog
        self.retriever = retriever

    def run(self, question, *, strategy, provided_scope=None):
        if strategy not in STRATEGIES:
            raise ValueError("Unknown strategy")
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 500:
            raise ValueError("question must be 1 to 500 characters")
        started = perf_counter()
        scope, choices, unresolved = self.catalog.resolve(question, provided_scope)
        result = dict(
            strategy=strategy, scope_source="provided" if provided_scope is not None else "question",
            scope=scope, choices=choices, action=None, reason=None, message=None, evidence=[],
            initial_candidate_ids=[], candidate_ids=[], initial_top4_ids=[], trace=[],
            counts=dict(retrieval_calls=0, query_encoder_calls=0, reranker_calls=0, supplement_calls=0),
        )
        trace = result["trace"]
        counts = result["counts"]

        def finish(action, reason, message=None):
            result.update(action=action, reason=reason, message=message,
                          elapsed_ms=(perf_counter() - started)*1000)
            trace.append({"action": action, "reason": reason})
            return result

        if unresolved:
            message = "请明确要查询的课程、任课教师和历史学期。"
            if choices and len(choices) > 1:
                names = list(dict.fromkeys(self.catalog.courses[c]["teacher_group"] for c in choices))
                message = "请明确任课教师。课程目录中的教师组合包括" + "、".join(names[:6]) + "。"
            # Preserve unambiguous parts for the follow-up without committing to a course.
            terms, _ = _term_references(_compact(question), None, {})
            unique_terms = {item[2] for item in terms or []}
            known_course = choices[0] if len(choices) == 1 and unresolved == "term_required" else None
            result["scope"] = {
                "course_id": known_course,
                "teacher_group": self.catalog.courses[known_course]["teacher_group"] if known_course else None,
                "term": next(iter(unique_terms)) if len(unique_terms) == 1 else None,
            }
            return finish("clarify", unresolved, message)
        if _CURRENT.search(_compact(question)) and not (scope["term"] and scope["term"] in _compact(question)):
            return finish("insufficient", "historical_boundary", "历史点评无法确认本学期或未来的安排。")
        focus = self.catalog.focus(question, scope)
        slots = query_slots(focus, self.config["slots"])
        depth = self.config["candidate_limit"]
        top = self.config["evidence_limit"]
        result["requested_topics"] = [s["name"] for s in slots]

        def retrieve(query, kind):
            rows, encoded = self.retriever.retrieve(query, scope, depth)
            counts["retrieval_calls"] += 1
            counts["query_encoder_calls"] += int(encoded)
            counts["supplement_calls"] += int(kind == "supplement")
            trace.append({"action": kind, "query": query, "candidate_ids": [r["review_id"] for r in rows]})
            return rows

        initial = retrieve(question, "retrieve")
        result["initial_candidate_ids"] = [p["review_id"] for p in initial]
        result["initial_top4_ids"] = result["initial_candidate_ids"][:top]
        if not initial:
            return finish("insufficient", "empty_scope", "所选范围没有可检索的点评。")
        rows = initial
        missing = missing_slots(slots, initial[:top])
        rerank_reason = None
        if strategy == "always_rerank":
            rerank_reason = "always_rerank"
        elif strategy == "adaptive":
            # Rerank only when a cheaper observable suggests an available candidate could help.
            in_tail = any(matches_slot(s, p) for s in missing for p in initial[top:])
            weak_first = bool(slots) and len(initial) > top and not missing and bool(
                missing_slots(slots, initial[:1]))
            if in_tail or weak_first:
                rerank_reason = "topic_below_cutoff" if in_tail else "weak_first_result"
            elif len(missing) == 1:
                target = missing[0]
                query = target["name"] + " " + " ".join(target["evidence"][:6])
                extra = retrieve(query, "supplement")
                rows = merge_followup(initial, extra, target, depth, top)
                trace[-1].update(reason="one_missing_topic", topic=target["name"],
                                 second_pass_changed=rows is not initial)
        if rerank_reason is not None:
            rows = self.retriever.rerank(question, initial)
            counts["reranker_calls"] += 1
            trace.append({"action": "rerank", "reason": rerank_reason,
                          "input_ids": result["initial_candidate_ids"]})
        result["candidate_ids"] = [p["review_id"] for p in rows]
        result["evidence"] = rows[:top]
        missing = missing_slots(slots, result["evidence"])
        result["missing_topics"] = [s["name"] for s in missing]
        if missing or (not slots and not lexical_anchor(focus, result["evidence"])):
            return finish("insufficient", "evidence_gap", "当前返回的片段缺少支持问题细节的直接依据。")
        return finish("answer", "retrieved_evidence")
