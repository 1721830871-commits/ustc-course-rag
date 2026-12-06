"""Run the course policy on a local JSON corpus, with optional neural retrieval and generation."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ask_course_agent_v1 import present_plan
from course_agent_context_window_v7 import digest, expand
from course_agent_policy_v1 import CandidateRetriever, CourseAgentPolicy, ScopeCatalog
from course_rag.scoped_search import ScopedBM25Index, best_review_fragments

DEFAULT_QUESTION = "示例甲老师的《回声设计实验》2025秋作业要求提交什么？"


class Corpus:
    def __init__(self, path):
        records = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(records, list) or not records:
            raise ValueError("Provide a nonempty JSON array of review records")
        self.by_course = defaultdict(list)
        self.chunks = []
        self.reviews = {}
        self.courses = {}
        self.terms = defaultdict(set)
        for record in records:
            rid, cid = record["review_id"], record["course_id"]
            if any(type(key) is not int or key <= 0 for key in (rid, cid)) or rid in self.reviews:
                raise ValueError("Review IDs must be unique and all IDs must be positive integers")
            if not all(isinstance(record.get(k), str) and record[k].strip()
                       for k in ("name", "teacher_group", "term", "source", "text")):
                raise ValueError("Missing metadata or review text")
            course = {"name": record["name"], "teacher_group": record["teacher_group"]}
            if self.courses.setdefault(cid, course) != course:
                raise ValueError("A course ID must identify a single course and teacher group")
            self.terms[cid].add(record["term"])
            text = record["text"]
            self.reviews[rid] = {**record, "text_sha": digest(text)}
            start = 0
            while start < len(text):
                end = min(len(text), start + 300)
                while len(text[start:end].encode("utf-8")) > 900:
                    end -= 1
                excerpt = text[start:end]
                if excerpt.strip():
                    self.by_course[cid].append(len(self.chunks))
                    self.chunks.append({**{k: record[k] for k in ("review_id", "course_id", "name", "teacher_group", "term", "source")},
                                        "chunk_id": f"{rid}:{start}", "start": start, "end": end,
                                        "excerpt": excerpt, "excerpt_sha256": digest(excerpt)})
                start = end
        self.bm25 = ScopedBM25Index([chunk["excerpt"] for chunk in self.chunks])


class LexicalRetriever:
    def __init__(self, corpus):
        self.corpus = corpus

    def retrieve(self, query, scope, limit):
        corpus = self.corpus
        ids = [i for i in corpus.by_course.get(scope["course_id"], [])
               if corpus.chunks[i]["teacher_group"] == scope["teacher_group"]
               and (scope["term"] is None or corpus.chunks[i]["term"] == scope["term"])]
        ranking, selected = best_review_fragments(corpus.chunks, ids, corpus.bm25.score_in_scope(query, ids))
        return [dict(corpus.chunks[selected[rid]]) for rid in ranking[:limit]], False


def prepare(args):
    corpus = Corpus(args.data)
    if (args.reranker or args.strategy == "always_rerank") and not (args.encoder and args.reranker):
        raise ValueError("Cross-encoder reranking requires --encoder and --reranker")
    if args.expand and args.strategy != "fixed_fusion":
        raise ValueError("The same-review window comparison uses fixed_fusion")
    if args.encoder:
        from course_rag.embedding import BGE
        corpus.encoder = BGE(args.encoder)
        corpus.vectors = corpus.encoder.encode([r["excerpt"] for r in corpus.chunks])
        if args.reranker:
            from course_rag.reranker_v1 import LocalReranker
            corpus.reranker = LocalReranker(path=args.reranker)
        retriever = CandidateRetriever(corpus)
        backend = "bm25+bge+rrf"
    else:
        retriever = LexicalRetriever(corpus)
        backend = "bm25"
    policy = CourseAgentPolicy(catalog=ScopeCatalog(corpus.courses, corpus.terms), retriever=retriever)
    return corpus, policy, backend


def query(args, question, corpus, policy, backend):
    plan = policy.run(question, strategy=args.strategy)
    if args.expand:
        plan = expand(question, plan, corpus.reviews)
    output = None
    if args.generate and plan["action"] == "answer":
        from course_agent_grounded_generation_v3 import generate
        output = generate(question, plan["evidence"])
    result = present_plan(plan, output)
    result["retrieval_backend"] = backend
    if not args.generate and result["action"] == "answer":
        result["action"] = "evidence_ready"
    return result


def run(args):
    return query(args, args.question, *prepare(args))


def add_pipeline_arguments(parser):
    parser.add_argument("--data", type=Path, default=ROOT / "examples/reviews.json")
    parser.add_argument("--encoder", type=Path, help="Local bge-small-zh-v1.5 directory")
    parser.add_argument("--reranker", type=Path, help="Local bge-reranker-base directory")
    parser.add_argument("--strategy", choices=["fixed_fusion", "always_rerank"], default="fixed_fusion")
    parser.add_argument("--expand", action="store_true", help="Apply bounded, same-review expansion")
    parser.add_argument("--generate", action="store_true", help="Run the local MLX grounded-v3 reader")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_pipeline_arguments(parser)
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    args = parser.parse_args()
    print(json.dumps(run(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
