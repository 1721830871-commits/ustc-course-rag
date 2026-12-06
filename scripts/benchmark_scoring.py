"""Compare full-corpus and scoped BM25 on generated review-like text."""
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from course_rag.scoped_search import ScopedBM25Index


def main():
    queries = ["作业", "虚构模型", "期末口试", "分析说明"]
    texts = [f"虚构课程{i % 80}，练习说明{i}，测试事项{queries[i % 4]}。" for i in range(1600)]
    index = ScopedBM25Index(texts)
    samples = [[], []]
    comparisons = 0
    for iteration in range(42):
        eligible = list(range(iteration % 80, len(texts), 80))
        query = queries[iteration % len(queries)]
        scores = {}
        for scoped in (iteration % 2 == 0, iteration % 2 != 0):
            start = perf_counter_ns()
            scores[scoped] = (index.score_in_scope(query, eligible) if scoped else index.score(query)[eligible])
            elapsed = (perf_counter_ns() - start) / 1_000_000
            if iteration >= 2:
                samples[int(scoped)].append(elapsed)
        np.testing.assert_array_equal(scores[True], scores[False])
        if iteration >= 2:
            comparisons += len(eligible)
    for label, values in zip(("full_then_filter", "score_scoped"), samples):
        print(f"{label}: P95 {np.percentile(values, 95):.3f} ms ({len(values)} hot queries)")
    print(f"Exact agreement for all {comparisons} synthetic query–chunk pairs.")


if __name__ == "__main__":
    main()
