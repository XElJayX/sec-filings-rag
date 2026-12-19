"""Weighted reciprocal rank fusion with provenance. Lesson 19/65; Cormack, Clarke & Buettcher, SIGIR 2009.

score(d) = sum over retrievers r whose list contains d of  weight[r] / (k + rank_r(d)),  rank starts at 1.
Ranks, not scores: BM25 scores are unbounded and corpus-dependent, cosines are in [-1, 1], so adding raw
scores needs a per-corpus alpha that breaks on re-index. Ranks are comparable across retrievers.
"""


def rrf(rankings, k=60, weights=None):
    if k <= 0:
        raise ValueError("k must be positive")

    if weights is None:
        weights = {}

    for name in weights:
        if name not in rankings:
            raise ValueError(f"weight for unknown retriever {name!r}")

    scores = {}
    ranks = {}

    for name, ranking in rankings.items():
        weight = weights.get(name, 1.0)

        for rank, doc_id in enumerate(ranking, start=1):
            contribution = weight / (k + rank)

            scores[doc_id] = (
                scores.get(doc_id, 0.0) + contribution
            )

            ranks.setdefault(doc_id, {})[name] = rank

    results = [
        (doc_id, scores[doc_id], ranks[doc_id])
        for doc_id in scores
    ]

    return sorted(results, key=lambda x: (-x[1], x[0]))