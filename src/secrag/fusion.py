"""Weighted reciprocal rank fusion with provenance. Lesson 19/65; Cormack, Clarke & Buettcher, SIGIR 2009.

score(d) = sum over retrievers r whose list contains d of  weight[r] / (k + rank_r(d)),  rank starts at 1.
Ranks, not scores: BM25 scores are unbounded and corpus-dependent, cosines are in [-1, 1], so adding raw
scores needs a per-corpus alpha that breaks on re-index. Ranks are comparable across retrievers.
"""


def rrf(rankings, k=60, weights=None):
    """Weighted reciprocal rank fusion.

    rankings: dict retriever name -> list of doc ids, best first, e.g. {"dense": [4, 9, 2], "bm25": [9, 7]}.
    weights:  optional dict name -> float; a retriever not in it gets 1.0. A weight for a name that is NOT in
              rankings is a typo: ValueError.
    k must be > 0, else ValueError.

    Returns a list of (doc_id, score, ranks) sorted by score descending, ties -> lower doc_id first, where
    ranks is a dict name -> 1-based rank of the doc in that retriever's list, only for lists containing it.
        rrf({"dense": [4, 9], "bm25": [9]})  ->  [(9, 1/62 + 1/61, {"dense": 2, "bm25": 1}),
                                                  (4, 1/61,        {"dense": 1})]
    A retriever with weight 0 still records ranks (useful for debugging) but adds nothing to the score.
    """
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