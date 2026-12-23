"""Cross-encoder reranking: stage 2 of retrieve-then-rerank. Lesson 19/66; Nogueira & Cho 2019.

Stage 1 (hybrid BM25 + dense, fusion.py) returns N candidate chunk ids, best first.
Stage 2 scores each (question, chunk) pair jointly with a cross-encoder and keeps the top K.
The reranker only REORDERS stage 1's candidates, so reranked recall@K <= stage-1 recall@N.

`rerank` and `two_stage` are pure: the model comes in as `score_pairs`, a callable that takes a list of
(query, text) pairs and returns one float per pair. Tests pass a fake; the experiment passes
CrossEncoderScorer (below), which needs sentence-transformers.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Reranked:
    doc_id: int        # chunk index in this filing
    score: float       # cross-encoder relevance (higher = more relevant; not a probability)
    first_rank: int    # where stage 1 had it, starting at 1 (provenance: "moved from 14 to 1")


def rerank(query, candidates, texts, score_pairs, top_k):
    """TODO 1 (yours): rescore stage 1's candidates and return the best top_k as Reranked, best first.

    candidates:  chunk ids from stage 1, best first. Only these get scored.
    texts:       texts[doc_id] -> chunk text (a list or a dict both work with [ ]).
    score_pairs: call it ONCE with every pair (one batch: per-pair calls multiply latency by N).
                 Each pair is (query, text): QUERY FIRST. The model is not symmetric.
    Sort by score descending; on a tie, the better first_rank wins (stage 1 breaks ties).
    top_k <= 0 or no candidates -> [] (and don't call score_pairs).
    A doc_id appearing twice in candidates -> ValueError.
    """
    if top_k<=0 or not candidates:
        return []
    if len(set(candidates)) != len(candidates):
        raise ValueError("Duplicate doc ids")
    results = []
    pairs = [(query,texts[i]) for i in candidates]

    scores = score_pairs(pairs)

    for rank, (doc_id,score) in enumerate(zip(candidates,scores), start= 1):
        results.append(Reranked(doc_id,score,rank))

    return sorted( results, key= lambda x: (-x.score, x.first_rank))[:top_k]


def two_stage(query, retrieve, texts, score_pairs, top_n, top_k):
    """TODO 2 (yours): retrieve(query, top_n) -> ids best first; rerank those down to top_k.

    top_n < top_k -> ValueError: there is nothing to choose between (the lesson says pick N >= 3K).
    """
    if top_n < top_k:
        raise ValueError("there is nothing to choose between")
    return rerank(query,retrieve(query,top_n),texts,score_pairs,top_k)


class CrossEncoderScorer:
    """Plumbing: wraps sentence-transformers' CrossEncoder as a score_pairs callable."""

    def __init__(self, model="cross-encoder/ms-marco-MiniLM-L-6-v2", batch_size=64):
        from sentence_transformers import CrossEncoder  # lazy: unit tests don't need it

        self.model = CrossEncoder(model)
        self.batch_size = batch_size

    def __call__(self, pairs):
        if not pairs:
            return []
        return [float(s) for s in self.model.predict(list(pairs), batch_size=self.batch_size)]
