"""Self-checks for src/secrag/rerank.py (19/66). Fake scorers, no model needed.

    venv/bin/python -m pytest -q tests/test_rerank.py
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from secrag.rerank import Reranked, rerank, two_stage  # noqa: E402

TEXTS = [
    "the board met in March",                      # 0
    "revenue was 10 billion dollars",              # 1
    "net revenue grew to 12 billion dollars",      # 2
    "employees number 160000",                     # 3
    "vendor non-trade receivables were 32 billion",  # 4
]


def overlap(pairs):
    """Fake cross-encoder: number of query words that appear in the text."""
    return [float(len(set(q.split()) & set(t.split()))) for q, t in pairs]


class Recorder:
    def __init__(self, fn=overlap):
        self.calls, self.fn = [], fn

    def __call__(self, pairs):
        self.calls.append(list(pairs))
        return self.fn(pairs)


def test_reorders_by_score():
    out = rerank("vendor non-trade receivables", [0, 1, 4], TEXTS, overlap, 3)
    assert [r.doc_id for r in out] == [4, 0, 1]  # 0 and 1 tie at 0.0: stage-1 order


def test_promotes_low_first_rank_and_keeps_provenance():
    out = rerank("net revenue grew billion", [0, 3, 1, 2], TEXTS, overlap, 2)
    assert out[0] == Reranked(doc_id=2, score=4.0, first_rank=4)
    assert out[1].doc_id == 1 and out[1].first_rank == 3


def test_returns_reranked_objects_best_first():
    out = rerank("revenue billion dollars", [0, 1, 2, 3], TEXTS, overlap, 4)
    assert all(isinstance(r, Reranked) for r in out)
    scores = [r.score for r in out]
    assert scores == sorted(scores, reverse=True)


def test_tie_broken_by_first_rank():
    out = rerank("billion", [2, 1, 4], TEXTS, overlap, 3)  # all three score 1.0
    assert [r.doc_id for r in out] == [2, 1, 4]
    assert [r.first_rank for r in out] == [1, 2, 3]


def test_query_first_in_every_pair():
    rec = Recorder()
    rerank("my query", [3, 1], TEXTS, rec, 2)
    assert rec.calls == [[("my query", TEXTS[3]), ("my query", TEXTS[1])]]


def test_one_batched_call_only_candidates_scored():
    rec = Recorder()
    rerank("revenue", [1, 2], TEXTS, rec, 1)
    assert len(rec.calls) == 1
    assert {t for _, t in rec.calls[0]} == {TEXTS[1], TEXTS[2]}


def test_top_k_larger_than_candidates():
    assert len(rerank("revenue", [1, 2], TEXTS, overlap, 10)) == 2


def test_empty_and_nonpositive_k_do_not_call_model():
    rec = Recorder()
    assert rerank("revenue", [], TEXTS, rec, 5) == []
    assert rerank("revenue", [1, 2], TEXTS, rec, 0) == []
    assert rec.calls == []


def test_duplicate_candidates_raise():
    with pytest.raises(ValueError):
        rerank("revenue", [1, 2, 1], TEXTS, overlap, 2)


def test_texts_can_be_a_dict():
    texts = {10: "apples", 20: "revenue billion"}
    out = rerank("revenue", [10, 20], texts, overlap, 1)
    assert out[0].doc_id == 20 and out[0].first_rank == 2


def test_two_stage_passes_top_n_and_reranks():
    seen = {}

    def retrieve(q, n):
        seen["n"] = n
        return [0, 3, 1, 2, 4][:n]

    out = two_stage("net revenue grew billion", retrieve, TEXTS, overlap, top_n=4, top_k=1)
    assert seen["n"] == 4
    assert out[0].doc_id == 2 and out[0].first_rank == 4


def test_two_stage_cannot_beat_stage_one_recall():
    # the best chunk (4) is at stage-1 rank 5; with N = 3 the reranker never sees it
    out = two_stage("vendor non-trade receivables", lambda q, n: [0, 1, 2, 3, 4][:n], TEXTS, overlap, 3, 3)
    assert 4 not in [r.doc_id for r in out]


def test_two_stage_n_below_k_raises():
    with pytest.raises(ValueError):
        two_stage("q", lambda q, n: [0, 1], TEXTS, overlap, top_n=2, top_k=5)
