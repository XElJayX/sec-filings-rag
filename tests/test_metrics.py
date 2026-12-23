# Self-checks for the 19/68 metrics in src/secrag/retrieval_eval.py (TODOs 4-8).
#   Run: venv/bin/python -m pytest -q tests/test_metrics.py
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from secrag.chunking import Chunk  # noqa: E402
from secrag.golden import GoldItem  # noqa: E402
from secrag.retrieval_eval import (  # noqa: E402
    evidence_recall_at_k, gain, hit_at_k, ndcg_at_k, precision_at_k, reciprocal_rank)


def ch(start, end):
    return Chunk(start, end, "x" * (end - start), "t")


# chunk 0 = [0,100), 1 = [100,200), 2 = [200,1000)
CHUNKS = [ch(0, 100), ch(100, 200), ch(200, 1000)]


def q(*groups):
    """q(group0, group1, ...): each group is a tuple of (start, end) spans; first span = that group's quote."""
    (s, e), *alts = groups[0]
    return GoldItem("q", "D", "?", "!", "x", "multi-hop", s, e, tuple(alts), tuple(groups[1:]))


SINGLE = q(((150, 160),))                       # one fact, inside chunk 1
TWO_HOP = q(((150, 160),), ((500, 510),))       # fact A in chunk 1, fact B in chunk 2
GRADED = q(((150, 160), (500, 510)), ((180, 190),))  # chunk 1 holds both facts (gain 2); chunk 2 holds A's alt (gain 1)
NOWHERE = q(((5000, 5010),))


class Gain(unittest.TestCase):
    def test_counts_groups(self):
        self.assertEqual([gain(GRADED, c) for c in CHUNKS], [0, 2, 1])

    def test_two_spans_of_one_group_count_once(self):
        it = q(((110, 120), (150, 160)))
        self.assertEqual(gain(it, CHUNKS[1]), 1)

    def test_touching_is_not_overlap(self):
        self.assertEqual(gain(q(((100, 110),)), CHUNKS[0]), 0)


class EvidenceRecall(unittest.TestCase):
    def test_half_retrieved_multi_hop(self):
        self.assertEqual(evidence_recall_at_k(TWO_HOP, CHUNKS, [1, 0], 2), 0.5)
        self.assertEqual(evidence_recall_at_k(TWO_HOP, CHUNKS, [1, 2], 2), 1.0)
        self.assertEqual(evidence_recall_at_k(TWO_HOP, CHUNKS, [2, 1], 1), 0.5)

    def test_hit_rate_overstates_it(self):
        # the gap this lesson is about: hit_at_k calls this a full hit
        self.assertEqual(hit_at_k(TWO_HOP, CHUNKS, [1, 0], 2), 1)

    def test_group_found_twice_counts_once(self):
        it = q(((10, 20), (150, 160)), ((500, 510),))
        self.assertEqual(evidence_recall_at_k(it, CHUNKS, [0, 1], 2), 0.5)

    def test_single_fact_matches_hit_at_k(self):
        for order in ([0, 1, 2], [2, 0, 1], [1], []):
            for k in (1, 2, 3):
                self.assertEqual(evidence_recall_at_k(SINGLE, CHUNKS, order, k), hit_at_k(SINGLE, CHUNKS, order, k))

    def test_k_zero(self):
        self.assertEqual(evidence_recall_at_k(SINGLE, CHUNKS, [1], 0), 0.0)


class Precision(unittest.TestCase):
    def test_one_of_three(self):
        self.assertAlmostEqual(precision_at_k(SINGLE, CHUNKS, [0, 1, 2], 3), 1 / 3)

    def test_divides_by_k_when_short(self):
        self.assertAlmostEqual(precision_at_k(SINGLE, CHUNKS, [1], 5), 0.2)

    def test_gain_two_is_still_one_slot(self):
        self.assertAlmostEqual(precision_at_k(GRADED, CHUNKS, [1, 0], 2), 0.5)

    def test_k_zero(self):
        self.assertEqual(precision_at_k(SINGLE, CHUNKS, [1], 0), 0.0)


class ReciprocalRank(unittest.TestCase):
    def test_rank_three(self):
        self.assertAlmostEqual(reciprocal_rank(SINGLE, CHUNKS, [0, 2, 1], 3), 1 / 3)

    def test_rank_one(self):
        self.assertEqual(reciprocal_rank(SINGLE, CHUNKS, [1, 0], 3), 1.0)

    def test_outside_k_is_zero(self):
        self.assertEqual(reciprocal_rank(SINGLE, CHUNKS, [0, 2, 1], 2), 0.0)

    def test_any_group_counts(self):
        # first chunk with evidence for ANY fact sets the rank
        self.assertEqual(reciprocal_rank(TWO_HOP, CHUNKS, [0, 2, 1], 3), 0.5)


class NDCG(unittest.TestCase):
    def test_perfect_order(self):
        self.assertAlmostEqual(ndcg_at_k(GRADED, CHUNKS, [1, 2, 0], 3), 1.0)

    def test_relevant_at_rank_two(self):
        self.assertAlmostEqual(ndcg_at_k(SINGLE, CHUNKS, [0, 1, 2], 3), 1 / math.log2(3))

    def test_graded_swap(self):
        dcg = 1 / 1 + 3 / math.log2(3)   # gain-1 chunk first, gain-2 chunk second
        idcg = 3 / 1 + 1 / math.log2(3)
        self.assertAlmostEqual(ndcg_at_k(GRADED, CHUNKS, [2, 1], 2), dcg / idcg)

    def test_ideal_uses_all_chunks_not_just_retrieved(self):
        it = q(((150, 160), (500, 510)))  # chunk 1 and chunk 2 both hold the fact
        self.assertAlmostEqual(ndcg_at_k(it, CHUNKS, [1], 3), 1 / (1 + 1 / math.log2(3)))

    def test_no_evidence_anywhere(self):
        self.assertEqual(ndcg_at_k(NOWHERE, CHUNKS, [0, 1, 2], 3), 0.0)

    def test_k_zero(self):
        self.assertEqual(ndcg_at_k(SINGLE, CHUNKS, [1], 0), 0.0)


if __name__ == "__main__":
    unittest.main()
