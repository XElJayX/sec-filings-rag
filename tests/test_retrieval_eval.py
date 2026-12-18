# Self-checks for src/secrag/retrieval_eval.py (D-004 metrics).  Run: venv/bin/python -m pytest -q tests/test_retrieval_eval.py
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from secrag.chunking import Chunk  # noqa: E402
from secrag.golden import GoldItem  # noqa: E402
from secrag.retrieval_eval import hit_at_k, hit_within_budget, summarize  # noqa: E402


def item(start, end, alts=()):
    return GoldItem("q", "D", "?", "!", "x", "table", start, end, alts)


def ch(start, end):
    return Chunk(start, end, "x" * (end - start), "t")


# chunk 0 = [0,100), 1 = [100,200), 2 = [200,1000)
CHUNKS = [ch(0, 100), ch(100, 200), ch(200, 1000)]


class HitAtK(unittest.TestCase):
    def test_hit_inside_k(self):
        self.assertEqual(hit_at_k(item(150, 160), CHUNKS, [0, 1, 2], 2), 1)

    def test_miss_outside_k(self):
        self.assertEqual(hit_at_k(item(150, 160), CHUNKS, [2, 0, 1], 2), 0)

    def test_alt_quote_counts(self):
        self.assertEqual(hit_at_k(item(150, 160, ((10, 20),)), CHUNKS, [0], 1), 1)

    def test_k_bigger_than_ranking_and_zero(self):
        self.assertEqual(hit_at_k(item(150, 160), CHUNKS, [0, 1], 50), 1)
        self.assertEqual(hit_at_k(item(150, 160), CHUNKS, [1], 0), 0)

    def test_touching_is_not_overlap(self):
        self.assertEqual(hit_at_k(item(100, 110), CHUNKS, [0], 1), 0)


class Budget(unittest.TestCase):
    def test_big_chunk_is_cut(self):
        # chunk 2 is 800 chars; with budget 300 only [200, 500) is read
        self.assertEqual(hit_within_budget(item(450, 460), CHUNKS, [2], 300), 1)
        self.assertEqual(hit_within_budget(item(600, 610), CHUNKS, [2], 300), 0)

    def test_budget_spans_several_chunks(self):
        # 100 + 100 chars used, 50 left for chunk 2 -> reads [200, 250)
        self.assertEqual(hit_within_budget(item(240, 245), CHUNKS, [0, 1, 2], 250), 1)
        self.assertEqual(hit_within_budget(item(260, 265), CHUNKS, [0, 1, 2], 250), 0)

    def test_stops_when_budget_used(self):
        self.assertEqual(hit_within_budget(item(150, 160), CHUNKS, [0, 1], 100), 0)

    def test_zero_budget(self):
        self.assertEqual(hit_within_budget(item(0, 10), CHUNKS, [0], 0), 0)


class Summarize(unittest.TestCase):
    def test_means_and_kinds(self):
        rows = [{"kind": "table", "r@5": 1, "b2500": 0},
                {"kind": "table", "r@5": 0, "b2500": 0},
                {"kind": "numeric", "r@5": 1, "b2500": 1}]
        s = summarize(rows)
        self.assertEqual(s["n"], 3)
        self.assertAlmostEqual(s["r@5"], 2 / 3)
        self.assertAlmostEqual(s["b2500"], 1 / 3)
        self.assertEqual(s["by_kind"], {"table": 0.5, "numeric": 1.0})

    def test_empty(self):
        self.assertEqual(summarize([]), {"n": 0, "by_kind": {}})


if __name__ == "__main__":
    unittest.main()
