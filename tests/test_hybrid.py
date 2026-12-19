# Self-checks for src/secrag/bm25.py and src/secrag/fusion.py (lesson 19/65).
# Run: venv/bin/python -m pytest -q tests/test_hybrid.py
import math
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from secrag.bm25 import BM25, tokenize  # noqa: E402
from secrag.fusion import rrf  # noqa: E402

DOCS = [
    "LinkedIn | 19,817 | 17,812 | 16,372",
    "Total revenue increased 15% driven by Azure and LinkedIn revenue growth.",
    "We sunset our Global Ventures operating segment to streamline and simplify our operating structure.",
    "Revenue revenue revenue.",
    "",
]


def brute(texts, query, k1=1.2, b=0.75):
    """Reference: the formula over every doc, no index."""
    tfs = [Counter(tokenize(t)) for t in texts]
    dl = [sum(c.values()) for c in tfs]
    N, avgdl = len(texts), (sum(dl) / len(dl) if dl and sum(dl) else 1.0)
    out = [0.0] * N
    for t in set(tokenize(query)):
        df = sum(1 for c in tfs if t in c)
        idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
        for d in range(N):
            tf = tfs[d].get(t, 0)
            if tf:
                out[d] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl[d] / avgdl))
    return out


class Index(unittest.TestCase):
    def setUp(self):
        self.ix = BM25().fit(DOCS)

    def test_fields(self):
        self.assertEqual(self.ix.N, 5)
        self.assertEqual(self.ix.dl, [len(tokenize(t)) for t in DOCS])
        self.assertAlmostEqual(self.ix.avgdl, sum(self.ix.dl) / 5)

    def test_postings(self):
        self.assertEqual(self.ix.postings["revenue"], [(1, 2), (3, 3)])
        self.assertEqual(self.ix.postings["linkedin"], [(0, 1), (1, 1)])
        self.assertNotIn("", self.ix.postings)

    def test_empty_corpus(self):
        ix = BM25().fit([])
        self.assertEqual((ix.N, ix.avgdl), (0, 1.0))
        self.assertEqual(ix.search("anything"), [])
        self.assertEqual(BM25().fit(["", ""]).avgdl, 1.0)


class Search(unittest.TestCase):
    def setUp(self):
        self.ix = BM25().fit(DOCS)

    def test_matches_brute_force(self):
        for q in ["LinkedIn revenue", "global ventures structure", "revenue growth Azure", "operating"]:
            ref = brute(DOCS, q)
            got = dict(self.ix.search(q, n=10))
            for d, s in enumerate(ref):
                if s > 0:
                    self.assertAlmostEqual(got[d], s, msg=(q, d))
                else:
                    self.assertNotIn(d, got, msg=(q, d))

    def test_order_and_n(self):
        got = self.ix.search("LinkedIn revenue", n=2)
        self.assertEqual(len(got), 2)
        self.assertGreaterEqual(got[0][1], got[1][1])
        self.assertEqual(self.ix.search("LinkedIn", n=0), [])

    def test_repeated_query_word_counts_once(self):
        self.assertEqual(self.ix.search("revenue revenue revenue"), self.ix.search("revenue"))

    def test_unknown_word(self):
        self.assertEqual(self.ix.search("zzzz"), [])
        self.assertEqual(self.ix.search("zzzz LinkedIn"), self.ix.search("LinkedIn"))

    def test_ties_lower_index_first(self):
        ix = BM25().fit(["alpha beta", "alpha beta", "gamma"])
        self.assertEqual([d for d, _ in ix.search("alpha")], [0, 1])

    def test_does_not_score_every_doc(self):
        # postings-only scoring: a doc with no query term must never appear, even with n large
        self.assertEqual({d for d, _ in self.ix.search("global", n=100)}, {2})


class Fusion(unittest.TestCase):
    def test_docstring_example(self):
        got = rrf({"dense": [4, 9], "bm25": [9]})
        self.assertEqual([(d, r) for d, _, r in got], [(9, {"dense": 2, "bm25": 1}), (4, {"dense": 1})])
        self.assertAlmostEqual(got[0][1], 1 / 62 + 1 / 61)
        self.assertAlmostEqual(got[1][1], 1 / 61)

    def test_agreement_beats_single_top(self):
        got = rrf({"dense": [1, 2, 3], "bm25": [5, 3]})
        self.assertEqual(got[0][0], 3)  # 1/63 + 1/62 > 1/61

    def test_weights(self):
        got = rrf({"dense": [1, 2, 3], "bm25": [5, 4]}, weights={"bm25": 3.0})
        self.assertEqual(got[0][0], 5)
        self.assertAlmostEqual(got[0][1], 3 / 61)
        # agreement still wins against a 1x list: doc 3 = 1/63 + 1/62 beats doc 1 = 1/61
        self.assertEqual(rrf({"dense": [1, 2, 3], "bm25": [5, 3]}, weights={"bm25": 0.5})[0][0], 3)

    def test_zero_weight_keeps_ranks(self):
        got = rrf({"dense": [1], "bm25": [2]}, weights={"bm25": 0})
        self.assertEqual(got[0][:1], (1,))
        self.assertEqual(got[1], (2, 0.0, {"bm25": 1}))

    def test_ties_and_k(self):
        got = rrf({"a": [7], "b": [3]}, k=10)
        self.assertEqual([d for d, _, _ in got], [3, 7])
        self.assertAlmostEqual(got[0][1], 1 / 11)

    def test_errors(self):
        with self.assertRaises(ValueError):
            rrf({"dense": [1]}, weights={"bm2": 1.0})
        with self.assertRaises(ValueError):
            rrf({"dense": [1]}, k=0)

    def test_empty(self):
        self.assertEqual(rrf({}), [])
        self.assertEqual(rrf({"dense": []}), [])


if __name__ == "__main__":
    unittest.main()
