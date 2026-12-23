# Self-checks for src/secrag/golden.py (alt_quotes, D-005).  Run: py -m unittest discover -s tests -v
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from secrag.golden import GoldItem, evidence_hit, load_golden, locate_alts  # noqa: E402

# "Interest income" appears as prose (once) and as a table row (once); "786" appears 3 times.
DOC = (
    "Interest income was $786 million in 2025, compared to $988 million in 2024.\n"
    "\n"
    "Interest income | 786 | 988 | 907\n"
    "Translation adjustments | $786 | $(209)\n"
)
MAIN = "Interest income was $786 million in 2025"
ALT = "Interest income | 786 | 988"


def row(**extra):
    base = {"id": "ko-004", "doc_id": "KO", "question": "q", "answer": "a", "quote": MAIN, "kind": "numeric"}
    base.update(extra)
    return base


def load(*rows):
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "KO.txt").write_text(DOC, encoding="utf-8")
        g = Path(d) / "golden.jsonl"
        g.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return load_golden(g, text_dir=d)


def item(spans):
    (s, e), *alts = spans
    return GoldItem("x", "KO", "q", "a", "quote", "numeric", s, e, tuple(alts))


class TestLocateAlts(unittest.TestCase):
    def test_absent_field_gives_empty_tuple(self):
        self.assertEqual(locate_alts(DOC, None, (0, 10)), ())

    def test_empty_list_gives_empty_tuple(self):
        self.assertEqual(locate_alts(DOC, [], (0, 10)), ())

    def test_locates_each_alt_in_order(self):
        start = DOC.index(ALT)
        trans = DOC.index("Translation adjustments")
        spans = locate_alts(DOC, [ALT, "Translation adjustments"], (0, 10))
        self.assertEqual(spans, ((start, start + len(ALT)), (trans, trans + len("Translation adjustments"))))
        self.assertIsInstance(spans, tuple)

    def test_plain_string_is_rejected_not_iterated(self):
        with self.assertRaisesRegex(ValueError, "list of non-empty strings"):
            locate_alts(DOC, ALT, (0, 10))

    def test_empty_string_and_non_string_rejected(self):
        for bad in ([""], ["ok", 786], [None]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "list of non-empty strings"):
                locate_alts(DOC, bad, (0, 10))

    def test_missing_alt_names_its_index(self):
        with self.assertRaisesRegex(ValueError, r"alt_quotes\[1\]: quote not found"):
            locate_alts(DOC, [ALT, "no such text"], (0, 10))

    def test_repeated_alt_names_its_index(self):
        with self.assertRaisesRegex(ValueError, r"alt_quotes\[0\]: quote occurs 3 times"):
            locate_alts(DOC, ["786"], (0, 10))

    def test_alt_overlapping_main_quote_rejected(self):
        main = (0, len(MAIN))
        with self.assertRaisesRegex(ValueError, r"alt_quotes\[0\] overlaps"):
            locate_alts(DOC, ["was $786 million in 2025, compared"], main)

    def test_alt_overlapping_earlier_alt_rejected(self):
        with self.assertRaisesRegex(ValueError, r"alt_quotes\[1\] overlaps"):
            locate_alts(DOC, [ALT, "| 988 | 907"], (0, 10))

    def test_adjacent_spans_are_not_overlap(self):
        # The main span ends exactly where the alt begins: touching, not overlapping.
        locate_alts(DOC, ["$988 million in 2024."], (0, DOC.index("$988")))


class TestLoadGolden(unittest.TestCase):
    def test_item_without_alts_has_one_span(self):
        (it,) = load(row())
        self.assertEqual(it.alt_spans, ())
        self.assertEqual(it.spans, ((0, len(MAIN)),))

    def test_item_with_alts_main_span_first(self):
        (it,) = load(row(alt_quotes=[ALT]))
        start = DOC.index(ALT)
        self.assertEqual(it.spans, ((0, len(MAIN)), (start, start + len(ALT))))

    def test_bad_alt_reported_with_line_and_id(self):
        with self.assertRaises(ValueError) as cm:
            load(row(), row(id="ko-005", alt_quotes=["786"]))
        self.assertIn("line 2 (ko-005): alt_quotes[0]", str(cm.exception))


class TestAlsoNeeds(unittest.TestCase):
    """19/68 plumbing (mine): extra evidence groups for multi-hop questions."""
    OTHER = "Translation adjustments"

    def test_absent_means_one_group(self):
        (it,) = load(row())
        self.assertEqual(it.groups, (it.spans,))

    def test_second_group_located_with_its_alts(self):
        (it,) = load(row(also_needs=[{"quote": self.OTHER, "alt_quotes": [ALT]}]))
        o, a = DOC.index(self.OTHER), DOC.index(ALT)
        self.assertEqual(len(it.groups), 2)
        self.assertEqual(it.groups[1], ((o, o + len(self.OTHER)), (a, a + len(ALT))))
        self.assertEqual(it.spans, ((0, len(MAIN)),))  # first group untouched: hit@k means what it always did

    def test_group_overlapping_first_group_rejected(self):
        with self.assertRaises(ValueError) as cm:
            load(row(alt_quotes=[ALT], also_needs=[{"quote": "Interest income | 786"}]))
        self.assertIn("also_needs[0]", str(cm.exception))

    def test_bad_shape_rejected(self):
        for bad in (["just a string"], {"quote": self.OTHER}, [{"alt_quotes": [ALT]}]):
            with self.assertRaises(ValueError):
                load(row(also_needs=bad))


class TestEvidenceHit(unittest.TestCase):
    def setUp(self):
        self.it = item([(100, 150), (400, 430)])

    def test_overlap_with_main(self):
        self.assertTrue(evidence_hit(self.it, 90, 101))

    def test_overlap_with_alt_only(self):
        self.assertTrue(evidence_hit(self.it, 420, 900))

    def test_chunk_containing_span_and_span_containing_chunk(self):
        self.assertTrue(evidence_hit(self.it, 0, 1000))
        self.assertTrue(evidence_hit(self.it, 405, 410))

    def test_touching_boundaries_do_not_count(self):
        self.assertFalse(evidence_hit(self.it, 50, 100))   # ends where main starts
        self.assertFalse(evidence_hit(self.it, 150, 400))  # between the two spans, touching both

    def test_no_alts_behaves_like_main_only(self):
        self.assertFalse(evidence_hit(item([(100, 150)]), 420, 900))


if __name__ == "__main__":
    unittest.main()
