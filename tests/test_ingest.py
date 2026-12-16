# Self-checks for src/secrag/ingest.py.  Run: py -m unittest discover -s tests -v
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from secrag.ingest import html_to_text, join_cells, normalize  # noqa: E402

FILING = """<html><head><title>aapl-20250927</title><style>p {color: red}</style></head>
<body>
<div style="display:none"><ix:header><ix:hidden>dei:DocumentType<br>10-K HIDDEN_FACT</ix:hidden></ix:header></div>
<div style="DISPLAY: None;">HIDDEN_DIV</div>
<div><span style="font-weight:700">Item&#160;7.&nbsp;&nbsp; Management&#8217;s Discussion and Analysis</span></div>
<p>Total net sales  increased 2%
   during 2025.<br>Services grew.</p>
<table>
  <tr><td><span>Net sales</span></td><td>$</td><td>416,161</td><td></td><td>$</td><td>391,035</td></tr>
  <tr><td>Gross margin</td><td>46.9</td><td>%</td><td>(</td><td>1.2</td><td>)</td></tr>
  <tr><td>&#160;</td><td></td></tr>
</table>
<script>var x = "SCRIPT_TEXT";</script>
<div><p>Item 1A. Risk Factors</p><img src="a.png"><p>Supply   chain risk.</p></div>
</body></html>"""


class TestNormalize(unittest.TestCase):
    def test_nbsp_and_runs_of_spaces(self):
        self.assertEqual(normalize("a\xa0\xa0b   c\t d"), "a b c d")

    def test_lines_are_stripped(self):
        self.assertEqual(normalize("  a  \n  b "), "a\nb")

    def test_blank_lines_collapse_to_one(self):
        self.assertEqual(normalize("a\n\n\n\n  \nb"), "a\n\nb")

    def test_no_leading_or_trailing_blank(self):
        self.assertEqual(normalize("\n\n a \n\n"), "a")


class TestJoinCells(unittest.TestCase):
    def test_empty_cells_dropped(self):
        self.assertEqual(join_cells(["Net sales", "", "  ", "10"]), "Net sales | 10")

    def test_dollar_glues_right(self):
        self.assertEqual(join_cells(["Net sales", "$", "416,161", "$", "391,035"]),
                         "Net sales | $416,161 | $391,035")

    def test_percent_and_paren_glue_left(self):
        self.assertEqual(join_cells(["Gross margin", "46.9", "%", "(", "1.2", ")"]),
                         "Gross margin | 46.9% | (1.2)")

    def test_all_empty_row(self):
        self.assertEqual(join_cells(["", " "]), "")


class TestHtmlToText(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = html_to_text(FILING)
        cls.lines = cls.text.split("\n")

    def test_hidden_script_style_head_are_gone(self):
        for junk in ("HIDDEN_FACT", "HIDDEN_DIV", "SCRIPT_TEXT", "color: red", "aapl-20250927"):
            self.assertNotIn(junk, self.text)

    def test_entities_decoded_and_heading_on_its_own_line(self):
        self.assertIn("Item 7. Management’s Discussion and Analysis", self.lines)

    def test_paragraph_whitespace_collapsed_and_br_breaks(self):
        self.assertIn("Total net sales increased 2% during 2025.", self.lines)
        self.assertIn("Services grew.", self.lines)

    def test_table_rows_become_lines(self):
        self.assertIn("Net sales | $416,161 | $391,035", self.lines)
        self.assertIn("Gross margin | 46.9% | (1.2)", self.lines)

    def test_table_is_one_block(self):
        # rows are separated by ONE newline, blocks by a blank line, so recursive_split's "\n\n" keeps a table whole
        self.assertIn("Net sales | $416,161 | $391,035\nGross margin | 46.9% | (1.2)", self.text)
        self.assertIn("Services grew.\n\nNet sales", self.text)

    def test_br_is_a_single_line_break(self):
        self.assertIn("during 2025.\nServices grew.", self.text)

    def test_blocks_separate_and_void_tags_safe(self):
        self.assertIn("Item 1A. Risk Factors", self.lines)
        self.assertIn("Supply chain risk.", self.lines)

    def test_item_regex_finds_both_headings(self):
        import re
        heads = re.findall(r"^Item \d+[A-C]?\..*$", self.text, re.MULTILINE)
        self.assertEqual(len(heads), 2)

    def test_output_is_normalized(self):
        self.assertEqual(self.text, normalize(self.text))
        self.assertNotIn("\xa0", self.text)


if __name__ == "__main__":
    unittest.main()
