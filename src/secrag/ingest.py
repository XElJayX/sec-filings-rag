"""SEC filing HTML -> plain text that chunkers and citations can rely on.

10-K primary documents are inline-XBRL HTML: hundreds of nested <div>/<span>, hidden XBRL facts
(<ix:header> inside display:none), tables where "$" and "%" sit in their own cells. We want:

  * one paragraph / heading per block, blocks separated by a blank line ("\\n\\n")
  * a table = consecutive lines, one per row, cells joined with " | " ("Net sales | $416,161 | $391,035")
  * nothing hidden, no scripts/styles, entities decoded, whitespace normalized

The output text is THE document: chunk offsets and golden-set quotes point into it (DECISIONS.md D-001, D-002).
Stdlib only (html.parser). Tests: tests/test_ingest.py
"""
import re
from html.parser import HTMLParser

SKIP_TAGS = {"script", "style", "head", "title", "ix:header"}   # drop the tag and everything inside it
VOID_TAGS = {"br", "img", "hr", "meta", "link", "input", "col", "area", "base", "wbr"}  # never have an end tag
BLOCK_TAGS = {"p", "div", "li", "ul", "ol", "table", "h1", "h2", "h3", "h4", "h5", "h6", "section", "hr"}
CELL_TAGS = {"td", "th"}
HIDDEN_STYLE = re.compile(r"display\s*:\s*none", re.I)  # style="display:none" also hides everything inside
GLUE_RIGHT = {"$", "(", "($"}   # these cells attach to the NEXT cell:     "$", "416,161" -> "$416,161"
GLUE_LEFT = {"%", ")", "%)"}    # these cells attach to the PREVIOUS cell: "46.9", "%"    -> "46.9%"


def normalize(text):

    text = text.replace("\xa0"," ")
    text = text.replace("\u200b","")

    space_tabs = r"[ \t]+"
    text = re.sub(space_tabs," ",text)
    
    lines = text.split("\n")
    lines = [line.strip() for line in lines]
    text = "\n".join(lines)

    mult_newline=r"\n{2,}"
    text = re.sub(mult_newline,"\n\n",text)

    return text.strip()


def join_cells(cells):

    result =[]
    pending = ""
    for cell in cells:
        cell = cell.strip()
        if not cell:
            continue
        if cell in GLUE_RIGHT:
            pending+= cell
        elif cell in GLUE_LEFT and result:
                result[-1]+= cell
        else:
            result.append(pending + cell)
            pending=""
    if pending:
        result.append(pending)

    return " | ".join(result)


class FilingTextParser(HTMLParser):
    """Streams HTML; collects text pieces in self.parts. html.parser calls the three handle_* methods in
    document order. convert_charrefs=True means handle_data already gets "&#160;" / "&amp;" decoded."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []       # output pieces, joined at the end
        self.skip_depth = 0   # > 0 while inside a skipped/hidden element (count of open tags inside it)
        self.cells = None     # list of finished cell strings while inside a <tr>, else None
        self.cell = None      # list of text pieces while inside a <td>/<th>, else None

    def handle_starttag(self, tag, attrs):

        if tag in VOID_TAGS:
            if self.skip_depth == 0:
                if tag == "br":
                    self._emit("\n")
                elif tag in BLOCK_TAGS:
                    self._emit("\n\n")
            return

        if self.skip_depth > 0:
            self.skip_depth += 1
            return

        style = dict(attrs).get("style") or ""

        if tag in SKIP_TAGS or HIDDEN_STYLE.search(style):
            self.skip_depth = 1
            return

        if tag == "tr":
            self.cells = []

        elif tag in CELL_TAGS and self.cells is not None:
            self.cell = []

        elif tag in BLOCK_TAGS:
            self._emit("\n\n")
        
        

    def handle_endtag(self, tag):

        if tag in VOID_TAGS:
            return

        if self.skip_depth > 0:
            self.skip_depth -= 1
            return

        if tag in CELL_TAGS and self.cell is not None:
            cell_text = re.sub(r"\s+", " ", "".join(self.cell)).strip()
            self.cells.append(cell_text)
            self.cell = None

        elif tag == "tr" and self.cells is not None:
            row_text = join_cells(self.cells)
            self.cells = None

            if row_text:
                self.parts.append(row_text + "\n")

        elif tag in BLOCK_TAGS:
            self._emit("\n\n")

    def handle_data(self, data):
        if self.skip_depth:
            return
        self._emit(re.sub(r"\s", " ", data))  # a newline in HTML source is just a space; only tags break lines

    def _emit(self, s):
        if self.cell is not None:
            self.cell.append(s.replace("\n", " "))   # inside a cell: everything stays on the row's line
        elif self.cells is not None:
            pass                                      # whitespace between cells of a row: drop
        else:
            self.parts.append(s)


def html_to_text(html):
    parser = FilingTextParser()
    parser.feed(html)
    parser.close()
    return normalize("".join(parser.parts))
