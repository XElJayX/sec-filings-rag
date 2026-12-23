"""Golden set: questions whose evidence is an exact quote from a filing's text.

We store the QUOTE, not character offsets, and locate it at load time. Offsets change whenever ingest.py
changes; a quote either still appears exactly once (fine) or the loader fails loudly (fix the quote).
eval/golden.jsonl, one JSON object per line:
  {"id": "aapl-001", "doc_id": "AAPL_10-K_2025-09-27", "question": "...", "answer": "...",
   "quote": "exact text copied from data/text/<doc_id>.txt", "kind": "numeric|narrative|table|multi-hop",
   "alt_quotes": ["optional: the same fact elsewhere in the filing", "..."]}

alt_quotes (DECISIONS D-005): 10-Ks repeat key numbers (MD&A prose, the income statement, segment notes).
If a retriever returns another place that states the same fact, that is a correct retrieval, not a miss.

also_needs (19/68): a question that needs TWO facts (multi-hop) lists the second (third, ...) here, each
with its own optional alt_quotes:
  "also_needs": [{"quote": "the other fact", "alt_quotes": ["the same other fact elsewhere"]}]
Each entry is one EVIDENCE GROUP. A group is found if ANY of its spans is retrieved (OR inside a group);
the question is fully answerable only if EVERY group is found (AND across groups).
"""
import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEXT_DIR = ROOT / "data" / "text"
GOLDEN = ROOT / "eval" / "golden.jsonl"
REQUIRED = ("id", "doc_id", "question", "answer", "quote", "kind")


@dataclass(frozen=True)
class GoldItem:
    id: str
    doc_id: str
    question: str
    answer: str
    quote: str
    kind: str
    start: int
    end: int
    alt_spans: tuple = ()  # ((start, end), ...) of each alt quote, in the order given
    extra_groups: tuple = ()  # one tuple of spans per also_needs entry (its quote first, then its alts)

    @property
    def spans(self):
        """Every acceptable span for the FIRST evidence group: the main quote, then its alt quotes."""
        return ((self.start, self.end),) + tuple(self.alt_spans)

    @property
    def groups(self):
        """Every evidence group the question needs: (self.spans, *extra_groups). Length 1 unless multi-hop."""
        return (self.spans,) + tuple(self.extra_groups)


def load_text(doc_id, text_dir=TEXT_DIR):
    return (Path(text_dir) / f"{doc_id}.txt").read_text(encoding="utf-8")


def locate(text, quote):
    """(start, end) of the only occurrence of quote in text. ValueError if it occurs 0 or 2+ times."""
    first = text.find(quote)
    if first == -1:
        raise ValueError("quote not found")
    if text.find(quote, first + 1) != -1:
        raise ValueError(f"quote occurs {text.count(quote)} times; make it longer")
    return first, first + len(quote)


def locate_alts(text, alt_quotes, main_span):
    """TODO 1 (yours): spans for the optional alt_quotes field, as a tuple of (start, end).

    - alt_quotes is None (field absent) -> ().
    - It must be a list of non-empty strings. Anything else -> ValueError("alt_quotes must be a list of
      non-empty strings"). Careful: a plain string is iterable, so "abc" must be rejected, not looped over.
    - Locate each one with locate(). Prefix the error with its index so the author can find it:
      ValueError("alt_quotes[1]: quote occurs 3 times; make it longer").
    - An alt span that overlaps the main quote's span, or an earlier alt span, is a mistake (it is the
      same evidence twice): ValueError("alt_quotes[i] overlaps ...").
      Overlap of half-open spans [a, b) and [c, d): a < d and c < b.
    """
    spans = []
    seen = [main_span]
    if alt_quotes is None:
        return ()

    if not isinstance(alt_quotes,list) or not all(isinstance(var,str) and var for var in alt_quotes):
        raise ValueError("alt_quotes must be a list of non-empty strings")
    
    for i, quote in enumerate(alt_quotes):
        try:
            start, end = locate(text,quote)
        except ValueError as e:
            raise ValueError(f"alt_quotes[{i}]: {e}") from e
        for span in seen:
            if start < span[1] and span[0] < end:
                raise ValueError(f"alt_quotes[{i}] overlaps") 
        seen.append((start,end))
        spans.append((start,end))

    return tuple(spans)


def evidence_hit(item, start, end):
    """TODO 2 (yours): True if the retrieved chunk text[start:end] overlaps ANY of item.spans.

    This is the hit test recall@k will use. Half-open spans: a chunk that ends exactly where the quote
    begins does not overlap it.
    """
    return any(start < span[1] and span[0] < end for span in item.spans)



def locate_also_needs(text, also_needs, first_group):
    """Spans for the optional also_needs field: a tuple with one tuple of spans per entry."""
    if also_needs is None:
        return ()
    if not isinstance(also_needs, list) or not all(isinstance(g, dict) and g.get("quote") for g in also_needs):
        raise ValueError('also_needs must be a list of {"quote": ..., "alt_quotes": [...]} objects')
    groups, taken = [], list(first_group)
    for i, g in enumerate(also_needs):
        try:
            main = locate(text, g["quote"])
            group = (main,) + locate_alts(text, g.get("alt_quotes"), main)
        except ValueError as e:
            raise ValueError(f"also_needs[{i}]: {e}") from e
        for a, b in group:
            if any(a < d and c < b for c, d in taken):
                raise ValueError(f"also_needs[{i}] overlaps evidence already listed for this question")
        taken.extend(group)
        groups.append(group)
    return tuple(groups)


def load_golden(path=GOLDEN, text_dir=TEXT_DIR):
    items, errors, texts, seen = [], [], {}, set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = {}
        try:
            row = json.loads(line)
            missing = [k for k in REQUIRED if not row.get(k)]
            if missing:
                raise ValueError(f"missing {missing}")
            if row["id"] in seen:
                raise ValueError("duplicate id")
            seen.add(row["id"])
            if row["doc_id"] not in texts:
                texts[row["doc_id"]] = load_text(row["doc_id"], text_dir)
            start, end = locate(texts[row["doc_id"]], row["quote"])
            alts = locate_alts(texts[row["doc_id"]], row.get("alt_quotes"), (start, end))
            extra = locate_also_needs(texts[row["doc_id"]], row.get("also_needs"), ((start, end),) + alts)
            items.append(GoldItem(**{k: row[k] for k in REQUIRED}, start=start, end=end, alt_spans=alts,
                                  extra_groups=extra))
        except (ValueError, KeyError, FileNotFoundError, json.JSONDecodeError) as e:
            errors.append(f"line {n} ({row.get('id', '?') if isinstance(row, dict) else '?'}): {e}")
    if errors:
        raise ValueError("golden set has problems:\n  " + "\n  ".join(errors))
    return items
