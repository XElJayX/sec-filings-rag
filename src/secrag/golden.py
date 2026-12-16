"""Golden set: questions whose evidence is an exact quote from a filing's text.

We store the QUOTE, not character offsets, and locate it at load time. Offsets change whenever ingest.py
changes; a quote either still appears exactly once (fine) or the loader fails loudly (fix the quote).
eval/golden.jsonl, one JSON object per line:
  {"id": "aapl-001", "doc_id": "AAPL_10-K_2025-09-27", "question": "...", "answer": "...",
   "quote": "exact text copied from data/text/<doc_id>.txt", "kind": "numeric|narrative|table|multi-hop"}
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


def load_text(doc_id):
    return (TEXT_DIR / f"{doc_id}.txt").read_text(encoding="utf-8")


def locate(text, quote):
    """(start, end) of the only occurrence of quote in text. ValueError if it occurs 0 or 2+ times."""
    first = text.find(quote)
    if first == -1:
        raise ValueError("quote not found")
    if text.find(quote, first + 1) != -1:
        raise ValueError(f"quote occurs {text.count(quote)} times; make it longer")
    return first, first + len(quote)


def load_golden(path=GOLDEN):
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
                texts[row["doc_id"]] = load_text(row["doc_id"])
            start, end = locate(texts[row["doc_id"]], row["quote"])
            items.append(GoldItem(**{k: row[k] for k in REQUIRED}, start=start, end=end))
        except (ValueError, KeyError, FileNotFoundError, json.JSONDecodeError) as e:
            errors.append(f"line {n} ({row.get('id', '?') if isinstance(row, dict) else '?'}): {e}")
    if errors:
        raise ValueError("golden set has problems:\n  " + "\n  ".join(errors))
    return items
