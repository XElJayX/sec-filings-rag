"""Helper for writing the golden set: is this quote in the filing exactly once, and which Item is it in?

    python eval/find_quote.py AAPL "Total net sales increased"
    python eval/find_quote.py --check            # validate every line of eval/golden.jsonl
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from secrag.chunking import TENK_HEADING  # noqa: E402
from secrag.golden import TEXT_DIR, load_golden, load_text  # noqa: E402

ITEM_HEADING = re.compile(TENK_HEADING, re.MULTILINE)


def section_of(text, pos):
    last = None
    for m in ITEM_HEADING.finditer(text):
        if m.start() > pos:
            break
        last = m.group(0)
    return (last or "(before the first Item heading)")[:70]


def main(argv):
    if argv == ["--check"]:
        items = load_golden()
        kinds = {}
        for it in items:
            kinds[it.kind] = kinds.get(it.kind, 0) + 1
        docs = sorted({it.doc_id for it in items})
        with_alts = sum(1 for it in items if it.alt_spans)
        print(f"{with_alts} questions have alt_quotes ({sum(len(it.alt_spans) for it in items)} alt spans)")
        multi = [it for it in items if it.kind == "multi-hop"]
        lacking = [it.id for it in multi if len(it.groups) < 2]
        print(f"{len(multi) - len(lacking)}/{len(multi)} multi-hop questions list their other fact(s) in also_needs"
              + (f"; missing: {', '.join(lacking)}" if lacking else ""))
        print(f"OK: {len(items)} questions, every quote found exactly once. kinds={kinds} docs={docs}")
        return
    if len(argv) != 2:
        raise SystemExit(__doc__)
    ticker, quote = argv
    paths = sorted(TEXT_DIR.glob(f"{ticker.upper()}_*.txt"))
    if not paths:
        raise SystemExit(f"no data/text/{ticker.upper()}_*.txt; run scripts/fetch_filings.py and scripts/build_text.py")
    doc_id = paths[-1].stem
    text = load_text(doc_id)
    hits = [m.start() for m in re.finditer(re.escape(quote), text)]
    print(f"doc_id: {doc_id}   occurrences: {len(hits)}")
    for pos in hits[:10]:
        ctx = text[max(0, pos - 80):pos + len(quote) + 80].replace("\n", " / ")
        print(f"\n  [{pos}:{pos + len(quote)}]  {section_of(text, pos)}\n  ...{ctx}...")
    if not hits:
        loose = [m.start() for m in re.finditer(re.escape(quote), text, re.IGNORECASE)]
        print(f"  not found exactly. case-insensitive hits: {len(loose)}. Copy the quote from the .txt, not the HTML/PDF.")
    elif len(hits) > 1:
        print("\n  -> occurs more than once: extend the quote until it is unique.")


if __name__ == "__main__":
    main(sys.argv[1:])
