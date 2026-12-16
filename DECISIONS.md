# Decisions

Each entry: the choice, the alternatives, the evidence (a number from an experiment in this repo where there
is one), and what would make us revisit it. Newest at the bottom.

## D-001 Chunks keep exact character offsets into the filing text

- **Choice:** every chunk is `(start, end, text, strategy)` with `text == doc[start:end]`; chunkers never rebuild
  text (no `" ".join(sentences)`).
- **Why:** citation verification later checks that a quoted span really is `doc[start:end]`. Rebuilt text
  shifts offsets silently, so a "verified" citation could point at the wrong characters.
- **Evidence:** invariant enforced in every chunker test (`tests/test_chunking.py`, `invariants()`).
- **Revisit if:** never; it is a correctness property.

## D-002 Stdlib HTML parser; tables as one line per row with `|` between cells

- **Choice:** `html.parser` with explicit rules (drop `ix:header`/`display:none`, `$`/`%` cells glued to their
  numbers, rows separated by `\n`, blocks by `\n\n`).
- **Alternatives:** BeautifulSoup/lxml `get_text()` (flattens tables into one cell per line, so a number loses its
  row label and year column); an HTML-to-markdown converter.
- **Evidence:** pending. Compare recall@k on `kind=table` questions once the golden set exists.
- **Revisit if:** table questions are the worst category in the chunking experiment.

## D-003 Golden-set evidence stored as exact quotes, not offsets

- **Choice:** `golden.jsonl` stores the quote; `golden.load_golden()` finds it (must occur exactly once).
- **Why:** offsets go stale every time ingest changes; quotes survive, and break loudly when they don't.
- **Evidence:** loader rejects missing / duplicated / non-unique quotes.

## D-004 Chunking strategy

- **Choice:** pending (experiment: recall@1/5/10 + average chunk tokens per strategy on the golden set).
