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
- **Evidence:** D-004 experiment (2026-12-17): table questions are the weakest kind at 500 chars (r@5 0.20-0.30 vs
  numeric 0.60-0.80). Parser not yet compared against an alternative; see D-004 revisit (3) for the planned fix.
- **Revisit if:** table questions are the worst category in the chunking experiment.

## D-003 Golden-set evidence stored as exact quotes, not offsets

- **Choice:** `golden.jsonl` stores the quote; `golden.load_golden()` finds it (must occur exactly once).
- **Why:** offsets go stale every time ingest changes; quotes survive, and break loudly when they don't.
- **Evidence:** loader rejects missing / duplicated / non-unique quotes.

## D-004 Chunking strategy: recursive split, 500-character target

- **Choice:** `recursive_split(doc, 500)` is the default chunker. The 10-K Item heading (`TENK_HEADING`) is kept
  as section metadata for citations, not used as the retrieval unit.
- **Alternatives:** fixed 500/100 windows, sentence packing (500), recursive 1500, structural (one chunk per Item).
- **Evidence:** `py eval/chunk_experiment.py`, 30 golden questions, dense BGE-small, each question searched only
  inside its own filing (2026-12-17). `b2.5k`/`b10k` = evidence lands in the first 2,500 / 10,000 characters of
  ranked context (the last chunk is cut to fit), which is what a prompt can actually hold.

  | strategy | chunks | avg chars | r@1 | r@5 | r@10 | b2.5k | b10k | r@5 table | r@5 multi-hop |
  |---|---|---|---|---|---|---|---|---|---|
  | fixed 500/100 | 4785 | 500 | 0.30 | 0.53 | 0.63 | 0.53 | 0.70 | 0.30 | 0.40 |
  | sentence 500 | 4683 | 407 | 0.23 | 0.50 | 0.63 | 0.53 | 0.67 | 0.20 | 0.20 |
  | **recursive 500** | 4824 | 395 | 0.27 | 0.50 | **0.70** | 0.50 | **0.80** | 0.30 | 0.40 |
  | recursive 1500 | 1562 | 1223 | 0.27 | 0.53 | 0.63 | 0.40 | 0.60 | 0.50 | 0.20 |
  | structural (Items) | 119 | 16078 | 0.53 | 1.00 | 1.00 | 0.13 | 0.40 | 1.00 | 1.00 |

  - Structural's recall@5 of 1.00 is an artifact: 5 of ~24 chunks cover ~20% of the filing. Within a 2,500-char
    budget it is the worst (0.13); BGE only embeds the first 512 tokens of a 16K-char chunk. Rejected.
  - The four small-chunk strategies are tied on r@5: one question = 0.033, and the 95% Wilson interval for 16/30
    is about [0.36, 0.70]. The tie is broken on b10k (0.80) and r@10 (0.70), the budget a prompt will use, and
    because recursive cuts at paragraph/line breaks first (fixed windows cut table rows and numbers mid-way).
  - recursive 1500 is best on table questions (0.50, n=10) but drops narrative to 0.40 and b10k to 0.60; tables
    need a table-specific fix rather than bigger chunks everywhere.
- **Revisit if:** (1) with BM25 hybrid retrieval (19/65) another chunker beats recursive 500 by >= 3 questions on
  the same golden set; (2) the golden set reaches 150+ questions and the intervals separate; (3) table recall@5
  is still < 0.5 after hybrid retrieval -> table-aware chunking that repeats the column-header row in every
  table chunk (this is also D-002's revisit trigger: table questions are the worst category here).

## D-005 Golden-set evidence supports alternative quote locations

- **Choice:** `golden.jsonl` supports an optional `alt_quotes` field containing equivalent evidence from
  other locations in the same filing. `load_golden()` resolves each quote into character offsets, and
  `evidence_hit()` counts a retrieved chunk as relevant if it overlaps any of the item's evidence spans
  in the correct document (OR semantics).
- **Why:** 10-Ks repeat financial facts across MD&A, consolidated financial statements and segment notes.
  A retriever that finds the correct fact at a different location should not be penalized.
- **Alternatives:** replace questions whose facts appear multiple times (rejected because this biases
  the benchmark toward unique facts); store alternative character offsets directly (rejected because
  offsets become stale when ingestion changes).
- **Evidence:** the initial golden-set audit identified 6 of 30 questions (20%) with equivalent evidence
  at multiple locations. Added 7 alternative quotes across 5 questions, increasing the annotated evidence
  count from 30 to 37 without changing the number of questions. The remaining question (`nvda-004`)
  contains repeated identical passages that cannot be cleanly represented under the current uniqueness
  constraint. Recall@k impact pending experiment.
- **Validation:** each alternative quote must be a non-empty string, occur exactly once in the filing,
  and not overlap the primary quote or another alternative quote. Existing entries without `alt_quotes`
  remain backward compatible.
- **Limitation:** any character overlap counts as a retrieval hit; this does not guarantee that the
  retrieved chunk contains sufficient evidence to answer the question. Multi-hop questions still
  measure retrieval of one evidence component rather than all required components.
- **Revisit if:** identical repeated passages become common enough to justify explicit multi-occurrence
  evidence support. At milestone 19/68, introduce required evidence groups and all-evidence Recall@k
  for multi-hop questions (AND across required evidence groups, OR within each group). Compare metrics
  before and after the change to distinguish evaluation corrections from retrieval improvements.

## D-006 Filings are pinned in a committed lock file, not "latest 10-K"

- **Choice:** `filings.lock.json` records accession, URL and sha256 for each filing. `fetch_filings.py`
  downloads exactly those and refuses bytes whose hash differs; `--update` re-pins to the latest 10-Ks on purpose.
- **Why:** golden quotes and every number here are measured on specific filings. KO, TSLA and NVDA file new
  10-Ks in Feb-Mar 2027, so "latest" would silently change the corpus for anyone who clones the repo.
- **Evidence:** `tests/test_filings.py` (hash mismatch is an error, a bad download is never written, every golden
  `doc_id` is in the lock).
- **Revisit if:** we deliberately move to newer filings: run `--update`, rewrite the affected golden questions,
  re-run every experiment.
