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

- **Update 2026-12-19 (19/65, revisit (1) fired, decision kept):** with hybrid 1:1 retrieval
  (`py eval/hybrid_experiment.py`, Table 2), recursive 1500 beat recursive 500 on r@5 by 5 questions (0.73 vs 0.57)
  and fixed 500/100 by 3 (0.67). But r@k compares unequal context: 5 x 1500 chars = 7,500 vs 2,500. At equal
  budget: b2.5k fixed 0.67 / recursive 500 0.57 / recursive 1500 **0.47**; b5k 0.77 / 0.70 / 0.70; b10k all 0.80.
  Recursive 1500 is rejected (worst at equal budget). Fixed vs recursive 500 is a 3-question gap on n=30, inside the
  noise (a true 10-point gap needs ~155 questions to detect). **Kept recursive 500 as the default; re-decide under
  the cross-encoder reranker (19/66) on the grown golden set.** Revisit (1) is corrected to compare chunkers at
  equal character budget, never at equal k.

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

## D-007 Hybrid retrieval: BM25 + dense fused with weighted RRF, k = 60, weights 1:1

- **Choice:** each query runs dense (BGE-small cosine) and BM25 (`secrag.bm25`, inverted index, k1 = 1.2,
  b = 0.75) over the same chunks, takes the top 50 from each, and fuses with `secrag.fusion.rrf` (k = 60, equal
  weights). The fused list keeps each chunk's rank per retriever (provenance) for the reranker and debugging.
- **Alternatives:** dense only; BM25 only; RRF with dense x2 or BM25 x2; score interpolation
  `alpha * bm25 + (1 - alpha) * cosine` (rejected without testing: BM25 scores are unbounded and corpus-dependent,
  so alpha would need re-tuning on every re-index; ranks are comparable across retrievers).
- **Evidence:** `py eval/hybrid_experiment.py`, recursive 500 chunks, 30 golden questions, per filing (2026-12-19).

  | retriever | r@1 | r@5 | r@10 | b10k | r@5 fixed / broke vs dense | r@5 table |
  |---|---|---|---|---|---|---|
  | dense | 0.27 | 0.50 | 0.70 | 0.80 | - | 0.30 |
  | bm25 | 0.13 | 0.50 | 0.63 | 0.77 | +4 / -4 | 0.30 |
  | **hybrid 1:1** | 0.30 | **0.57** | 0.70 | 0.80 | **+4 / -2** | **0.50** |
  | hybrid dense x2 | 0.37 | 0.57 | 0.67 | 0.80 | +4 / -2 | 0.50 |
  | hybrid bm25 x2 | 0.27 | 0.57 | 0.67 | 0.70 | +4 / -2 | 0.50 |

  - BM25 alone ties dense but on different questions (+4 / -4), the condition under which fusion helps. (In
    earlier labs, where BM25 was clearly weaker than dense, equal-vote RRF lost to dense.)
  - Table questions improve only in the fused list (0.30 -> 0.50); neither retriever alone ranks the row top-5.
  - +4 / -2 is NOT significant: 6 discordant questions, two-sided sign test p = 0.69. Hybrid is kept because it
    never did worse on any metric here and fixes the category we care most about, not because it is proven better.
  - Weights don't separate on r@5; BM25 x2 costs b10k (0.70). Equal weights until evidence says otherwise.
  - Still missed at r@10 by hybrid 1:1: 9 questions, 6 of them table rows (ko-002, ko-004, ko-005, msft-002,
    msft-005, nvda-005).
- **Revisit if:** the grown golden set (dev split) shows a paired difference between hybrid and dense, or between
  weightings, with p < 0.05; or the reranker (19/66) makes the BM25 leg redundant (rerank over dense top-50 alone
  matches hybrid); or table recall@10 stays below 0.6 -> table-aware chunking (column-header row repeated in every
  table chunk).

## Golden set: grow before trusting small differences (plan, 2026-12-19)

- n = 30 detects large effects (structural chunking: ~26 questions) and bugs, not 1-3 question gaps: the 95%
  interval at p = 0.5 is about +/- 0.18, one multi-hop question is 0.20 of its kind, and a true 10-point paired gap
  with ~20% disagreement needs ~155 questions for 80% power.
- Plan before 19/08: grow to ~150, stratified (>= 30 table, >= 30 multi-hop), spread across filings; LLM-drafted
  candidates allowed but every quote passes `eval/find_quote.py --check` and every question is paraphrased by hand
  (copied wording would favour BM25). Split once into ~100 dev / ~50 locked test; README numbers come from test.
- Until then, ties within 3 questions keep the current or simpler option and are logged as "tied at n=30".

