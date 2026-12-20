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

- **Update 2026-12-20 (19/66, re-decided under the reranker, decision kept):** hybrid 1:1 -> MiniLM cross-encoder
  (`py eval/rerank_experiment.py`, still n=30). Semantic chunking (centroid drift, threshold 0.6) is included for
  the first time; it was implemented in 19/64 but missing from the original table.

  | chunker + rerank | chunks | avg chars | r@1 N=20 | r@5 N=20 | b2.5k N=20 | r@5 N=50 | ms/q N=20 | stage-1 r@5 table |
  |---|---|---|---|---|---|---|---|---|
  | fixed 500/100 | 4785 | 500 | 0.43 | 0.67 | 0.67 | 0.70 | 50 | 0.50 |
  | **recursive 500** | 4824 | 395 | 0.33 | 0.67 | **0.70** | 0.67 | **49** | 0.50 |
  | semantic 0.6 | 3253 | 587 | 0.37 | 0.67 | 0.57 | 0.70 | 138 | **0.80** |

  - All three tie on r@5 (within 1 question). Recursive 500 is kept: best b2.5k, no overlap (fixed 500/100 repeats
    ~20% of every prompt budget), splits at paragraph/sentence boundaries, and it is the incumbent on a tie.
    Counter-evidence: fixed has r@1 0.43 vs 0.33 (3 questions, inside the noise).
  - Semantic glues whole tables into one chunk (median 272 chars but p90 1,452, capped at 1,500): the header stays
    with the rows, so stage-1 table recall is the best seen (0.80), but those chunks spend the prompt budget
    (b2.5k 0.57) and cost ~3x reranker time. Threshold 0.75 gives 158-char fragments and is worse (r@5 0.53).
    Rejected; its table result is evidence for revisit (3): table-aware chunking that keeps the header row.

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
- **Update 2026-12-20 (19/66, reranker revisit checked, BM25 leg kept):** reranking dense top-50 alone gives
  r@5 0.63 / b2.5k 0.67 vs hybrid top-50 reranked 0.67 / 0.70 (recursive 500, `eval/rerank_experiment.py`
  Table 2). One question apart, so "redundant" is not shown either way at n=30; the BM25 leg costs milliseconds
  per query, so it stays.

## D-008 Cross-encoder reranker: MiniLM over hybrid top 20, keep top 5

- **Choice:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (`secrag.rerank`) rescores hybrid 1:1's top **N = 20** chunks
  (D-007) jointly with the question and keeps the top **K = 5** for the LLM. Scoring is one batched call per query.
- **Alternatives:**
  - no reranker: r@5 0.57, the lowest row;
  - N = 10: the same r@5 today, but the ceiling stays at 0.73, so any better reranker would be capped, and it
    breaks the N >= 3K rule;
  - N = 50 / 100: higher ceiling (0.87 / 0.97) but no r@5 gain with this model, for 2.6x / 4.9x the latency.
- **Evidence:** `py eval/rerank_experiment.py`, Table 1, recursive 500, 30 golden questions, per filing, CPU
  (2026-12-20).

  | N | ceiling (stage-1 r@N) | r@1 | r@5 | b2.5k | vs N=0 | ms/q |
  |---|---|---|---|---|---|---|
  | 0 (no rerank) | 0.73 (r@10) | 0.30 | 0.57 | 0.60 | - | 0 |
  | 10 | 0.73 | 0.33 | 0.67 | 0.70 | +3 / -0 | 26 |
  | **20** | 0.83 | 0.33 | **0.67** | 0.70 | **+4 / -1** | **49** |
  | 50 | 0.87 | 0.33 | 0.67 | 0.70 | +4 / -1 | 129 |
  | 100 | 0.97 | 0.33 | 0.67 | 0.70 | +4 / -1 | 238 |

  - The lift is small and not yet significant: +4 / -1 on 30 questions (sign test p = 0.38). Kept because it
    never lowered a metric and costs 49 ms next to a 1-2 s LLM call.
  - The bottleneck moved from retrieval to the reranker: at N = 100 the evidence is in the candidates for 29 of 30
    questions, but only 20 reach the top 5, and r@5 is flat from N = 10 to 100.
  - Likely cause: domain mismatch. MS MARCO is web search queries over prose passages; our misses are mostly
    pipe-delimited table rows. Narrative and numeric r@5 improved, table stayed at 0.50.
- **Revisit if:** (1) a finance-tuned reranker, run alongside a stronger general one (e.g. `bge-reranker-base`) as a
  control on the same top-N candidates, lifts table r@5 by >= 3 questions: switch models and re-sweep N (likely up,
  since the ceiling at 50 is 0.87); (2) the grown golden set (dev split) shows whether the N = 20 vs no-rerank gap
  is real (p < 0.05); (3) a latency budget below ~50 ms per query for reranking -> N = 10.

## Golden set: grow before trusting small differences (plan, 2026-12-19)

- n = 30 detects large effects (structural chunking: ~26 questions) and bugs, not 1-3 question gaps: the 95%
  interval at p = 0.5 is about +/- 0.18, one multi-hop question is 0.20 of its kind, and a true 10-point paired gap
  with ~20% disagreement needs ~155 questions for 80% power.
- Plan before 19/08: grow to ~150, stratified (>= 30 table, >= 30 multi-hop), spread across filings; LLM-drafted
  candidates allowed but every quote passes `eval/find_quote.py --check` and every question is paraphrased by hand
  (copied wording would favour BM25). Split once into ~100 dev / ~50 locked test; README numbers come from test.
- Until then, ties within 3 questions keep the current or simpler option and are logged as "tied at n=30".

