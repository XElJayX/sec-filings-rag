# Golden set

`golden.jsonl`: one JSON object per line.

```json
{"id": "aapl-001", "doc_id": "AAPL_10-K_2025-09-27", "question": "How much did total net sales change in fiscal 2025?", "answer": "...", "quote": "exact text copied from data/text/AAPL_10-K_2025-09-27.txt", "kind": "numeric"}
```

- `quote`: the shortest passage that proves the answer, copied from the generated `.txt` (not from the
  browser or PDF: whitespace and table formatting differ). It must occur exactly once in that file.
- `kind`: `numeric` (a number in prose), `table` (a number only found in a table row), `narrative`
  (a reason or description), `multi-hop` (needs two passages; use the more important one as the quote for now).
- Write the question the way an analyst would ask it, **without** copying the quote's wording.

Check with `python eval/find_quote.py AAPL "some text"` while writing, and `python eval/find_quote.py --check`
for the whole file.
