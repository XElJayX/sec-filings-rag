# sec-filings-rag

Question answering over SEC 10-K filings with cited, verifiable answers. Every design choice (chunker,
retriever, reranker, prompt) is picked by a measured experiment on a hand-written golden set, and the
number that decided it is recorded in [DECISIONS.md](DECISIONS.md).

> Status: **in progress.** Ingest and chunking are built; retrieval, generation and the eval gate are next.

## Pipeline

```mermaid
flowchart LR
    A[EDGAR 10-K HTML] --> B[ingest: HTML to text, tables as rows]
    B --> C[chunking: 5 strategies, exact offsets]
    C --> D[retrieval]
    D --> E[answer with citations]
    G[golden set: question + exact quote] --> H[eval: recall@k, ...]
    D --> H
```

## Layout

| Path | What |
|---|---|
| `src/secrag/edgar.py` | EDGAR client: latest 10-K per company, polite User-Agent + rate limit, sha256-verified lock |
| `filings.lock.json` | the exact filings (accession, URL, sha256) every golden question and result is pinned to |
| `src/secrag/ingest.py` | inline-XBRL HTML to text: hidden facts dropped, tables kept as `a \| b \| c` rows |
| `src/secrag/chunking.py` | fixed, sentence, recursive, structural (10-K Items), semantic chunkers + recall@k |
| `src/secrag/golden.py` | golden-set loader: evidence stored as quotes, located in the text at load time |
| `scripts/` | `fetch_filings.py` (download), `build_text.py` (HTML to text) |
| `eval/` | `golden.jsonl`, `find_quote.py`, experiments |
| `DECISIONS.md` / `FAILURES.md` | what was chosen and why (with numbers) / what broke and how it was found |

## Run it

```bash
cp .env.example .env              # put your name + email in SEC_USER_AGENT (EDGAR requires it)
python -m unittest discover -s tests -v
python scripts/fetch_filings.py   # the 5 10-Ks pinned in filings.lock.json, sha256-verified, into data/ (gitignored)
python scripts/build_text.py
python eval/find_quote.py --check
```

Ingest, chunking and tests are stdlib only; retrieval experiments need `pip install -r requirements.txt`.

## Results

Filled in as experiments run. See DECISIONS.md.
