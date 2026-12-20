"""19/66 experiment: cross-encoder reranking on top of hybrid retrieval. Re-decides D-004, revisits D-007.

    py eval/rerank_experiment.py       # needs numpy + sentence-transformers (BGE-small, MiniLM cross-encoder, cached)

Chunkers: fixed 500/100, recursive 500 (D-004), semantic 0.6 (centroid drift, BGE-small).
Stage 1 = hybrid 1:1 RRF (D-007) over dense and BM25 top-CANDIDATES each, searched inside the question's own filing.
Stage 2 = cross-encoder (ms-marco-MiniLM-L-6-v2) reranks stage 1's top N.
ceiling = stage-1 recall@N: the best recall any reranker could reach with that N.
"vs N=0" = questions this row hits at r@5 that stage 1 alone misses / the reverse.
ms/q = mean wall-clock cross-encoder time per question (CPU, batched); stage 1 not included.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from secrag import chunking as C  # noqa: E402
from secrag.bm25 import BM25  # noqa: E402
from secrag.fusion import rrf  # noqa: E402
from secrag.golden import load_golden, load_text  # noqa: E402
from secrag.rerank import CrossEncoderScorer, rerank  # noqa: E402
from secrag.retrieval_eval import hit_at_k, hit_within_budget, summarize  # noqa: E402

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CANDIDATES = 100
NS = [10, 20, 50, 100]
CHUNKERS = {  # "semantic 0.6" is added in main(): it needs the embedder
    "fixed 500/100": lambda d: C.fixed_window(d, 500, 100),
    "recursive 500": lambda d: C.recursive_split(d, 500),
}


def stage1(items, docs, chunker, embed, qvec):
    """Per question: (item, chunks, {"hybrid": [...], "dense": [...]}) best first."""
    out = []
    for doc_id, doc in docs.items():
        chunks = chunker(doc)
        cvecs = embed([c.text for c in chunks])
        index = BM25().fit([c.text for c in chunks])
        for it in (i for i in items if i.doc_id == doc_id):
            dense = np.argsort(-(cvecs @ qvec[it.id]))[:CANDIDATES].tolist()
            bm25 = [d for d, _ in index.search(it.question, CANDIDATES)]
            hybrid = [d for d, _, _ in rrf({"dense": dense, "bm25": bm25})]
            out.append((it, chunks, {"hybrid": hybrid, "dense": dense}))
    return out


def run(per_q, scorer, leg, n):
    """Rows of per-question metrics; n = 0 means no reranking. Returns (rows, ms per question)."""
    rows, secs = [], 0.0
    for it, chunks, legs in per_q:
        order = legs[leg]
        ceiling = hit_at_k(it, chunks, order, n) if n else None
        if n:
            texts = [c.text for c in chunks]
            t0 = time.perf_counter()
            top = rerank(it.question, order[:n], texts, scorer, n)
            secs += time.perf_counter() - t0
            order = [r.doc_id for r in top]
        row = {"kind": it.kind, "id": it.id, "ceil": ceiling if n else hit_at_k(it, chunks, order, 10)}
        row.update({f"r@{k}": hit_at_k(it, chunks, order, k) for k in (1, 5)})
        row["b2500"] = hit_within_budget(it, chunks, order, 2500)
        rows.append(row)
    return rows, 1000 * secs / len(per_q)


def table(per_q, scorer, leg, ns):
    print(f"{'N':>4s} {'ceiling':>7s} {'r@1':>5s} {'r@5':>5s} {'b2.5k':>5s} {'vs N=0':>8s} {'ms/q':>6s}   recall@5 by kind")
    base, _ = run(per_q, scorer, leg, 0)
    base_hit = {r["id"]: r["r@5"] for r in base}
    results = {}
    for n in [0] + ns:
        rows, ms = (base, 0.0) if n == 0 else run(per_q, scorer, leg, n)
        results[n] = rows
        fixed = sum(1 for r in rows if r["r@5"] and not base_hit[r["id"]])
        broke = sum(1 for r in rows if not r["r@5"] and base_hit[r["id"]])
        s = summarize([{k: v for k, v in r.items() if k not in ("id", "ceil")} for r in rows])
        ceil = "  (r@10)" if n == 0 else ""
        c = sum(r["ceil"] for r in rows) / len(rows)
        kinds = " ".join(f"{k}={v:.2f}" for k, v in sorted(s["by_kind"].items()))
        print(f"{n:4d} {c:7.2f} {s['r@1']:5.2f} {s['r@5']:5.2f} {s['b2500']:5.2f} {f'+{fixed}/-{broke}':>8s} {ms:6.0f}   {kinds}{ceil}")
    return results


def main():
    items = load_golden()
    docs = {it.doc_id: load_text(it.doc_id) for it in items}
    bi = SentenceTransformer(MODEL)
    embed = lambda texts: bi.encode(texts, normalize_embeddings=True, batch_size=64)  # noqa: E731
    qvec = dict(zip([it.id for it in items], embed([QUERY_PREFIX + it.question for it in items])))
    embed_list = lambda texts: [list(map(float, v)) for v in embed(texts)]  # noqa: E731
    CHUNKERS["semantic 0.6"] = lambda d: C.semantic_chunks(d, embed_list, threshold=0.6)
    scorer = CrossEncoderScorer()
    scorer([("warm up", "the model")])  # first call loads weights; keep it out of the timings

    per_chunker = {}
    for cname, chunker in CHUNKERS.items():
        lens = [len(c.text) for d in docs.values() for c in chunker(d)]
        print(f"\nTable 1 ({cname}, {len(lens)} chunks, avg {sum(lens) / len(lens):.0f} chars): hybrid 1:1 top N -> cross-encoder; N=0 is stage 1 alone")
        per_chunker[cname] = stage1(items, docs, chunker, embed, qvec)
        res = table(per_chunker[cname], scorer, "hybrid", NS)
        missed = [r["id"] for r in res[50] if not r["r@5"]]
        print(f"misses at N=50, r@5: {', '.join(missed) or 'none'}")

    print("\nTable 2 (D-007 revisit): is the BM25 leg still needed under the reranker? recursive 500, dense-only stage 1")
    table(per_chunker["recursive 500"], scorer, "dense", [50])


if __name__ == "__main__":
    main()
