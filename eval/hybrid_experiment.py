"""19/65 experiment: dense vs BM25 vs hybrid (RRF) on the golden set, then D-004 revisit (1).

    py eval/hybrid_experiment.py         # needs numpy + sentence-transformers (BGE-small, cached locally)

Each question is searched only inside its own filing. Each retriever returns its top CANDIDATES chunks;
fusion runs over those two lists. Metrics: src/secrag/retrieval_eval.py (b10k = evidence in the first 10,000
characters of ranked context; b2.5k / b5k likewise). "fixed/broke vs dense" = questions the row hits at r@5 that dense misses / the reverse.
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
from secrag.retrieval_eval import hit_at_k, hit_within_budget, summarize  # noqa: E402

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CANDIDATES = 50
RETRIEVERS = {  # name -> (rrf weights, or None for a single retriever)
    "dense": None,
    "bm25": None,
    "hybrid 1:1": {"dense": 1.0, "bm25": 1.0},
    "hybrid dense x2": {"dense": 2.0, "bm25": 1.0},
    "hybrid bm25 x2": {"dense": 1.0, "bm25": 2.0},
}
CHUNKERS = {
    "fixed 500/100": lambda d: C.fixed_window(d, 500, 100),
    "sentence 500": lambda d: C.sentence_chunks(d, 500),
    "recursive 500": lambda d: C.recursive_split(d, 500),
    "recursive 1500": lambda d: C.recursive_split(d, 1500),
}


def rankings_for(items, docs, chunker, embed, qvec):
    """Per question: (item, chunks, {"dense": [...], "bm25": [...]}) with CANDIDATES ids each."""
    out = []
    for doc_id, doc in docs.items():
        chunks = chunker(doc)
        cvecs = embed([c.text for c in chunks])
        index = BM25().fit([c.text for c in chunks])
        for it in (i for i in items if i.doc_id == doc_id):
            dense = np.argsort(-(cvecs @ qvec[it.id]))[:CANDIDATES].tolist()
            bm25 = [d for d, _ in index.search(it.question, CANDIDATES)]
            out.append((it, chunks, {"dense": dense, "bm25": bm25}))
    return out


def order_for(name, ranks):
    weights = RETRIEVERS[name]
    if weights is None:
        return ranks[name]
    return [d for d, _, _ in rrf(ranks, weights=weights)]


def score(per_question, name):
    rows = []
    for it, chunks, ranks in per_question:
        order = order_for(name, ranks)
        row = {"kind": it.kind, "id": it.id}
        row.update({f"r@{k}": hit_at_k(it, chunks, order, k) for k in (1, 5, 10)})
        row.update({f"b{b}": hit_within_budget(it, chunks, order, b) for b in (2500, 5000, 10000)})
        rows.append(row)
    return rows


def main():
    items = load_golden()
    docs = {it.doc_id: load_text(it.doc_id) for it in items}
    model = SentenceTransformer(MODEL)
    embed = lambda texts: model.encode(texts, normalize_embeddings=True, batch_size=64)  # noqa: E731
    qvec = dict(zip([it.id for it in items], embed([QUERY_PREFIX + it.question for it in items])))

    print("Table 1: retrievers on recursive 500 chunks (D-004 default)")
    print(f"{'retriever':16s} {'r@1':>5s} {'r@5':>5s} {'r@10':>5s} {'b10k':>5s}  {'fixed/broke vs dense':>20s}   recall@5 by kind")
    per_q = rankings_for(items, docs, CHUNKERS["recursive 500"], embed, qvec)
    dense_hits = {r["id"]: r["r@5"] for r in score(per_q, "dense")}
    for name in RETRIEVERS:
        rows = score(per_q, name)
        fixed = sum(1 for r in rows if r["r@5"] and not dense_hits[r["id"]])
        broke = sum(1 for r in rows if not r["r@5"] and dense_hits[r["id"]])
        s = summarize([{k: v for k, v in r.items() if k != "id"} for r in rows])
        kinds = " ".join(f"{k}={v:.2f}" for k, v in sorted(s["by_kind"].items()))
        print(f"{name:16s} {s['r@1']:5.2f} {s['r@5']:5.2f} {s['r@10']:5.2f} {s['b10000']:5.2f}  {f'+{fixed} / -{broke}':>20s}   {kinds}")
    missed = [r["id"] for r in score(per_q, "hybrid 1:1") if not r["r@10"]]
    print(f"hybrid 1:1 misses at r@10: {', '.join(missed) or 'none'}")

    print("\nTable 2: D-004 revisit (1): hybrid 1:1 on each chunker")
    print(f"{'chunker':16s} {'r@1':>5s} {'r@5':>5s} {'r@10':>5s} {'b2.5k':>5s} {'b5k':>5s} {'b10k':>5s}   recall@5 by kind")
    for cname, chunker in CHUNKERS.items():
        t0 = time.time()
        pq = per_q if cname == "recursive 500" else rankings_for(items, docs, chunker, embed, qvec)
        s = summarize([{k: v for k, v in r.items() if k != "id"} for r in score(pq, "hybrid 1:1")])
        kinds = " ".join(f"{k}={v:.2f}" for k, v in sorted(s["by_kind"].items()))
        print(f"{cname:16s} {s['r@1']:5.2f} {s['r@5']:5.2f} {s['r@10']:5.2f} {s['b2500']:5.2f} {s['b5000']:5.2f} {s['b10000']:5.2f}   {kinds}   ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
