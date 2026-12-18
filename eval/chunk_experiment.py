"""D-004 experiment: which chunker retrieves the golden evidence best?

    py eval/chunk_experiment.py          # needs numpy + sentence-transformers (BGE-small, cached locally)

Each question is searched only inside its own filing (dense retrieval, BGE-small, cosine).
Reports recall@1/5/10, recall within a 2,500 and 10,000 character context budget, average chunk size,
and recall@5 per question kind. Metrics: src/secrag/retrieval_eval.py.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from secrag import chunking as C  # noqa: E402
from secrag.golden import load_golden, load_text  # noqa: E402
from secrag.retrieval_eval import hit_at_k, hit_within_budget, summarize  # noqa: E402

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # BGE's query instruction
BUDGETS = (2500, 10000)
STRATEGIES = {
    "fixed 500/100": lambda d: C.fixed_window(d, 500, 100),
    "sentence 500": lambda d: C.sentence_chunks(d, 500),
    "recursive 500": lambda d: C.recursive_split(d, 500),
    "recursive 1500": lambda d: C.recursive_split(d, 1500),
    "structural (Items)": lambda d: C.structural_chunks(d, heading=C.TENK_HEADING),
}


def main():
    items = load_golden()
    docs = {it.doc_id: load_text(it.doc_id) for it in items}
    model = SentenceTransformer(MODEL)
    embed = lambda texts: model.encode(texts, normalize_embeddings=True, batch_size=64)  # noqa: E731
    qvec = dict(zip([it.id for it in items], embed([QUERY_PREFIX + it.question for it in items])))

    print(f"{'strategy':20s} {'chunks':>6s} {'avg chars':>9s} {'r@1':>5s} {'r@5':>5s} {'r@10':>5s} "
          f"{'b2.5k':>5s} {'b10k':>5s}   recall@5 by kind")
    for name, chunker in STRATEGIES.items():
        t0, rows, sizes = time.time(), [], []
        for doc_id, doc in docs.items():
            chunks = chunker(doc)
            sizes += [c.end - c.start for c in chunks]
            cvecs = embed([c.text for c in chunks])
            for it in (i for i in items if i.doc_id == doc_id):
                order = np.argsort(-(cvecs @ qvec[it.id])).tolist()
                row = {"kind": it.kind}
                row.update({f"r@{k}": hit_at_k(it, chunks, order, k) for k in (1, 5, 10)})
                row.update({f"b{b}": hit_within_budget(it, chunks, order, b) for b in BUDGETS})
                rows.append(row)
        s = summarize(rows)
        kinds = " ".join(f"{k}={v:.2f}" for k, v in sorted(s["by_kind"].items()))
        print(f"{name:20s} {len(sizes):6d} {sum(sizes) / len(sizes):9.0f} {s['r@1']:5.2f} {s['r@5']:5.2f} "
              f"{s['r@10']:5.2f} {s['b2500']:5.2f} {s['b10000']:5.2f}   {kinds}   ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
