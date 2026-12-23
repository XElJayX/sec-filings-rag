"""19/68 experiment: grade every pipeline built so far with real retrieval metrics, not just hit rate.

    py eval/metrics_experiment.py                 # needs numpy + sentence-transformers (BGE-small, MiniLM, cached)
    py eval/metrics_experiment.py --golden PATH   # another golden file (e.g. a dev split)

Chunker: recursive 500 (D-004). Each pipeline searches inside the question's own filing and returns its top K=5:
  bm25         BM25 alone                                    (19/65)
  dense        BGE-small alone                               (19/65)
  hybrid       1:1 RRF of the two, top 100 each (D-007)      (19/65)
  +rerank      hybrid top N=20 -> MiniLM cross-encoder (D-008, the current pipeline)   (19/66)
Metrics, all @5 (the 5 chunks the LLM will see):
  hit     the old "recall@5": any span of the first evidence group in the top 5 (success@k)
  ev-rec  evidence recall: fraction of evidence groups (also_needs) covered by the top 5
  P       precision: fraction of the 5 slots holding evidence;  P-max = best P any ranking could get
  MRR     1 / rank of the first chunk with evidence, averaged
  nDCG    graded by how many groups a chunk covers
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from secrag import chunking as C  # noqa: E402
from secrag.bm25 import BM25  # noqa: E402
from secrag.fusion import rrf  # noqa: E402
from secrag.golden import GOLDEN, load_golden, load_text  # noqa: E402
from secrag.rerank import CrossEncoderScorer, rerank  # noqa: E402
from secrag.retrieval_eval import (  # noqa: E402
    evidence_recall_at_k, gain, hit_at_k, ndcg_at_k, precision_at_k, reciprocal_rank)

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CANDIDATES, N, K = 100, 20, 5
PIPES = ["bm25", "dense", "hybrid", "+rerank"]
METRICS = ["hit", "ev-rec", "P", "MRR", "nDCG"]


def rankings(items, docs, embed, qvec, scorer):
    """Per question: (item, chunks, {pipeline: order best first})."""
    out = []
    for doc_id, doc in docs.items():
        chunks = C.recursive_split(doc, 500)
        texts = [c.text for c in chunks]
        cvecs = embed(texts)
        index = BM25().fit(texts)
        for it in (i for i in items if i.doc_id == doc_id):
            dense = np.argsort(-(cvecs @ qvec[it.id]))[:CANDIDATES].tolist()
            bm25 = [d for d, _ in index.search(it.question, CANDIDATES)]
            hybrid = [d for d, _, _ in rrf({"dense": dense, "bm25": bm25})]
            reranked = [r.doc_id for r in rerank(it.question, hybrid[:N], texts, scorer, N)]
            out.append((it, chunks, {"bm25": bm25, "dense": dense, "hybrid": hybrid, "+rerank": reranked}))
    return out


def score(it, chunks, order):
    return {"hit": hit_at_k(it, chunks, order, K), "ev-rec": evidence_recall_at_k(it, chunks, order, K),
            "P": precision_at_k(it, chunks, order, K), "MRR": reciprocal_rank(it, chunks, order, K),
            "nDCG": ndcg_at_k(it, chunks, order, K)}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=str(GOLDEN))
    items = load_golden(ap.parse_args().golden)
    docs = {it.doc_id: load_text(it.doc_id) for it in items}
    bi = SentenceTransformer(MODEL)
    embed = lambda texts: bi.encode(texts, normalize_embeddings=True, batch_size=64)  # noqa: E731
    qvec = dict(zip([it.id for it in items], embed([QUERY_PREFIX + it.question for it in items])))
    per_q = rankings(items, docs, embed, qvec, CrossEncoderScorer())
    scores = {p: [score(it, ch, orders[p]) for it, ch, orders in per_q] for p in PIPES}
    multi = [n for n, (it, _, _) in enumerate(per_q) if len(it.groups) > 1]
    pmax = mean(min(K, sum(1 for c in ch if gain(it, c))) / K for it, ch, _ in per_q)

    print(f"\nTable 1: all {len(per_q)} questions, recursive 500, top {K}.  P-max = {pmax:.2f}")
    print(f"{'pipeline':9s}" + "".join(f"{m:>8s}" for m in METRICS))
    for p in PIPES:
        print(f"{p:9s}" + "".join(f"{mean(s[m] for s in scores[p]):8.2f}" for m in METRICS))

    print(f"\nTable 2: the {len(multi)} multi-hop questions with also_needs.  hit / ev-rec per question")
    print(f"{'id':10s}" + "".join(f"{p:>13s}" for p in PIPES))
    for n in multi:
        cells = "".join(f"{scores[p][n]['hit']:>9d} {scores[p][n]['ev-rec']:3.1f}" for p in PIPES)
        print(f"{per_q[n][0].id:10s}{cells}")
    if multi:
        print(f"{'mean':10s}" + "".join(
            f"{mean(scores[p][n]['hit'] for n in multi):>8.2f} {mean(scores[p][n]['ev-rec'] for n in multi):4.2f}"
            for p in PIPES))

    print(f"\nTable 3: where does +rerank (the current pipeline) lose each question?  (lesson's diagnosis table)")
    buckets = {"no evidence in top 5": [], "evidence, not at rank 1": [], "evidence at rank 1": []}
    for (it, _, _), s in zip(per_q, scores["+rerank"]):
        key = ("no evidence in top 5" if s["MRR"] == 0 else
               "evidence at rank 1" if s["MRR"] == 1 else "evidence, not at rank 1")
        buckets[key].append(f"{it.id}({it.kind[:3]})")
    for key, ids in buckets.items():
        print(f"  {key:26s} {len(ids):2d}  {' '.join(ids)}")


if __name__ == "__main__":
    main()
