"""19/67 experiment: query rewriting (HyDE, multi-query, decomposition) in front of the D-008 pipeline.

    py eval/rewrite_experiment.py      # needs numpy + sentence-transformers; Ollama llama3.2 only on cache misses

Pipeline per question (recursive 500 chunks, searched inside the question's own filing):
  rewrite -> for each search (secrag.rewrite.searches_for): dense top-50 + BM25 top-50 -> hybrid RRF
          -> RRF over all the searches' lists -> top N = 20 -> cross-encoder scores against the ORIGINAL question -> top 5.
ceiling = recall@20 of the candidates (what rewriting is meant to raise); r@5 / b2.5k after reranking.
LLM rewrites are cached in eval/rewrite_cache.json (temperature 0), so re-runs are identical and need no model.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from secrag import chunking as C  # noqa: E402
from secrag.bm25 import BM25  # noqa: E402
from secrag.fusion import rrf  # noqa: E402
from secrag.golden import load_golden, load_text  # noqa: E402
from secrag.llm import OllamaLLM  # noqa: E402
from secrag.rerank import CrossEncoderScorer, rerank  # noqa: E402
from secrag.retrieval_eval import hit_at_k, hit_within_budget, summarize  # noqa: E402
from secrag.rewrite import decompose, hyde_passage, multi_queries, paraphrases, searches_for  # noqa: E402

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CANDIDATES, N, K = 50, 20, 5
STRATEGIES = ["none", "hyde", "multi-ans", "multi-q", "decompose", "all"]  # multi-ans: 10-K-voice statements
SHOW = ["aapl-003", "aapl-006", "msft-005"]


def rewrites_for(llm, items):
    out = {}
    for it in items:
        out[it.id] = {"hyde": hyde_passage(llm, it.question), "multi-ans": multi_queries(llm, it.question),
                      "multi-q": paraphrases(llm, it.question),
                      "decompose": decompose(llm, it.question)}
    return out


def plan(it, strategy, rw):
    if strategy == "all":
        s = searches_for(it.question, "hyde", hypothetical=rw["hyde"])
        s += [("a" + n, *rest) for n, *rest in searches_for(it.question, "multi", rewrites=rw["multi-ans"])[1:]]
        s += [("p" + n, *rest) for n, *rest in searches_for(it.question, "multi", rewrites=rw["multi-q"])[1:]]
        return s + searches_for(it.question, "decompose", rewrites=rw["decompose"])[1:]
    if strategy == "hyde":
        return searches_for(it.question, "hyde", hypothetical=rw["hyde"])
    if strategy.startswith("multi"):
        return searches_for(it.question, "multi", rewrites=rw[strategy])
    return searches_for(it.question, strategy, rewrites=rw.get(strategy, ()))


def main():
    items = load_golden()
    docs = {it.doc_id: load_text(it.doc_id) for it in items}
    llm = OllamaLLM(cache_path=ROOT / "eval" / "rewrite_cache.json")
    rw = rewrites_for(llm, items)
    print(f"LLM: {llm.calls} new calls this run ({llm.seconds:.0f}s); cached rewrites in eval/rewrite_cache.json")

    bi = SentenceTransformer(MODEL)
    embed = lambda texts: bi.encode(texts, normalize_embeddings=True, batch_size=64)  # noqa: E731
    scorer = CrossEncoderScorer()
    rows = {s: [] for s in STRATEGIES}
    n_searches = {s: [] for s in STRATEGIES}
    for doc_id, doc in docs.items():
        chunks = C.recursive_split(doc, 500)
        texts = [c.text for c in chunks]
        cvecs = embed(texts)
        index = BM25().fit(texts)
        for it in (i for i in items if i.doc_id == doc_id):
            for strategy in STRATEGIES:
                searches = plan(it, strategy, rw[it.id])
                n_searches[strategy].append(len(searches))
                lists = {}
                for name, dense_text, bm25_text, is_passage in searches:
                    qv = embed([dense_text if is_passage else QUERY_PREFIX + dense_text])[0]
                    dense = np.argsort(-(cvecs @ qv))[:CANDIDATES].tolist()
                    bm25 = [d for d, _ in index.search(bm25_text, CANDIDATES)]
                    lists[name] = [d for d, _, _ in rrf({"dense": dense, "bm25": bm25})]
                cands = [d for d, _, _ in rrf(lists)]
                top = [r.doc_id for r in rerank(it.question, cands[:N], texts, scorer, K)]
                rows[strategy].append({"kind": it.kind, "id": it.id, "ceil": hit_at_k(it, chunks, cands, N),
                                       "r@5": hit_at_k(it, chunks, top, K),
                                       "b2500": hit_within_budget(it, chunks, top, 2500)})

    print(f"\nTable 1: rewriting -> hybrid -> top {N} -> rerank (original question) -> top {K}; recursive 500, n=30")
    print(f"{'strategy':10s} {'searches':>8s} {'ceil@20':>7s} {'r@5':>5s} {'b2.5k':>5s} {'r@5 vs none':>11s}   recall@5 by kind")
    base = {r["id"]: r["r@5"] for r in rows["none"]}
    for s in STRATEGIES:
        rs = rows[s]
        fixed = sum(1 for r in rs if r["r@5"] and not base[r["id"]])
        broke = sum(1 for r in rs if not r["r@5"] and base[r["id"]])
        m = summarize([{k: v for k, v in r.items() if k != "id"} for r in rs])
        kinds = " ".join(f"{k}={v:.2f}" for k, v in sorted(m["by_kind"].items()))
        print(f"{s:10s} {np.mean(n_searches[s]):8.1f} {m['ceil']:7.2f} {m['r@5']:5.2f} {m['b2500']:5.2f} "
              f"{f'+{fixed} / -{broke}':>11s}   {kinds}")

    kinds = sorted({it.kind for it in items})
    split = {k: [len(rw[it.id]["decompose"]) for it in items if it.kind == k] for k in kinds}
    print("\nDecomposition: questions split into 2+ parts, by kind (only multi-hop should split)")
    print("  " + "  ".join(f"{k}={sum(n > 1 for n in v)}/{len(v)}" for k, v in split.items()))
    for m in ("multi-ans", "multi-q"):
        kept = np.mean([len(rw[i.id][m]) for i in items])
        qs = np.mean([q.rstrip().endswith("?") for i in items for q in rw[i.id][m]])
        print(f"{m}: mean distinct rewrites kept after dedupe = {kept:.1f} of 3; ending in '?' = {qs:.0%}")

    print("\nExamples")
    for it in (i for i in items if i.id in SHOW):
        print(f"\n[{it.id}] {it.question}\n  hyde: {rw[it.id]['hyde'][:220]}")
        for q in rw[it.id]["multi-ans"]:
            print(f"  mq-ans: {q[:160]}")
        for q in rw[it.id]["multi-q"]:
            print(f"  mq-q:   {q}")
        for q in rw[it.id]["decompose"]:
            print(f"  sub:  {q}")


if __name__ == "__main__":
    main()
