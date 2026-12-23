"""Retrieval metrics for the golden set (stdlib only, so the unit tests run without numpy).

`chunks` are secrag.chunking.Chunk objects (start, end, text, strategy) from ONE filing.
`order` is a list of chunk indices, best first (the retriever's ranking).
A chunk "hits" a gold item when golden.evidence_hit(item, start, end) is True (any overlap with the quote
or one of its alt_quotes).
"""
from secrag.golden import evidence_hit
import math



def hit_at_k(item, chunks, order, k):
    """TODO 1 (yours): 1 if any of the first k ranked chunks hits the item, else 0.

    k larger than len(order) just means "all of them". k <= 0 -> 0.
    """
    if k<=0:
        return 0 

    indices = order[:k]
    for i in indices:
        if evidence_hit(item,chunks[i].start,chunks[i].end):
            return 1

    return 0


    


def hit_within_budget(item, chunks, order, budget):
    """TODO 2 (yours): 1 if the evidence lands in the first `budget` CHARACTERS of retrieved context, else 0.

    This is what the LLM actually gets: you can't paste a 237K-character chunk into a prompt. Walk the
    ranking, best first, keeping a count of characters left. Each chunk contributes the span
    [chunk.start, min(chunk.end, chunk.start + left)): a chunk bigger than what's left gets CUT, not skipped.
    Stop when nothing is left. Hit = evidence_hit on any contributed span.
    budget <= 0 -> 0.
    """
    if budget<=0:
        return 0
    budget_left = budget

    for i in order:
        
        # start, end = chunk.start, chunk.end
        if budget_left <=0:
            break
        chunk = chunks[i]
        contributed_end = min(chunk.end, chunk.start + budget_left)

        if evidence_hit(item,chunk.start,contributed_end):
            return 1
        budget_left -= contributed_end - chunk.start
    return 0
        

def summarize(rows):
    """TODO 3 (yours): average the per-question scores.

    rows: list of dicts, one per question, e.g. {"kind": "table", "r@1": 0, "r@5": 1, "b2500": 0}.
    Return {"n": number of rows, "<metric>": mean over all rows for every key except "kind",
            "by_kind": {kind: mean of "r@5" over that kind's rows}}.
    Empty rows -> {"n": 0, "by_kind": {}}.
    """
    if not rows:
        return {"n": 0, "by_kind": {}}
    result = {"n": len(rows)}

    metrics = [key for key in rows[0].keys() if key != "kind"]
    for metric in metrics:
        result[metric] = sum(row[metric] for row in rows) / len(rows)

    result["by_kind"] = {}
    for kind in set(row["kind"] for row in rows):
        kind_rows = [row for row in rows if row["kind"] == kind]
        result["by_kind"][kind] = (sum(row["r@5"] for row in kind_rows) / len(kind_rows))

    return result

# --------------------------------------------------------------------------------------------------------
# 19/68: real retrieval metrics. hit_at_k above is a HIT RATE (success@k): any span of the FIRST evidence
# group anywhere in the top k scores 1. It cannot see a multi-hop question that is only half-retrieved,
# and it cannot see WHERE in the top k the evidence sits. These can.
#
# item.groups = (group_0, group_1, ...): one tuple of (start, end) spans per fact the question needs
# (golden.py, also_needs). A chunk "covers" a group if it overlaps ANY span in that group.
# Every metric below takes (item, chunks, order, k) like hit_at_k. k <= 0 -> 0.0 for all of them.
# --------------------------------------------------------------------------------------------------------

def covers(group, chunk):
    """True if the chunk overlaps any (start, end) span of one evidence group (half-open spans)."""
    return any(max(chunk.start, start) < min(chunk.end, end) for start, end in group)


def _dcg(gains):
    """Sum of (2 ** gain - 1) / log2(rank + 1) over gains listed best rank first (rank starts at 1)."""
    return sum((2 ** g - 1) / math.log2(rank + 1) for rank, g in enumerate(gains, start=1))


def gain(item, chunk):
    """TODO 4 (yours): how many of item's evidence groups this one chunk covers (0 .. len(item.groups)).

    This is the chunk's graded relevance. A chunk holding both facts of a multi-hop question is worth 2.
    Half-open overlap, same test as evidence_hit.
    """
    return sum(1 for group in item.groups if covers(group, chunk))


def evidence_recall_at_k(item, chunks, order, k):
    """TODO 5 (yours): fraction of item's evidence groups covered by AT LEAST ONE of the top-k chunks.

    The lesson's recall@k ("of the gold, what fraction is in the top k") with groups as the gold.
    A group covered by two chunks still counts once. Single-fact questions score 0.0 or 1.0, like hit_at_k.
    """
    if k<=0:
        return 0.0
    counter = 0 
    for group in item.groups:
        for i in order[:k]:
            if covers(group, chunks[i]):
                counter +=1
                break
    return counter / len(item.groups)



def precision_at_k(item, chunks, order, k):
    """TODO 6 (yours): fraction of the top k chunk SLOTS that hold evidence (gain > 0).

    Divide by k, not by how many chunks came back: an empty slot in a 5-chunk prompt is not "precise",
    it is just short (the lesson's convention).
    """
    if k<=0:
        return 0.0
    counter = 0
    for i in order[:k]:
        hit = gain(item,chunks[i])
        if hit:
            counter+=1
    return counter / k
    



def reciprocal_rank(item, chunks, order, k):
    """TODO 7 (yours): 1 / rank of the first top-k chunk with gain > 0 (rank counts from 1); 0.0 if none.

    Average this over questions and you have MRR@k. Rank 1 -> 1.0, rank 2 -> 0.5, rank 5 -> 0.2.
    """
    if k<=0:
        return 0.0
    for rank, i in enumerate(order[:k],start=1):
        if gain(item,chunks[i]):
            return 1/ rank
    return 0.0


def ndcg_at_k(item, chunks, order, k):
    """TODO 8 (yours): normalized discounted cumulative gain of the top k.

    DCG  = sum over rank r = 1..k of (2 ** gain(item, chunk at rank r) - 1) / log2(r + 1)
    IDCG = the same sum for the BEST possible ranking: take the gains of ALL chunks (not only the ones
           retrieved), sort them high to low, and keep the top k.
    Return DCG / IDCG, or 0.0 when IDCG is 0 (no chunk anywhere holds evidence).
    math.log2 is in the stdlib.
    """
    if k <=0:
        return 0.0
    dcg = _dcg(gain(item, chunks[i]) for i in order[:k])
    idcg = _dcg(sorted((gain(item, chunk) for chunk in chunks), reverse=True)[:k])
    if idcg == 0:
        return 0.0
    return dcg / idcg
