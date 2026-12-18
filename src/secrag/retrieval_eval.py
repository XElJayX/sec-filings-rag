"""Retrieval metrics for the golden set (stdlib only, so the unit tests run without numpy).

`chunks` are secrag.chunking.Chunk objects (start, end, text, strategy) from ONE filing.
`order` is a list of chunk indices, best first (the retriever's ranking).
A chunk "hits" a gold item when golden.evidence_hit(item, start, end) is True (any overlap with the quote
or one of its alt_quotes).
"""
from secrag.golden import evidence_hit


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
        contributed_length = min(chunk.end, chunk.start + budget_left)

        if evidence_hit(item,chunk.start,contributed_length):
            return 1
        budget_left -= contributed_length - chunk.start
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