"""Chunkers for SEC filings: fixed window, sentence, recursive, structural, semantic. Plus recall@k.

Rule: every chunk keeps exact character offsets into the filing text, and
chunk.text == doc[chunk.start:chunk.end] always. Citation verification depends on it (see DECISIONS.md D-001).

Tests: tests/test_chunking.py
"""
import re
from dataclasses import dataclass

TENK_HEADING = r"(?i)^Item \d+[A-C]?\.[^|\n]*$"

@dataclass(frozen=True)
class Chunk:
    start: int
    end: int
    text: str
    strategy: str


# ---- helpers --------------------------------------------------------------------------------------------

def make_chunk(doc, start, end, strategy):
    """The only way to build a Chunk: text is sliced from doc, so the invariant can't break."""
    return Chunk(start, end, doc[start:end], strategy)


def trim(doc, start, end):
    """Move start forward and end backward past whitespace. Returns (start, end); start == end means empty."""
    while start < end and doc[start].isspace():
        start += 1
    while end > start and doc[end - 1].isspace():
        end -= 1
    return start, end


def cosine(a, b):
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


# A boundary is: . ! or ? then whitespace then an uppercase letter, digit, quote or "(" ... OR any newline run.
# The lookahead is why "U.S. sales" does not split. Known limitation: "Item 7. MD&A" DOES split after "Item 7.".
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])|\n\s*")
SEPARATORS = ("\n\n", "\n", ". ", " ")


# ---- chunkers -------------------------------------------------------------------------------------------

def fixed_window(doc, size=500, overlap=100):
    """windows of `size` chars, each starting `size - overlap` after the previous one.
    Stop as soon as a window reaches the end of doc (don't emit a window that sits inside the last one).
    Raise ValueError unless size > 0 and 0 <= overlap < size. Don't trim: this is the dumb baseline.
    Strategy name "fixed"."""
    if size <=0 or overlap >= size or overlap < 0:
        raise ValueError("Invalid size or overlap") 
    
    stride = size - overlap
    chunks = []

    for start in range(0,len(doc),stride):
        end = min(start+size, len(doc))
        chunks.append(make_chunk(doc,start,end,"fixed"))

        if end == len(doc):
            break

    return chunks
    


def split_sentences(doc):
    """list of (start, end) sentence spans. Walk SENTENCE_END.finditer(doc): the text between the
    previous match's end and this match's start is a sentence. Don't forget the text after the last match.
    trim() each span; skip empty ones."""
    start = end = prev_end = 0
    spans = []
    for match in SENTENCE_END.finditer(doc):
        start,end = trim(doc,prev_end,match.start())
        if start < end:
            spans.append((start,end))
        prev_end = match.end()
    
    
    start,end = trim(doc,prev_end,len(doc))
        
    if start < end:
        spans.append((start,end))

    return spans



def pack(doc, spans, target, strategy):
    """greedily merge consecutive (start, end) spans into Chunks of at most `target` chars, where a
    chunk's size is measured from its FIRST span's start to its LAST span's end (gaps included).
    A span that alone is longer than target becomes its own chunk; never split it here.
    You'll reuse this in sentence_chunks AND recursive_split."""
    if not spans:
        return []
    chunks = []
    chunk_start, chunk_end = spans[0]
    for span in spans[1:]:
        start, end = span
        if end - chunk_start > target:
            chunks.append(make_chunk(doc, chunk_start, chunk_end, strategy))
            chunk_start = start
            chunk_end = end
        else:
            chunk_end = end
    chunks.append(make_chunk(doc,chunk_start,chunk_end,strategy))
    return chunks


def sentence_chunks(doc, target=500):
    """one line, using split_sentences and pack. Strategy name "sentence"."""
    return pack(doc,split_sentences(doc),target,"sentence")


def recursive_split(doc, target=500, separators=SEPARATORS):
    """split on the strongest separator first, recurse with the weaker ones only on pieces that are
    still longer than target, then pack() the pieces (strategy "recursive").
    Helper _pieces(doc, start, end, target, seps) -> list of (start, end):
      - trim the range; empty -> []
      - fits (<= target) or no separators left -> [(start, end)]
      - separator not in this range -> try the next separator
      - otherwise cut at each occurrence (doc.find(sep, cur, end)) and recurse on each part with the rest.
    Keep sentence punctuation with the left part: for ". " the "." stays in the sentence before it."""
    def _pieces(doc, start, end, target, seps):
            start, end = trim(doc, start, end)

            if start >= end:
                return []

            if end - start <= target or not seps:
                return [(start, end)]

            sep = seps[0]
            pieces = []
            cur = start

            while cur < end:
                next_sep = doc.find(sep, cur, end)

                if next_sep == -1:
                    break

                piece_end = next_sep + 1 if sep == ". " else next_sep

                pieces.extend(
                    _pieces(doc, cur, piece_end, target, seps[1:])
                )

                cur = next_sep + len(sep)

            pieces.extend(
                _pieces(doc, cur, end, target, seps[1:])
            )

            return pieces

    spans = _pieces(doc, 0, len(doc), target, separators)

    return pack(doc, spans, target, "recursive")


def structural_chunks(doc, heading=r"^#{1,6} .*$"):
    """cut at every line matching `heading` (re.MULTILINE). A chunk = the heading line + everything
    until the next heading. Text before the first heading is its own chunk. Trim each; skip empty ones.
    A chunk that is ONLY a heading line gets merged into the next chunk (no header-only chunks).
    For 10-Ks, call it with heading=TENK_HEADING (body Items only, any case). Strategy name "structural"."""
    matches = list(re.finditer(heading,doc,re.MULTILINE))
    boundaries = [0] + [m.start() for m in matches] + [len(doc)]
    chunks = []
    pending_start = None
    spans = list(zip(boundaries,boundaries[1:]))

    for span in spans:
        start,end = trim(doc,span[0],span[1])
        if start < end:
            text = doc[start:end]
            if re.fullmatch(heading, text, re.MULTILINE):
                if pending_start is None:
                    pending_start=start
                continue
            if pending_start is not None:
                start = pending_start
                pending_start = None
            chunks.append(make_chunk(doc,start,end,"structural"))

    if pending_start is not None:
        start,end = trim(doc,pending_start,len(doc))
        if chunks:
            previous = chunks.pop()
            start = previous.start
        chunks.append(make_chunk(doc,start,end,"structural"))

    return chunks
        
            
            





def semantic_chunks(doc, embed, threshold=0.6, max_chars=1500):
    """embed(list_of_texts) -> list of vectors. Call it ONCE with every sentence (batching matters
    with a real model). Walk the sentences keeping a running centroid (the mean of the current chunk's vectors).
    Start a new chunk when cosine(centroid, next sentence) < threshold, OR when adding the next sentence would
    make the chunk longer than max_chars (start of first sentence to end of next). Strategy name "semantic"."""
    spans = split_sentences(doc)
    if not spans:
        return []
    texts = [doc[start:end] for start,end in spans]
    vectors = embed(texts)

    chunk_start,chunk_end = spans[0]
    chunks = []
    vector_sum = vectors[0]
    count = 1

    for (start,end), vector in zip(spans[1:], vectors[1:]):
        centroid = [x/count for x in vector_sum]

        similarity = cosine(centroid,vector)

        if similarity >= threshold and end - chunk_start <= max_chars:
            chunk_end = end
            vector_sum = [a+b for a,b in zip(vector,vector_sum)]
            count+=1
        else:
            chunks.append(make_chunk(doc,chunk_start, chunk_end, "semantic"))
            chunk_start = start
            chunk_end = end
            count = 1
            vector_sum = vector
    chunks.append(make_chunk(doc,chunk_start,chunk_end,"semantic"))
    return chunks



def overlaps(chunk, gold_start, gold_end):
    """does the chunk's [start, end) share at least one character with [gold_start, gold_end)?
    Half-open ranges: a chunk ending at 20 and a gold span starting at 20 do NOT overlap."""
    return max(chunk.start,gold_start) < min(chunk.end,gold_end)

def recall_at_k(ranked, gold_start, gold_end, k):
    """1 if any of the first k chunks of `ranked` overlaps the gold span, else 0."""
    return int(any(overlaps(chunk,gold_start,gold_end) for chunk in ranked[:k]))
