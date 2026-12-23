"""Query rewriting before retrieval: HyDE, multi-query, decomposition. Lesson 19/67; Gao et al. 2023 (HyDE).

Rewriting changes WHAT is searched so the right chunk becomes a candidate; the reranker (D-008) then scores
candidates against the user's ORIGINAL question, never against a rewrite.

Your TODOs are pure (no model): parse the LLM's list reply, drop near-duplicate rewrites, and decide which text
goes to which retriever. The prompt functions at the bottom are mine; `llm` is any callable prompt -> text
(secrag.llm.OllamaLLM in the experiment, a fake in tests).
"""
import re

TOKEN = re.compile(r"[a-z0-9]+")
MARKER = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+")   # "1. ", "2) ", "- ", "* ", "• "


def parse_list(text, max_items):
    """TODO 1 (yours): turn an LLM's list reply into clean strings, in order.

    - A line that starts with a MARKER ("1. ", "2) ", "- ", "* ", "• ") is an item: drop the marker.
    - Small models add chatter ("Here are 3 rewrites:"). If ANY line has a marker, lines WITHOUT one are ignored.
      If NO line has a marker, every non-empty line is an item.
    - Strip whitespace, then one pair of surrounding quotes ("..." or '...') if present. Drop items left empty.
    - Return at most max_items (max_items <= 0 -> []).
    """
    if max_items<=0:
        return []
    lines = text.splitlines()
    has_marker = any(re.match(MARKER,line) for line in lines)
    result=[]

    for line in lines:
        if has_marker:
            if not re.match(MARKER,line):
                continue

            line = MARKER.sub("",line)
        line = line.strip()

        if len(line) >= 2 and line[0] == line[-1]:
            if line[0] in ('"', "'"):
                line = line[1:-1].strip()
        if line:
            result.append(line)
    return result[:max_items]


def jaccard(a, b):
    """Token-set overlap |A & B| / |A | B| on lowercase TOKEN matches. Both empty -> 1.0. (Given.)"""
    sa, sb = set(TOKEN.findall(a.lower())), set(TOKEN.findall(b.lower()))
    return 1.0 if not sa and not sb else len(sa & sb) / len(sa | sb)


def dedupe(queries, threshold=0.8, against=()):
    """TODO 2 (yours): drop near-duplicate rewrites (a weak model often returns 3 copies of the same question).

    Walk `queries` in order. Keep a query only if its jaccard with EVERY string in `against` (e.g. the original
    question) and with every query already kept is < threshold. Return the kept list, order preserved.
    """
    kept = []

    for query in queries:
        check_1 = all(jaccard(query,text) < threshold for text in against)
        check_2 = all(jaccard(query,keep) < threshold for keep in kept)

        if check_1 and check_2:
            kept.append(query)
    return kept



def searches_for(question, strategy, rewrites=(), hypothetical=None):
    """TODO 3 (yours): the searches to run, as a list of (name, dense_text, bm25_text, dense_is_passage).

    The ORIGINAL question always runs first, as ("q", question, question, False): a safety net when a rewrite
    is bad. Then, by strategy:
      "none":      nothing else.
      "hyde":      ("hyde", hypothetical, question, True)    dense searches with the fake passage (it IS a
                   passage, so dense_is_passage=True: no query prefix); BM25 keeps the question, because
                   invented numbers and names are rare tokens that would mislead it. No hypothetical -> skip it.
      "multi":     ("mq1", r, r, False), ("mq2", ...) ... one per rewrite, both retrievers.
      "decompose": ("sub1", s, s, False), ("sub2", ...) ... one per sub-question, both retrievers.
    Unknown strategy -> ValueError.
    """
    result = [("q",question,question,False)]
    match strategy:
        case "none":
            return result
        case "hyde":
            if hypothetical:
                result.append(("hyde",hypothetical,question,True))
        case "multi":
            for i,r in enumerate(rewrites, start=1):
                result.append((f"mq{i}",r,r,False))
        case "decompose":
            for i,s in enumerate(rewrites,start=1):
                result.append((f"sub{i}",s,s,False))
        case _:
            raise ValueError("Unknown strategy")
    return result


# ---------------------------------------------------------------------------------------------- prompts (mine)

HYDE_PROMPT = """Write 2-3 sentences as they would appear in a company's 10-K annual report filing that answer \
the question below. Use the vocabulary a 10-K uses (for example "gross margin", "net sales", "partially offset \
by"). Do not refuse and do not explain. Output only the passage.

Question: {q}

Passage:"""

MULTI_PROMPT = """Rewrite the question below in {n} different ways that a financial analyst might phrase it. \
Each rewrite must keep the original meaning and use different wording, ideally the wording a 10-K annual report \
uses. Number them 1 to {n}. Output only the numbered list.

Question: {q}"""

PARAPHRASE_PROMPT = """Write {n} different questions that ask for exactly the same information as the question \
below, using different words (synonyms, the formal accounting term, a different sentence order). Each must be a \
QUESTION ending with "?", not a statement or an answer. Keep the company name and year. Number them 1 to {n}. \
Output only the numbered list.

Question: {q}"""

DECOMPOSE_PROMPT = """The question below may ask about more than one thing. If it does, split it into \
sub-questions that can each be answered from one passage of a 10-K annual report, keeping the company name and \
year in each. If it asks about only one thing, return it unchanged as a single item. Number the items. Output \
only the numbered list.

Question: {q}"""


def hyde_passage(llm, question):
    return llm(HYDE_PROMPT.format(q=question), max_tokens=120).strip()


def multi_queries(llm, question, n=3):
    return dedupe(parse_list(llm(MULTI_PROMPT.format(q=question, n=n)), n), against=[question])


def paraphrases(llm, question, n=3):
    """True multi-query: question-shaped rewrites. (MULTI_PROMPT above asks for 10-K wording, and a 3B model
    answers with 10-K-style statements instead: that row is really "answer-shaped multi", kept for comparison.)"""
    return dedupe(parse_list(llm(PARAPHRASE_PROMPT.format(q=question, n=n)), n), against=[question])


def decompose(llm, question, max_parts=4):
    parts = parse_list(llm(DECOMPOSE_PROMPT.format(q=question)), max_parts)
    return dedupe(parts) or [question]
