"""Self-checks for src/secrag/rewrite.py (19/67). No model needed.

    venv/bin/python -m pytest -q tests/test_rewrite.py
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from secrag.rewrite import decompose, dedupe, jaccard, multi_queries, parse_list, searches_for  # noqa: E402

Q = "What was Microsoft's inventory balance as of June 30, 2026?"


# ---------------------------------------------------------------- TODO 1 parse_list
def test_numbered_with_chatter():
    text = "Here are 3 rewrites:\n\n1. What were inventories?\n2) How much inventory?\n3. Inventory value?\n\nHope this helps!"
    assert parse_list(text, 5) == ["What were inventories?", "How much inventory?", "Inventory value?"]


def test_bullets():
    assert parse_list("- alpha\n* beta\n• gamma", 5) == ["alpha", "beta", "gamma"]


def test_no_markers_means_every_line():
    assert parse_list("first question\n\n  second question  \n", 5) == ["first question", "second question"]


def test_strips_quotes_and_drops_empty():
    assert parse_list('1. "quoted one"\n2. \'single\'\n3.   \n4. plain', 5) == ["quoted one", "single", "plain"]


def test_max_items():
    assert parse_list("1. a\n2. b\n3. c", 2) == ["a", "b"]
    assert parse_list("1. a", 0) == []


def test_number_inside_text_is_not_a_marker():
    assert parse_list("1. Revenue in 2026 vs 2025.\n2. 10-K revenue", 5) == ["Revenue in 2026 vs 2025.", "10-K revenue"]


def test_empty_reply():
    assert parse_list("", 3) == [] and parse_list("\n  \n", 3) == []


# ---------------------------------------------------------------- TODO 2 dedupe
def test_jaccard_given():
    assert jaccard("a b c", "a b c") == 1.0 and jaccard("a b", "c d") == 0.0 and jaccard("", "") == 1.0


def test_dedupe_drops_near_copies_keeps_order():
    qs = ["what were the inventories", "What were the inventories?", "how much stock was on hand"]
    assert dedupe(qs) == ["what were the inventories", "how much stock was on hand"]


def test_dedupe_against_original():
    assert dedupe(["What was Microsoft's inventory balance as of June 30 2026", "Microsoft inventories at fiscal year end"],
                  against=[Q]) == ["Microsoft inventories at fiscal year end"]


def test_dedupe_threshold_is_strict():
    # jaccard("a b c d", "a b c e") = 3/5 = 0.6: dropped at threshold 0.6 (not < 0.6), kept at 0.61
    assert dedupe(["a b c d", "a b c e"], threshold=0.6) == ["a b c d"]
    assert dedupe(["a b c d", "a b c e"], threshold=0.61) == ["a b c d", "a b c e"]


def test_dedupe_empty():
    assert dedupe([]) == []


# ---------------------------------------------------------------- TODO 3 searches_for
def test_none():
    assert searches_for(Q, "none") == [("q", Q, Q, False)]


def test_hyde_dense_only():
    s = searches_for(Q, "hyde", hypothetical="Inventories were $2.5 billion.")
    assert s == [("q", Q, Q, False), ("hyde", "Inventories were $2.5 billion.", Q, True)]


def test_hyde_without_passage_falls_back():
    assert searches_for(Q, "hyde", hypothetical=None) == [("q", Q, Q, False)]


def test_multi_and_decompose_names():
    m = searches_for(Q, "multi", rewrites=["r1", "r2"])
    assert m == [("q", Q, Q, False), ("mq1", "r1", "r1", False), ("mq2", "r2", "r2", False)]
    d = searches_for(Q, "decompose", rewrites=["s1"])
    assert d == [("q", Q, Q, False), ("sub1", "s1", "s1", False)]


def test_unknown_strategy():
    with pytest.raises(ValueError):
        searches_for(Q, "magic")


# ---------------------------------------------------------------- prompt helpers (mine) use your functions
def test_helpers_with_fake_llm():
    fake = lambda prompt, max_tokens=200: "Sure!\n1. " + Q + "\n2. Microsoft inventories at year end\n3. Microsoft inventories at year end"  # noqa: E731
    assert multi_queries(fake, Q) == ["Microsoft inventories at year end"]
    assert decompose(lambda p, max_tokens=200: "", Q) == [Q]
