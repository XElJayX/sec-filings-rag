"""Split the golden set into dev (iterate on it) and a locked test set (run once per decision).

    py eval/make_split.py          # reads eval/golden.jsonl (all questions), writes golden.jsonl (dev) + golden_test.jsonl

Run ONCE. Re-running on the already-split dev file would carve a second test set out of dev; it refuses to.
Rules:
  - The original 30 (ids ending 001-006) have been tuned on since 19/64: always dev.
  - A question whose evidence overlaps another question's evidence stays in dev, so the two can't be split
    across dev and test (tuning on one would leak into the other).
  - Test = per filing 3 numeric + 3 table + 2 narrative + 2 multi-hop = 50, drawn with a fixed seed.
To undo: cat eval/golden.jsonl eval/golden_test.jsonl > all.jsonl
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from secrag.golden import GOLDEN, load_golden  # noqa: E402

TEST = ROOT / "eval" / "golden_test.jsonl"
PER_FILING = {"numeric": 3, "table": 3, "narrative": 2, "multi-hop": 2}
SEED = 68


def main():
    if TEST.exists():
        raise SystemExit(f"{TEST.name} already exists: the split is done. Delete it only if you mean to re-split.")
    lines = [l for l in GOLDEN.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = {json.loads(l)["id"]: l for l in lines}
    items = load_golden()
    shared = set()
    spans = [(it.doc_id, s, e, it.id) for it in items for g in it.groups for s, e in g]
    for d1, s1, e1, a in spans:
        for d2, s2, e2, b in spans:
            if a != b and d1 == d2 and s1 < e2 and s2 < e1:
                shared |= {a, b}
    pool = defaultdict(list)
    for it in items:
        if int(it.id.split("-")[1]) > 6 and it.id not in shared:
            pool[(it.doc_id, it.kind)].append(it.id)
    rng, test = random.Random(SEED), set()
    for doc in sorted({it.doc_id for it in items}):
        for kind, n in PER_FILING.items():
            cands = sorted(pool[(doc, kind)])
            if len(cands) < n:
                raise SystemExit(f"{doc} {kind}: only {len(cands)} eligible, need {n}")
            test |= set(rng.sample(cands, n))
    GOLDEN.write_text("\n".join(l for i, l in rows.items() if i not in test) + "\n", encoding="utf-8")
    TEST.write_text("\n".join(l for i, l in rows.items() if i in test) + "\n", encoding="utf-8")
    print(f"dev {len(rows) - len(test)} -> {GOLDEN.name}, test {len(test)} -> {TEST.name}; "
          f"{len(shared)} questions share evidence (kept in dev)")


if __name__ == "__main__":
    main()
