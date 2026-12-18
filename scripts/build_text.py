"""data/raw/*.htm -> data/text/<doc_id>.txt with secrag.ingest.html_to_text. Re-run after changing ingest.py.

    python scripts/build_text.py
Prints size, rough token count (chars/4) and how many lines look like 10-K Item headings.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from secrag.chunking import TENK_HEADING  # noqa: E402
from secrag.ingest import html_to_text  # noqa: E402

ITEM_HEADING = re.compile(TENK_HEADING, re.MULTILINE)


def main():
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text())
    out_dir = ROOT / "data" / "text"
    out_dir.mkdir(parents=True, exist_ok=True)
    for doc_id, meta in manifest.items():
        html = (ROOT / meta["raw_path"]).read_bytes().decode("utf-8", errors="replace")
        text = html_to_text(html)
        (out_dir / f"{doc_id}.txt").write_text(text, encoding="utf-8")
        heads = len(ITEM_HEADING.findall(text))
        print(f"{doc_id:26s} {len(html) / 1e6:6.2f} MB html -> {len(text) / 1e3:7.0f}k chars "
              f"(~{len(text) // 4 / 1e3:.0f}k tokens), {heads} body Item headings")


if __name__ == "__main__":
    main()
