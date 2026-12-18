"""Download the filings pinned in filings.lock.json into data/raw/, verify their sha256, write data/manifest.json.

    python scripts/fetch_filings.py             # exactly the locked filings (no network if already downloaded)
    python scripts/fetch_filings.py --update    # re-pin to each company's LATEST 10-K (changes doc_ids!)
Then: python scripts/build_text.py

--update is a deliberate act: the golden set's doc_ids and quotes point at the locked filings, so after an
update every golden question on a changed filing must be rewritten, and every number in DECISIONS.md re-run.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from secrag.edgar import LOCK, ensure_filing, get, latest_filing, load_lock, sha256_hex, user_agent, write_lock  # noqa: E402

# ticker -> SEC CIK. Five sectors, all with MD&A and risk factors inside the 10-K's primary document
# (some banks, e.g. JPM, put the financial section in an exhibit instead, so they'd need extra handling).
COMPANIES = {
    "AAPL": 320193,    # consumer hardware
    "MSFT": 789019,    # software / cloud
    "NVDA": 1045810,   # semiconductors
    "TSLA": 1318605,   # autos / energy
    "KO": 21344,       # consumer staples
}
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifest.json"


def fetch_locked():
    if not LOCK.exists():
        raise SystemExit(f"no {LOCK.name}; create one with: python scripts/fetch_filings.py --update")
    lock = load_lock()
    ua = None

    def fetch(url):  # the User-Agent is only needed if something has to be downloaded
        nonlocal ua
        ua = ua or user_agent()
        return get(url, ua)

    manifest = {}
    for doc_id, meta in lock.items():
        status = ensure_filing(doc_id, meta, RAW, fetch)
        path = RAW / f"{doc_id}.htm"
        manifest[doc_id] = {**meta, "raw_path": str(path.relative_to(ROOT))}
        print(f"{doc_id:26s} {path.stat().st_size / 1e6:6.2f} MB  {status:10s} sha256 ok  {meta['accession']}")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\n{len(manifest)} filings match {LOCK.name}; manifest: {MANIFEST.relative_to(ROOT)}")


def update_lock():
    ua = user_agent()
    old = load_lock() if LOCK.exists() else {}
    new = {}
    for ticker, cik in COMPANIES.items():
        meta = latest_filing(cik, ua)
        doc_id = f"{ticker}_10-K_{meta['report_date']}"
        body = get(meta["url"], ua)
        new[doc_id] = {**meta, "ticker": ticker, "sha256": sha256_hex(body)}
        RAW.mkdir(parents=True, exist_ok=True)
        (RAW / f"{doc_id}.htm").write_bytes(body)
    write_lock(new)
    added, removed = sorted(set(new) - set(old)), sorted(set(old) - set(new))
    print(f"{LOCK.name} written. added {added or 'nothing'}, removed {removed or 'nothing'}")
    if removed:
        print("WARNING: golden questions on the removed doc_ids now fail to load. Rewrite them, then re-run "
              "every experiment in DECISIONS.md before trusting its numbers.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--update"]:
        update_lock()
    elif sys.argv[1:]:
        raise SystemExit(__doc__)
    else:
        fetch_locked()
