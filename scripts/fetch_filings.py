"""Download the latest 10-K of each company into data/raw/ and record it in data/manifest.json.

    python scripts/fetch_filings.py            # skips files already downloaded
Then: python scripts/build_text.py
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from secrag.edgar import get, latest_filing, user_agent  # noqa: E402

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


def main():
    ua = user_agent()
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    for ticker, cik in COMPANIES.items():
        meta = latest_filing(cik, ua)
        doc_id = f"{ticker}_10-K_{meta['report_date']}"
        path = RAW / f"{doc_id}.htm"
        if not path.exists():
            path.write_bytes(get(meta["url"], ua))
        meta.update(ticker=ticker, doc_id=doc_id, raw_path=str(path.relative_to(ROOT)),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        manifest[doc_id] = meta
        print(f"{doc_id:26s} {path.stat().st_size / 1e6:6.2f} MB  filed {meta['filing_date']}  {meta['company']}")
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nmanifest: {MANIFEST.relative_to(ROOT)} ({len(manifest)} filings)")


if __name__ == "__main__":
    main()
