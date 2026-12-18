"""Minimal SEC EDGAR client (stdlib): find a company's latest 10-K, download it, and pin it in a lock file.

EDGAR's fair-access rules: a User-Agent that names you and gives a contact email, at most 10 requests/second.
https://www.sec.gov/os/accessing-edgar-data . The User-Agent is read from the SEC_USER_AGENT environment
variable or from a gitignored .env file at the repo root. It is never hard-coded.

filings.lock.json (committed) pins the exact filings the golden set and every DECISIONS.md number were measured
on: accession number, URL and sha256 of the downloaded bytes. EDGAR archives are immutable, so the same URL
gives the same bytes forever, while "latest 10-K" changes every year (see DECISIONS.md D-006).
"""
import hashlib
import gzip
import json
import os
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"
LOCK = ROOT / "filings.lock.json"
LOCK_FIELDS = ("ticker", "cik", "company", "form", "accession", "filing_date", "report_date", "url", "sha256")
MIN_INTERVAL = 0.15  # seconds between requests (< 10/s)
_last_request = 0.0


def user_agent():
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    env_file = ROOT / ".env"
    if not ua and env_file.exists():
        for line in env_file.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "SEC_USER_AGENT":
                ua = value.strip().strip('"').strip("'")
    if "@" not in ua:
        raise SystemExit("Set SEC_USER_AGENT to 'Your Name your@email' (env var or .env, see .env.example). "
                         "SEC EDGAR rejects requests without a contact User-Agent.")
    return ua


def get(url, ua):
    """GET with the required User-Agent and gzip, politely rate limited. Returns bytes."""
    global _last_request
    wait = MIN_INTERVAL - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip":
            body = gzip.decompress(body)
    _last_request = time.monotonic()
    return body


def latest_filing(cik, ua, form="10-K"):
    """Metadata of the most recent filing of exactly this form (amendments like 10-K/A are excluded)."""
    data = json.loads(get(SUBMISSIONS_URL.format(cik=cik), ua))
    recent = data["filings"]["recent"]
    for i, f in enumerate(recent["form"]):
        if f == form:
            accession = recent["accessionNumber"][i]
            document = recent["primaryDocument"][i]
            return {
                "company": data.get("name", ""),
                "cik": cik,
                "form": form,
                "accession": accession,
                "filing_date": recent["filingDate"][i],
                "report_date": recent["reportDate"][i],
                "url": ARCHIVE_URL.format(cik=cik, accession=accession.replace("-", ""), document=document),
            }
    raise LookupError(f"no {form} in the recent filings of CIK {cik}")


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def load_lock(path=LOCK):
    """{doc_id: meta} from filings.lock.json. Every entry must carry all LOCK_FIELDS."""
    lock = json.loads(Path(path).read_text(encoding="utf-8"))
    for doc_id, meta in lock.items():
        missing = [k for k in LOCK_FIELDS if not meta.get(k)]
        if missing:
            raise ValueError(f"{path}: {doc_id} is missing {missing}")
    return lock


def write_lock(lock, path=LOCK):
    entries = {d: {k: lock[d][k] for k in LOCK_FIELDS} for d in sorted(lock)}
    Path(path).write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")


def ensure_filing(doc_id, meta, raw_dir, fetch):
    """Make raw_dir/<doc_id>.htm hold exactly the locked bytes. Returns "cached" or "downloaded".

    fetch(url) -> bytes is only called when the file is missing. A local file or a download whose sha256
    differs from the lock raises ValueError, and a bad download is never written to disk.
    """
    path = Path(raw_dir) / f"{doc_id}.htm"
    if path.exists():
        got = sha256_hex(path.read_bytes())
        if got != meta["sha256"]:
            raise ValueError(f"{path} does not match the lock (sha256 {got[:12]} != {meta['sha256'][:12]}). "
                             "Delete it and re-run to download the locked version.")
        return "cached"
    body = fetch(meta["url"])
    got = sha256_hex(body)
    if got != meta["sha256"]:
        raise ValueError(f"{doc_id}: downloaded bytes do not match the lock "
                         f"(sha256 {got[:12]} != {meta['sha256'][:12]}); nothing written")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".htm.tmp")
    tmp.write_bytes(body)
    os.replace(tmp, path)
    return "downloaded"
