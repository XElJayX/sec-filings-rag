"""Minimal SEC EDGAR client (stdlib): find a company's latest 10-K and download its primary document.

EDGAR's fair-access rules: a User-Agent that names you and gives a contact email, at most 10 requests/second.
https://www.sec.gov/os/accessing-edgar-data . The User-Agent is read from the SEC_USER_AGENT environment
variable or from a gitignored .env file at the repo root. It is never hard-coded.
"""
import gzip
import json
import os
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"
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
