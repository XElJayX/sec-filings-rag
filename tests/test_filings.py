# Self-checks for the filings lock in src/secrag/edgar.py (no network: fetch is a fake).
# Run: py -m unittest discover -s tests -v
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from secrag.edgar import LOCK_FIELDS, ensure_filing, load_lock, sha256_hex, write_lock  # noqa: E402

BODY = b"<html>10-K body</html>"


def meta(body=BODY):
    m = {k: f"x-{k}" for k in LOCK_FIELDS}
    m.update(cik=1, url="https://example.invalid/doc.htm", sha256=sha256_hex(body))
    return m


class FakeFetch:
    def __init__(self, body=BODY):
        self.body, self.calls = body, []

    def __call__(self, url):
        self.calls.append(url)
        return self.body


class TestEnsureFiling(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.raw = Path(self.tmp.name) / "raw"

    def tearDown(self):
        self.tmp.cleanup()

    def test_downloads_missing_file_and_writes_exact_bytes(self):
        fetch = FakeFetch()
        self.assertEqual(ensure_filing("D", meta(), self.raw, fetch), "downloaded")
        self.assertEqual((self.raw / "D.htm").read_bytes(), BODY)
        self.assertEqual(fetch.calls, ["https://example.invalid/doc.htm"])

    def test_matching_local_file_needs_no_network(self):
        self.raw.mkdir()
        (self.raw / "D.htm").write_bytes(BODY)
        fetch = FakeFetch()
        self.assertEqual(ensure_filing("D", meta(), self.raw, fetch), "cached")
        self.assertEqual(fetch.calls, [])

    def test_changed_local_file_is_an_error_not_silently_used(self):
        self.raw.mkdir()
        (self.raw / "D.htm").write_bytes(b"a newer 10-K")
        with self.assertRaisesRegex(ValueError, "does not match the lock"):
            ensure_filing("D", meta(), self.raw, FakeFetch())

    def test_bad_download_is_never_written(self):
        with self.assertRaisesRegex(ValueError, "nothing written"):
            ensure_filing("D", meta(), self.raw, FakeFetch(b"tampered"))
        self.assertFalse((self.raw / "D.htm").exists())
        self.assertEqual(list(self.raw.glob("*")) if self.raw.exists() else [], [])


class TestLockFile(unittest.TestCase):
    def test_round_trip_keeps_only_lock_fields_sorted_by_doc_id(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "lock.json"
            write_lock({"B": {**meta(), "raw_path": "data/raw/B.htm"}, "A": meta()}, path)
            lock = load_lock(path)
            self.assertEqual(list(lock), ["A", "B"])
            self.assertEqual(set(lock["B"]), set(LOCK_FIELDS))

    def test_entry_missing_a_field_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "lock.json"
            bad = meta()
            del bad["sha256"]
            path.write_text(json.dumps({"A": bad}))
            with self.assertRaisesRegex(ValueError, r"A is missing \['sha256'\]"):
                load_lock(path)

    def test_repo_lock_covers_every_golden_doc_id(self):
        root = Path(__file__).resolve().parents[1]
        lock = load_lock(root / "filings.lock.json")
        golden = root / "eval" / "golden.jsonl"
        doc_ids = {json.loads(line)["doc_id"] for line in golden.read_text().splitlines() if line.strip()}
        self.assertLessEqual(doc_ids, set(lock), "golden.jsonl uses a doc_id that is not in filings.lock.json")


if __name__ == "__main__":
    unittest.main()
