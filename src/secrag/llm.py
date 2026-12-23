"""Plumbing: a local Ollama client with an on-disk cache (stdlib only). Lesson 19/67.

The cache is keyed by (model, prompt) and committed with the repo, so experiments re-run without the model
and give identical rewrites. Temperature 0: same prompt -> same text (on the same model build).
"""
import hashlib
import json
import time
import urllib.request
from pathlib import Path


class OllamaLLM:
    def __init__(self, model="llama3.2", cache_path=None, url="http://localhost:11434/api/generate"):
        self.model, self.url = model, url
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache = json.loads(self.cache_path.read_text()) if self.cache_path and self.cache_path.exists() else {}
        self.calls = 0          # real model calls this run (cache misses)
        self.seconds = 0.0      # time spent in those calls

    def _key(self, prompt):
        return hashlib.sha256(f"{self.model}\n{prompt}".encode()).hexdigest()[:16]

    def __call__(self, prompt, max_tokens=200):
        key = self._key(prompt)
        if key in self.cache:
            return self.cache[key]["text"]
        body = json.dumps({"model": self.model, "prompt": prompt, "stream": False,
                           "options": {"temperature": 0, "num_predict": max_tokens}}).encode()
        t0 = time.perf_counter()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            text = json.loads(r.read())["response"].strip()
        dt = time.perf_counter() - t0
        self.calls, self.seconds = self.calls + 1, self.seconds + dt
        self.cache[key] = {"text": text, "seconds": round(dt, 2)}
        if self.cache_path:
            self.cache_path.write_text(json.dumps(self.cache, indent=1, sort_keys=True))
        return text
