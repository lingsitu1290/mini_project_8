"""Embeddings: OpenAI text-embedding-3-small with a persistent cache.

Every text's vector is stored in a SQLite cache keyed by (model, sha256(text)),
so an issue is embedded once ever and re-indexing or re-running the evaluation
costs nothing. Requests are packed up to a token budget and paced to stay
under the account's tokens-per-minute limit (40k TPM on this key)."""
from __future__ import annotations

import hashlib
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)


class Embedder(Protocol):
    model: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class EmbeddingCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()      # agent tools may call in from several threads at once
        self.con.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB)")

    @staticmethod
    def key(model: str, text: str) -> str:
        return hashlib.sha256(f"{model}\x00{text}".encode()).hexdigest()

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for i in range(0, len(keys), 900):
            chunk = keys[i:i + 900]
            q = f"SELECT k, v FROM emb WHERE k IN ({','.join('?' * len(chunk))})"
            with self.lock:
                rows = self.con.execute(q, chunk).fetchall()
            out.update({k: np.frombuffer(v, dtype=np.float32) for k, v in rows})
        return out

    def put_many(self, items: list[tuple[str, np.ndarray]]) -> None:
        with self.lock:
            self._put(items)

    def _put(self, items) -> None:
        self.con.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)",
                             [(k, v.astype(np.float32).tobytes()) for k, v in items])
        self.con.commit()


class OpenAIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small", cache_path: Path | None = None,
                 tpm_limit: int = 40_000, max_tokens_per_text: int = 2000):
        from dotenv import load_dotenv
        import tiktoken
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
        self.model, self.dim = model, 1536
        self.cache = EmbeddingCache(cache_path) if cache_path else None
        self.enc = tiktoken.get_encoding("cl100k_base")
        self.tpm_limit, self.max_tokens_per_text = tpm_limit, max_tokens_per_text
        self._client = None
        self._window: list[tuple[float, int]] = []    # (timestamp, tokens) of recent requests
        self.stats = {"requests": 0, "tokens": 0, "cached": 0}

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(max_retries=6)
        return self._client

    def _truncate(self, text: str) -> tuple[str, int]:
        toks = self.enc.encode(text or " ", disallowed_special=())
        if len(toks) > self.max_tokens_per_text:
            toks = toks[: self.max_tokens_per_text]
            text = self.enc.decode(toks)
        return text or " ", len(toks)

    def _pace(self, tokens: int) -> None:
        now = time.time()
        self._window = [(t, n) for t, n in self._window if now - t < 60]
        used = sum(n for _, n in self._window)
        if used + tokens > self.tpm_limit * 0.9 and self._window:
            wait = 60 - (now - self._window[0][0]) + 0.5
            log.info("embedding rate pacing: sleeping %.1fs", wait)
            time.sleep(max(wait, 0))
            self._window = []
        self._window.append((time.time(), tokens))

    def _request(self, texts: list[str], tokens: int) -> list[np.ndarray]:
        self._pace(tokens)
        resp = self.client.embeddings.create(model=self.model, input=texts)
        self.stats["requests"] += 1
        self.stats["tokens"] += resp.usage.total_tokens
        return [np.asarray(d.embedding, dtype=np.float32) for d in sorted(resp.data, key=lambda d: d.index)]

    def embed(self, texts: list[str], progress: bool = False) -> np.ndarray:
        prepared = [self._truncate(t) for t in texts]
        keys = [EmbeddingCache.key(self.model, t) for t, _ in prepared]
        found = self.cache.get_many(keys) if self.cache else {}
        self.stats["cached"] += sum(k in found for k in keys)
        todo = [(i, *prepared[i]) for i, k in enumerate(keys) if k not in found]
        budget = int(self.tpm_limit * 0.45)        # tokens per request
        batch: list[tuple[int, str, int]] = []
        done = 0

        def flush():
            nonlocal batch, done
            if not batch:
                return
            vecs = self._request([t for _, t, _ in batch], sum(n for *_, n in batch))
            new = [(keys[i], v) for (i, _, _), v in zip(batch, vecs)]
            found.update(new)
            if self.cache:
                self.cache.put_many(new)
            done += len(batch)
            if progress:
                print(f"  embedded {done}/{len(todo)} new texts ({self.stats['tokens']:,} tokens)", flush=True)
            batch = []

        for item in todo:
            if batch and (sum(n for *_, n in batch) + item[2] > budget or len(batch) >= 512):
                flush()
            batch.append(item)
        flush()
        mat = np.vstack([found[k] for k in keys]) if keys else np.zeros((0, self.dim), np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.clip(norms, 1e-12, None)


class HashEmbedder:
    """Deterministic offline embedder for tests: hashed bag of word stems."""

    model = "hash-test"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str], progress: bool = False) -> np.ndarray:
        import re
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", (t or "").lower()):
                out[i, int(hashlib.md5(w[:5].encode()).hexdigest(), 16) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.clip(norms, 1e-12, None)
