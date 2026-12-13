"""VectorStore: ChromaDB semantic search + BM25 keyword search + score fusion.

    combined = alpha * semantic + (1 - alpha) * keyword        (alpha = 0.7)

Both scores are min-max normalised over the union of the two candidate lists
before fusion, so neither retriever dominates because of its scale. A
keyword-only candidate gets its true cosine similarity (looked up from the
stored embedding), not zero, so fusion never punishes it for being missed by
the ANN query.

Metadata filters (status, priority, type, sprint, assignee, project,
component) are applied to *both* retrievers: Chroma `where` on the semantic
side and the same predicate on the BM25 side."""
from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .models import Issue, SearchHit

log = logging.getLogger(__name__)

TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]*-\d+|[A-Za-z0-9_.$#]+")
ISSUE_KEY = re.compile(r"\b[A-Z][A-Z0-9]{1,9}-\d+\b")
STOP = set("""a an and are as at be but by for from has have how i if in into is it its of on or that the
their there these this to was were what when where which while who why will with you your can not no do does
did should would could we our they them so than then too very just about any all also been being""".split())
SCALAR_FILTERS = {"status", "priority", "issue_type", "sprint_id", "assignee", "project", "resolution"}


def _stem(w: str) -> str:
    for suf in ("ations", "ation", "ings", "ing", "ies", "ers", "ed", "es", "er", "ly", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def tokenize(text: str) -> list[str]:
    """Lower-cased tokens; issue keys (XD-123), dotted names and identifiers stay whole,
    and their parts are added too so 'jdbc' matches 'JdbcSink' and 'spring.xd.foo'."""
    out: list[str] = []
    for m in TOKEN.finditer(text or ""):
        tok = m.group(0)
        low = tok.lower().strip(".")
        if not low or low in STOP:
            continue
        out.append(_stem(low))
        parts = re.split(r"[._$#]|(?<=[a-z])(?=[A-Z])", tok)
        if len(parts) > 1:
            out.extend(_stem(p.lower()) for p in parts if len(p) > 2 and p.lower() not in STOP)
    return out


def document_text(issue: Issue, max_chars: int = 2000) -> str:
    """Searchable content: key + title + type/components + description (truncated)."""
    head = f"{issue.key}: {issue.title}"
    meta = f"Type: {issue.issue_type or ''}. Components: {', '.join(issue.components) or 'none'}."
    desc = (issue.description or "").strip()
    return f"{head}\n{meta}\n{desc[:max_chars]}"


def metadata(issue: Issue) -> dict[str, Any]:
    md = {"key": issue.key, "project": issue.project, "title": issue.title[:500],
          "status": issue.status or "", "priority": issue.priority or "", "issue_type": issue.issue_type or "",
          "resolution": issue.resolution or "", "sprint_id": issue.sprint_id or -1,
          "assignee": issue.assignee if issue.assignee is not None else -1,
          "story_points": float(issue.story_points) if issue.story_points is not None else -1.0,
          "components": "|" + "|".join(issue.components) + "|"}
    return md


def _minmax(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    return np.ones_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


class VectorStore:
    def __init__(self, embedder, persist_dir: Path | None = None, collection: str = "tawos_issues",
                 alpha: float = 0.7, candidate_k: int = 50, doc_max_chars: int = 2000):
        import chromadb
        from chromadb.config import Settings as ChromaSettings
        self.embedder, self.alpha, self.candidate_k, self.doc_max_chars = embedder, alpha, candidate_k, doc_max_chars
        settings = ChromaSettings(anonymized_telemetry=False, allow_reset=True)
        self.client = chromadb.PersistentClient(str(persist_dir), settings=settings) if persist_dir \
            else chromadb.EphemeralClient(settings=settings)
        self.collection_name = f"{collection}_{getattr(embedder, 'model', 'emb').replace('-', '_')}"[:60]
        self.col = self.client.get_or_create_collection(self.collection_name, metadata={"hnsw:space": "cosine"})
        self.keys: list[str] = []
        self.meta: list[dict] = []
        self.docs: list[str] = []
        self.matrix = np.zeros((0, getattr(embedder, "dim", 1)), dtype=np.float32)
        self.key_index: dict[str, int] = {}
        self.bm25 = None
        self._qcache: dict[str, np.ndarray] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ indexing
    def index(self, issues: Iterable[Issue], progress: bool = False) -> int:
        issues = list(issues)
        docs = [document_text(i, self.doc_max_chars) for i in issues]
        emb = self.embedder.embed(docs, progress=progress)
        existing = set(self.col.get(include=[])["ids"]) if self.col.count() else set()
        new = [n for n, i in enumerate(issues) if i.key not in existing]
        for s in range(0, len(new), 1000):
            idx = new[s:s + 1000]
            self.col.add(ids=[issues[n].key for n in idx], embeddings=emb[idx].tolist(),
                         documents=[docs[n] for n in idx], metadatas=[metadata(issues[n]) for n in idx])
        self.keys = [i.key for i in issues]
        self.meta = [metadata(i) for i in issues]
        self.docs = docs
        self.matrix = emb.astype(np.float32)
        self.key_index = {k: n for n, k in enumerate(self.keys)}
        self._build_bm25()
        return len(new)

    def _build_bm25(self) -> None:
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([tokenize(d) for d in self.docs]) if self.docs else None

    def embedding_of(self, key: str) -> np.ndarray | None:
        n = self.key_index.get(key)
        return None if n is None else self.matrix[n]

    # ------------------------------------------------------------------ filtering
    @staticmethod
    def _where(filters: dict[str, Any]) -> dict | None:
        clauses = []
        for f, v in (filters or {}).items():
            if f not in SCALAR_FILTERS or v in (None, "", []):
                continue
            if isinstance(v, (list, tuple, set)):
                clauses.append({f: {"$in": list(v)}})
            elif isinstance(v, str) and v.startswith("!"):
                clauses.append({f: {"$ne": v[1:]}})
            else:
                clauses.append({f: v})
        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}

    @staticmethod
    def matches(md: dict, filters: dict[str, Any]) -> bool:
        for f, v in (filters or {}).items():
            if v in (None, "", []):
                continue
            if f == "component" or f == "components":
                wanted = [v] if isinstance(v, str) else list(v)
                if not any(f"|{c.lower()}|" in md["components"].lower() for c in wanted):
                    return False
            elif f in SCALAR_FILTERS:
                val = md.get(f)
                if isinstance(v, (list, tuple, set)):
                    if val not in v:
                        return False
                elif isinstance(v, str) and v.startswith("!"):
                    if val == v[1:]:
                        return False
                elif val != v:
                    return False
        return True

    def _mask(self, filters: dict | None) -> np.ndarray:
        if not filters:
            return np.ones(len(self.keys), dtype=bool)
        return np.array([self.matches(m, filters) for m in self.meta], dtype=bool)

    # ------------------------------------------------------------------ retrieval
    def _qvec(self, query: str) -> np.ndarray:
        if query not in self._qcache:
            self._qcache[query] = self.embedder.embed([query])[0]
        return self._qcache[query]

    def semantic_candidates(self, query: str, k: int, filters: dict | None = None) -> dict[int, float]:
        """Chroma ANN query -> {row: cosine}."""
        q = self._qvec(query)
        where = self._where(filters or {})
        post = bool(filters) and any(f in ("component", "components") for f in filters)
        n = min(k * (4 if post else 1), max(self.col.count(), 1))
        res = self.col.query(query_embeddings=[q.tolist()], n_results=n, where=where, include=["distances"])
        out = {}
        for key, dist in zip(res["ids"][0], res["distances"][0]):
            row = self.key_index.get(key)
            if row is not None and (not post or self.matches(self.meta[row], filters)):
                out[row] = 1.0 - float(dist)
            if len(out) >= k:
                break
        return out

    def keyword_candidates(self, query: str, k: int, filters: dict | None = None) -> dict[int, float]:
        if self.bm25 is None:
            return {}
        scores = self.bm25.get_scores(tokenize(query))
        scores = np.where(self._mask(filters), scores, -np.inf)
        top = np.argsort(-scores)[:k]
        return {int(i): float(scores[i]) for i in top if scores[i] > 0}

    def search(self, *args, **kwargs) -> list[SearchHit]:
        with self._lock:
            return self._search(*args, **kwargs)

    def _search(self, query: str, k: int = 10, mode: str = "hybrid", filters: dict | None = None,
                alpha: float | None = None, exclude: set[str] | None = None,
                key_boost: bool | None = None) -> list[SearchHit]:
        """key_boost (hybrid default): an issue whose key appears verbatim in the query is pinned to the top
        (metadata boosting, ITERATION_LOG #2). Linear fusion alone cannot do this: with alpha = 0.7 the
        semantic side outvotes a perfect keyword match whose embedding is unrelated to the query text."""
        alpha = self.alpha if alpha is None else alpha
        key_boost = (mode == "hybrid") if key_boost is None else key_boost
        kk = self.candidate_k + len(exclude or ())
        sem = self.semantic_candidates(query, kk, filters) if mode in ("semantic", "hybrid") else {}
        kw = self.keyword_candidates(query, kk, filters) if mode in ("keyword", "hybrid") else {}
        rows = list(dict.fromkeys([*sem, *kw]))
        if exclude:
            rows = [r for r in rows if self.keys[r] not in exclude]
        if not rows:
            return []
        q = self._qvec(query) if mode != "keyword" else None
        cos = np.array([sem.get(r, float(self.matrix[r] @ q) if q is not None else 0.0) for r in rows])
        bm = np.array([kw.get(r, 0.0) for r in rows])
        if mode == "semantic":
            score, s_n, k_n = cos, cos, np.zeros_like(cos)
        elif mode == "keyword":
            score, s_n, k_n = bm, np.zeros_like(bm), bm
        else:
            if kw and len(kw) < len(rows):
                # BM25 score for semantic-only candidates (not in keyword top-k): compute exactly
                all_bm = self.bm25.get_scores(tokenize(query))
                bm = np.array([all_bm[r] for r in rows])
            s_n, k_n = _minmax(cos), _minmax(bm)
            score = alpha * s_n + (1 - alpha) * k_n
        if key_boost:
            named = {m.group(0).upper() for m in ISSUE_KEY.finditer(query)}
            if named:
                score = score + np.array([1.0 if self.keys[r] in named else 0.0 for r in rows])
        order = np.argsort(-score)[:k]
        hits = []
        for i in order:
            r = rows[i]
            md = self.meta[r]
            hits.append(SearchHit(key=md["key"], title=md["title"], score=round(float(score[i]), 4),
                                  semantic_score=round(float(s_n[i]), 4), keyword_score=round(float(k_n[i]), 4),
                                  cosine=round(float(cos[i]), 4) if mode != "keyword" else None,
                                  status=md["status"], issue_type=md["issue_type"], priority=md["priority"],
                                  components=[c for c in md["components"].split("|") if c],
                                  snippet=self.docs[r].split("\n", 2)[-1][:240]))
        return hits

    def similar_to_vector(self, vec: np.ndarray, k: int, mask: np.ndarray | None = None,
                          exclude: set[str] | None = None) -> list[tuple[int, float]]:
        """Exact cosine kNN over the in-memory matrix (used by the suggestion engine)."""
        sims = self.matrix @ vec
        if mask is not None:
            sims = np.where(mask, sims, -np.inf)
        if exclude:
            for key in exclude:
                if (r := self.key_index.get(key)) is not None:
                    sims[r] = -np.inf
        top = np.argpartition(-sims, min(k, len(sims) - 1))[:k] if len(sims) > k else np.arange(len(sims))
        top = sorted(top, key=lambda i: -sims[i])
        return [(int(i), float(sims[i])) for i in top if np.isfinite(sims[i])]

    def timed_search(self, *a, **kw) -> tuple[list[SearchHit], float]:
        t = time.perf_counter()
        hits = self.search(*a, **kw)
        return hits, (time.perf_counter() - t) * 1000
