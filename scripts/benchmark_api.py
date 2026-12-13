"""API benchmark against the real copilot (real index, real LLM): endpoint coverage and latency
targets (< 2 s for search, < 5 s for complex suggestions). Writes results/api_benchmark.json."""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from jira_copilot.api import app  # noqa: E402

SEARCHES = ["jdbc sink connection pool exhausted", "shell tab completion for module options", "XD-1500",
            "yarn container fails to start", "kafka message bus partitioning", "SOAP scaffolder generates wrong flows",
            "admin UI shows wrong job execution status", "hdfs sink file rollover", "rabbit binder dead letter queue",
            "OData scaffolder"]
SUGGEST = ["XD-3620", "XD-3751", "XD-3612", "APIKIT-2271", "XD-2525"]


def timed(fn):
    t = time.perf_counter()
    r = fn()
    return r, (time.perf_counter() - t) * 1000


def main():
    c = TestClient(app)
    spec = c.get("/openapi.json").json()
    ops = sorted(f"{m.upper()} {p}" for p, item in spec["paths"].items() for m in item)
    tags = sorted({t for item in spec["paths"].values() for op in item.values() for t in op.get("tags", [])})
    out = {"endpoints": len(ops), "categories": tags, "operations": ops}
    c.get("/api/v1/health")                                   # warm-up (index load)
    lat = {"search": [], "query": [], "suggest_all5": [], "chat": [], "context": [], "plan": [], "velocity": []}
    for q in SEARCHES:
        r, ms = timed(lambda: c.post("/api/v1/search", json={"query": q, "limit": 10}))
        assert r.status_code == 200
        lat["search"].append(ms)
        r, ms = timed(lambda: c.post("/api/v1/query", json={"query": f"open bugs about {q}"}))
        lat["query"].append(ms)
    for k in SUGGEST:
        r, ms = timed(lambda: c.post("/api/v1/suggest", json={"issue_key": k}))
        assert r.status_code == 200, r.text
        lat["suggest_all5"].append(ms)
        _, ms = timed(lambda: c.get(f"/api/v1/issues/{k}/context"))
        lat["context"].append(ms)
    for m in ["find issues about jdbc connection leaks", "suggest components for it", "what's blocking release 2.0 M1?",
              "set the priority of XD-3620 to Critical", "what is our velocity over the last 5 sprints?"]:
        r, ms = timed(lambda: c.post("/api/v1/chat", json={"message": m, "session_id": "bench"}))
        lat["chat"].append(ms)
        out.setdefault("chat_examples", []).append({"message": m, "intent": r.json()["intent"], "answer": r.json()["answer"][:300]})
    _, ms = timed(lambda: c.post("/api/v1/sprint/plan", json={"project_key": "XD"}))
    lat["plan"].append(ms)
    _, ms = timed(lambda: c.get("/api/v1/velocity/XD"))
    lat["velocity"].append(ms)
    pending = c.get("/api/v1/write/pending").json()
    out["chat_write_simulated"] = bool(pending) and all(p["simulated"] and not p["executed"] for p in pending)
    c.post("/api/v1/write/discard", json={})
    out["latency_ms"] = {k: {"n": len(v), "avg": round(statistics.mean(v), 1), "max": round(max(v), 1)} for k, v in lat.items() if v}
    out["targets"] = {"search_lt_2s": max(lat["search"]) < 2000 and max(lat["query"]) < 2000,
                      "suggest_lt_5s": max(lat["suggest_all5"]) < 5000}
    (ROOT / "results" / "api_benchmark.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k not in ("operations", "chat_examples")}, indent=2))
    for e in out["chat_examples"]:
        print(f"[{e['intent']}] {e['message']} -> {e['answer'][:160]!r}")


if __name__ == "__main__":
    main()
