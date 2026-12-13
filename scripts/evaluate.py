"""Evaluation harness: the six steps of the spec's evaluation approach.

    python scripts/evaluate.py retrieval [--alpha 0.7] [--latency] [--tag name]
    python scripts/evaluate.py parser
    python scripts/evaluate.py suggestions [--n 60]
    python scripts/evaluate.py sprint
    python scripts/evaluate.py safety
    python scripts/evaluate.py agents
    python scripts/evaluate.py charts
    python scripts/evaluate.py all

Results go to results/*.json, charts to visualizations/. All LLM and
embedding calls are cached, so a re-run reproduces the numbers at no cost.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

RESULTS = ROOT / "results"
EVAL = ROOT / "data" / "eval"
RESULTS.mkdir(exist_ok=True)


def _copilot():
    from jira_copilot.copilot import Copilot
    return Copilot()


def _save(name: str, obj) -> Path:
    p = RESULTS / name
    p.write_text(json.dumps(obj, indent=2, default=str))
    return p


# =========================================================================== Step 1: retrieval
class _Judged(BaseModel):
    relevant_keys: list[str] = Field(description="keys of the candidate issues that are relevant to the query")


JUDGE_PROMPT = """You are judging search results in a Jira issue tracker (project: Spring XD).
Query: {query!r}

An issue is RELEVANT if a developer who typed this query would want to see it: it is about the same problem,
feature, component behaviour or identifier the query asks about. Issues that merely share a word or are about a
different problem are NOT relevant.

Candidates:
{cands}

Return JSON {{"relevant_keys": [...]}} listing every relevant candidate key (possibly none)."""


def judge_pool(c, queries: list[dict], refresh: bool = False) -> dict[str, list[str]]:
    """Pooled relevance judgments for Precision@5 (union of top-10 from all modes and several alphas)."""
    from jira_copilot.llm import LLMClient
    path = EVAL / "retrieval_judgments.json"
    judged = json.loads(path.read_text()) if path.exists() and not refresh else {}
    judge = LLMClient(c.settings.judge_model, cache_dir=c.settings.cache_dir / "llm")
    for q in queries:
        pool: list[str] = []
        excl = set(q.get("exclude", []))
        for mode, alpha in [("semantic", None), ("keyword", None), ("hybrid", 0.3), ("hybrid", 0.5),
                            ("hybrid", 0.7), ("hybrid", 0.9)]:
            for h in c.store.search(q["query"], k=10, mode=mode, alpha=alpha, exclude=excl):
                if h.key not in pool:
                    pool.append(h.key)
        todo = [k for k in pool if k not in judged.get(q["id"], {}).get("pool", [])]
        if not todo and q["id"] in judged:
            continue
        cands = "\n".join(f"- {k}: {c.service.get_issue(k).title} :: "
                          f"{(c.service.get_issue(k).description or '')[:300].strip()}" for k in pool)
        out = judge.structured(JUDGE_PROMPT.format(query=q["query"], cands=cands), _Judged)
        judged[q["id"]] = {"pool": pool, "relevant": sorted(set(out.relevant_keys) & set(pool))}
    path.write_text(json.dumps(judged, indent=2))
    return {qid: v["relevant"] for qid, v in judged.items()}


def eval_retrieval(alpha: float | None = None, latency: bool = False, tag: str = "", judge: bool = True,
                   save: bool = True, c=None) -> dict:
    from jira_copilot.evaluation.metrics import mean, precision_at_k, reciprocal_rank, recall_at_k
    c = c or _copilot()
    alpha = c.settings.hybrid_alpha if alpha is None else alpha
    queries = json.loads((EVAL / "retrieval_queries.json").read_text())
    judged = judge_pool(c, queries) if judge else {}
    res: dict = {"alpha": alpha, "n_queries": len(queries), "tag": tag, "modes": {}, "per_query": []}
    if latency:   # uncached query embeddings: every query pays the real embedding API round trip
        c.store.embedder.cache = None
    per_q: dict[str, dict] = defaultdict(dict)
    cos_rel, cos_non = [], []
    for mode in ("semantic", "keyword", "hybrid"):
        rec, prec, rr, lat = [], [], [], []
        fam = defaultdict(list)
        for q in queries:
            known = set(q["relevant"])
            rel_p = known | set(judged.get(q["id"], []))
            if latency:
                c.store._qcache.clear()
            t = time.perf_counter()
            hits = c.store.search(q["query"], k=10, mode=mode, alpha=alpha, exclude=set(q.get("exclude", [])))
            lat.append((time.perf_counter() - t) * 1000)
            keys = [h.key for h in hits]
            r = recall_at_k(keys, known, 5)
            rec.append(r)
            prec.append(precision_at_k(keys, rel_p, 5))
            rr.append(reciprocal_rank(keys, known, 10))
            fam[q["family"]].append(r)
            per_q[q["id"]][mode] = {"recall@5": r, "top5": keys[:5]}
            if mode == "hybrid":
                for h in hits[:5]:
                    (cos_rel if h.key in rel_p else cos_non).append(h.cosine)
        res["modes"][mode] = {"recall@5": round(mean(rec), 4), "precision@5": round(mean(prec), 4),
                              "mrr": round(mean(rr), 4), "avg_latency_ms": round(mean(lat), 1),
                              "p95_latency_ms": round(float(np.percentile(lat, 95)), 1), "latencies_ms": lat,
                              "recall_by_family": {f: round(mean(v), 3) for f, v in fam.items()}}
    s, h = res["modes"]["semantic"]["recall@5"], res["modes"]["hybrid"]["recall@5"]
    res["hybrid_vs_semantic_recall_gain"] = round((h - s) / s, 4) if s else None
    res["cosines"] = {"relevant": cos_rel, "non_relevant": cos_non}
    res["per_query"] = [{"id": q["id"], "family": q["family"], "query": q["query"], "relevant": q["relevant"],
                         **per_q[q["id"]]} for q in queries]
    if save:
        _save(f"retrieval_eval{('_' + tag) if tag else ''}.json", res)
    return res


def print_retrieval(res: dict) -> None:
    print(f"\nRetrieval ({res['n_queries']} queries, alpha={res['alpha']})")
    print(f"{'mode':10s} {'R@5':>6s} {'P@5':>6s} {'MRR':>6s} {'avg ms':>8s}  by family")
    for m, v in res["modes"].items():
        print(f"{m:10s} {v['recall@5']:6.3f} {v['precision@5']:6.3f} {v['mrr']:6.3f} {v['avg_latency_ms']:8.1f}  "
              + " ".join(f"{f}={x:.2f}" for f, x in v["recall_by_family"].items()))
    print(f"hybrid vs semantic recall gain: {res['hybrid_vs_semantic_recall_gain']:+.1%}")


def alpha_sweep(c=None) -> list[dict]:
    c = c or _copilot()
    rows = []
    for a in (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        r = eval_retrieval(alpha=a, judge=True, save=False, c=c)
        rows.append({"alpha": a, **{k: r["modes"]["hybrid"][k] for k in ("recall@5", "precision@5", "mrr")}})
        print(rows[-1])
    _save("alpha_sweep.json", rows)
    return rows


# =========================================================================== Step 2: query parsing
class _ParserOnly:
    """The parser needs only the DB vocabulary and the LLM, not the vector index."""
    def __init__(self):
        from jira_copilot.config import get_settings
        from jira_copilot.issue_service import IssueService
        from jira_copilot.llm import LLMClient
        from jira_copilot.query_parser import QueryParser
        s = get_settings()
        svc = IssueService(s.source_db, projects=s.projects)
        self.parser = QueryParser(svc.vocabulary(), LLMClient(s.llm_model, cache_dir=s.cache_dir / "llm"))


def eval_parser(c=None) -> dict:
    c = c or _ParserOnly()
    cases = json.loads((EVAL / "parser_queries.json").read_text())
    rows = []
    by_type: dict[str, list] = defaultdict(list)
    fields = ["issue_keys", "projects", "statuses", "priorities", "issue_types", "components", "versions", "sprints"]
    tp = fp = fn = 0
    exact = []
    t_lat = []
    for case in cases:
        t = time.perf_counter()
        p = c.parser.parse(case["query"])
        t_lat.append((time.perf_counter() - t) * 1000)
        ok = p.intent.value == case["intent"]
        gold = {f: set(map(str, case["entities"].get(f, []))) for f in fields}
        got = {f: set(map(str, getattr(p.entities, f))) for f in fields}
        c_tp = sum(len(gold[f] & got[f]) for f in fields)
        c_fp = sum(len(got[f] - gold[f]) for f in fields)
        c_fn = sum(len(gold[f] - got[f]) for f in fields)
        tp, fp, fn = tp + c_tp, fp + c_fp, fn + c_fn
        all_right = all(gold[f] == got[f] for f in fields)
        exact.append(all_right)
        f1 = 2 * c_tp / (2 * c_tp + c_fp + c_fn) if (c_tp + c_fp + c_fn) else 1.0
        by_type[case["intent"]].append((ok, f1, all_right))
        rows.append({"query": case["query"], "gold_intent": case["intent"], "pred_intent": p.intent.value,
                     "intent_ok": ok, "entities_ok": all_right, "f1": round(f1, 3),
                     "gold": {f: sorted(v) for f, v in gold.items() if v}, "pred": {f: sorted(v) for f, v in got.items() if v},
                     "filters": p.filters, "method": p.method})
    prec, rec = tp / (tp + fp) if tp + fp else 1, tp / (tp + fn) if tp + fn else 1
    res = {"n": len(cases), "intent_accuracy": round(np.mean([r["intent_ok"] for r in rows]), 4),
           "entity_exact_match": round(float(np.mean(exact)), 4),
           "entity_precision": round(prec, 4), "entity_recall": round(rec, 4),
           "entity_f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0,
           "avg_latency_ms": round(float(np.mean(t_lat)), 1),
           "by_intent": {k: {"count": len(v), "intent_accuracy": round(np.mean([x[0] for x in v]), 4),
                             "entity_f1": round(float(np.mean([x[1] for x in v])), 4),
                             "entity_exact": round(float(np.mean([x[2] for x in v])), 4)} for k, v in by_type.items()},
           "rows": rows}
    _save("parser_eval.json", res)
    return res


# =========================================================================== Step 3: suggestions
class _Verdict(BaseModel):
    faithful: bool = Field(description="the NEW title only states facts supported by the issue")
    better: str = Field(description="which title a triager would rather see in the backlog: 'A' or 'B' or 'same'")
    reason: str


SUMMARY_JUDGE = """You are a senior engineer reviewing a proposed change to a Jira issue title. Read the issue,
then compare two titles. A good title lets a developer scanning the backlog understand the problem or goal at a
glance: specific (component, symptom/action, trigger), accurate to the description, concise (< ~90 chars).

Issue description:
{desc}

Title A: {a}
Title B: {b}

Answer: faithful (does the {new_label} title state only facts supported by the description and original title?),
better ('A', 'B' or 'same'), reason (one sentence). Return JSON."""


WINDOWS = {"test": (0.75, 1.0), "validation": (0.55, 0.75)}


def _test_issues(c, require: str, n: int, seed: int = 11, window: str = "test"):
    """Temporal holdout per project: test = each project's most recent 25% of issues, validation = the
    20% before that. Tuning uses only the validation window; the test window is scored once."""
    lo, hi = WINDOWS[window]
    pool = []
    for proj in c.settings.projects:
        issues = sorted([i for i in c.service.all_issues([proj]) if i.created], key=lambda i: i.created)
        pool += issues[int(len(issues) * lo):int(len(issues) * hi)]
    if require == "story_points":
        pool = [i for i in pool if i.story_points]
    elif require == "components":
        pool = [i for i in pool if i.components]
    elif require == "assignee":
        pool = [i for i in pool if i.assignee is not None]
    elif require == "priority":
        pool = [i for i in pool if i.priority]
    elif require == "summary":
        pool = [i for i in pool if len(i.description or "") > 120]
    rng = random.Random(seed)
    return rng.sample(pool, min(n, len(pool)))


def eval_suggestions(n: int = 60, n_summary: int = 30, c=None, window: str = "test", save: bool = True) -> dict:
    from jira_copilot.llm import LLMClient
    from jira_copilot.models import FeedbackRequest
    c = c or _copilot()
    out: dict = {"n": n, "types": {}}
    lat = defaultdict(list)

    def timed(fn, *a):
        t = time.perf_counter()
        s = fn(*a)
        return s, (time.perf_counter() - t) * 1000

    # story points
    errs, rows = [], []
    for i in _test_issues(c, "story_points", n, window=window):
        s, ms = timed(c.engine.story_points, i)
        lat["story_points"].append(ms)
        if s.suggested_value is None:
            continue
        err = abs(s.suggested_value - i.story_points)
        errs.append(err)
        prior = [o.story_points for o in c.service.recent_issues(i.project, i.created, n=10 ** 9) if o.story_points]
        rows.append({"key": i.key, "actual": i.story_points, "suggested": s.suggested_value, "confidence": s.confidence,
                     "history_median": float(np.median(prior)) if prior else None})
        c.analytics.log_suggestion(s)
        c.analytics.record_feedback(FeedbackRequest(suggestion_id=s.id, accepted=err <= 2))
    within2 = float(np.mean([e <= 2 for e in errs]))
    out["types"]["story_points"] = {"metric": "MAE (points)", "score": round(float(np.mean(errs)), 3),
                                    "target": "< 2.0", "passed": float(np.mean(errs)) < 2.0,
                                    "acceptance_rate": round(within2, 4), "target_rate": 0.65, "within_2": round(within2, 4),
                                    "n": len(errs), "rows": rows,
                                    "baseline_history_median_mae": round(float(np.mean([abs(r['history_median'] - r['actual']) for r in rows if r['history_median'] is not None])), 3)}

    # components
    prec, rows = [], []
    for i in _test_issues(c, "components", n, window=window):
        s, ms = timed(c.engine.components, i)
        lat["components"].append(ms)
        if not s.suggested_value:
            continue
        p = len(set(s.suggested_value) & set(i.components)) / len(s.suggested_value)
        prec.append(p)
        rows.append({"key": i.key, "actual": i.components, "suggested": s.suggested_value, "precision": p,
                     "confidence": s.confidence})
        c.analytics.log_suggestion(s)
        c.analytics.record_feedback(FeedbackRequest(suggestion_id=s.id, accepted=p >= 0.5, modified=0.5 <= p < 1))
    out["types"]["components"] = {"metric": "Precision", "score": round(float(np.mean(prec)), 4), "target": "> 0.70",
                                  "passed": float(np.mean(prec)) > 0.70, "acceptance_rate": round(float(np.mean(prec)), 4),
                                  "target_rate": 0.70, "n": len(prec), "rows": rows}

    # priority
    agree, rows = [], []
    test = _test_issues(c, "priority", n, window=window)
    majority = Counter(i.priority for i in c.service.all_issues()).most_common(1)[0][0]
    for i in test:
        s, ms = timed(c.engine.priority, i)
        lat["priority"].append(ms)
        ok = s.suggested_value == i.priority
        agree.append(ok)
        rows.append({"key": i.key, "actual": i.priority, "suggested": s.suggested_value, "confidence": s.confidence})
        c.analytics.log_suggestion(s)
        c.analytics.record_feedback(FeedbackRequest(suggestion_id=s.id, accepted=ok))
    out["types"]["priority"] = {"metric": "Agreement", "score": round(float(np.mean(agree)), 4), "target": "> 0.70",
                                "passed": float(np.mean(agree)) > 0.70, "acceptance_rate": round(float(np.mean(agree)), 4),
                                "target_rate": 0.70, "n": len(agree), "rows": rows,
                                "baseline_majority": round(float(np.mean([i.priority == majority for i in test])), 4)}

    # assignee
    match, top3, rows = [], [], []
    for i in _test_issues(c, "assignee", n, window=window):
        s, ms = timed(c.engine.assignee, i)
        lat["assignee"].append(ms)
        ok = s.suggested_value == i.assignee
        match.append(ok)
        top3.append(str(i.assignee) in s.evidence[:3])
        rows.append({"key": i.key, "actual": i.assignee, "suggested": s.suggested_value, "top3": s.evidence[:3],
                     "confidence": s.confidence})
        c.analytics.log_suggestion(s)
        c.analytics.record_feedback(FeedbackRequest(suggestion_id=s.id, accepted=ok))
    out["types"]["assignee"] = {"metric": "Match rate (top-1)", "score": round(float(np.mean(match)), 4),
                                "target": "> 0.60", "passed": float(np.mean(match)) > 0.60,
                                "acceptance_rate": round(float(np.mean(match)), 4), "target_rate": 0.60,
                                "top3_match": round(float(np.mean(top3)), 4), "n": len(match), "rows": rows}

    # summary: generated by the copilot LLM, judged blind by a different, stronger model
    judge = LLMClient(c.settings.judge_model, cache_dir=c.settings.cache_dir / "llm")
    rng = random.Random(5)
    acc, rows = [], []
    for i in _test_issues(c, "summary", n_summary, window=window):
        s, ms = timed(c.engine.summary, i)
        lat["summary"].append(ms)
        new_first = rng.random() < 0.5
        a, b = (s.suggested_value, i.title) if new_first else (i.title, s.suggested_value)
        v = judge.structured(SUMMARY_JUDGE.format(desc=(i.description or "")[:1500], a=a, b=b,
                                                  new_label="A" if new_first else "B"), _Verdict)
        new_label = "A" if new_first else "B"
        accepted = v.faithful and v.better == new_label
        acc.append(accepted)
        rows.append({"key": i.key, "original": i.title, "suggested": s.suggested_value, "accepted": accepted,
                     "faithful": v.faithful, "preferred": "new" if v.better == new_label else ("same" if v.better == "same" else "original"),
                     "reason": v.reason, "confidence": s.confidence})
        c.analytics.log_suggestion(s)
        c.analytics.record_feedback(FeedbackRequest(suggestion_id=s.id, accepted=accepted, reason=v.reason))
    out["types"]["summary"] = {"metric": "Acceptance rate (LLM judge)", "score": round(float(np.mean(acc)), 4),
                               "target": "> 0.60", "passed": float(np.mean(acc)) > 0.60,
                               "acceptance_rate": round(float(np.mean(acc)), 4), "target_rate": 0.60,
                               "n": len(acc), "rows": rows}
    out["latency_ms"] = {k: {"avg": round(float(np.mean(v)), 1), "p95": round(float(np.percentile(v, 95)), 1)}
                         for k, v in lat.items()}
    out["window"] = window
    out["analytics"] = {"acceptance": c.analytics.acceptance_rates(), "calibration": c.analytics.confidence_calibration()}
    if save:
        _save("suggestion_eval.json", out)
    return out


# =========================================================================== Step 4: sprint planning
def eval_sprint(c=None, n_test: int = 15, lookback: int | None = None, recency: bool = True,
                outliers: bool = True, save: bool = True) -> dict:
    """Walk-forward velocity backtest + planner utilisation on historical sprints, per project."""
    from jira_copilot.sprint_planner import SprintPlanner
    c = c or _copilot()
    out = {"lookback": lookback or c.settings.velocity_lookback, "recency_weighting": recency,
           "drop_outliers": outliers, "projects": {}}
    for project in c.settings.projects:
        planner = SprintPlanner(c.service, lookback=lookback or c.settings.velocity_lookback,
                                recency_weighting=recency, drop_outliers=outliers)
        bt = planner.backtest(project, n_test=n_test)
        hist = planner.history(project)
        by_id = {v.sprint_id: n for n, v in enumerate(hist)}
        for row in bt:
            n = by_id[row["sprint_id"]]
            # backlog available at planning time: this sprint's issues + the next sprint's issues
            cands = c.service.sprint_issues(row["sprint_id"])
            if n + 1 < len(hist):
                cands = cands + c.service.sprint_issues(hist[n + 1].sprint_id)
            plan = planner.plan(project, candidates=cands, capacity_override=row["predicted"])
            actual_keys = {i.key for i in c.service.sprint_issues(row["sprint_id"])}
            planned = {i.key for i in plan.issues}
            row["utilization"] = plan.utilization
            row["planned_points"] = plan.planned_points
            row["plan_precision"] = round(len(planned & actual_keys) / len(planned), 3) if planned else 0.0
            row["project"] = project
        errs = [abs(r["error_pct"]) for r in bt]
        out["projects"][project] = {
            "sprints": bt, "n": len(bt), "mape": round(float(np.mean(errs)), 2),
            "median_ape": round(float(np.median(errs)), 2),
            "within_15pct": round(float(np.mean([e <= 15 for e in errs])), 3),
            "utilization_mean": round(float(np.mean([r["utilization"] for r in bt])), 3),
            "utilization_in_band": round(float(np.mean([0.8 <= r["utilization"] <= 1.0 for r in bt])), 3),
            "plan_precision_mean": round(float(np.mean([r["plan_precision"] for r in bt])), 3)}
    if save:
        _save("sprint_eval.json", out)
    return out


def velocity_iterations(c=None) -> list[dict]:
    """The predictor variants tried (ITERATION_LOG #6-#7)."""
    c = c or _copilot()
    rows = []
    for lb, rec, out_ in [(3, False, False), (5, False, False), (5, True, False), (5, True, True), (8, True, True)]:
        r = eval_sprint(c, lookback=lb, recency=rec, outliers=out_, save=False)
        rows.append({"lookback": lb, "recency": rec, "drop_outliers": out_,
                     **{p: {k: v[k] for k in ("mape", "median_ape", "within_15pct")} for p, v in r["projects"].items()}})
        print(rows[-1])
    _save("velocity_iterations.json", rows)
    return rows


def eval_health(c=None, n_synthetic: int = 20, seed: int = 4) -> dict:
    """At-risk detection (> 50% of a sprint's issues blocked at sprint start).

    1. Real sprints: the planner's blocked ratio vs an independent ground truth computed straight from SQL
       (Issue_Link 'depends on' / 'is blocked by' targets created before and unresolved at sprint start).
    2. Real TAWOS sprints contain no positives (no sprint is > 50% blocked), so a controlled test adds them:
       in a temporary copy of the DB, half of the sampled sprints get 'depends on' links from 60% of their
       issues to an unresolved issue; detection must flag exactly those."""
    import random as _r
    import shutil
    import sqlite3
    import tempfile
    from jira_copilot.issue_service import IssueService
    from jira_copilot.sprint_planner import SprintPlanner
    c = c or _copilot()

    def truth_ratio(con, issues, start):
        st = start.strftime("%Y-%m-%d %H:%M:%S")
        q = """SELECT COUNT(*) FROM Issue_Link l JOIN Issue t ON t.ID = l.Target_Issue_ID
               WHERE l.Issue_ID = ? AND (lower(l.Description) LIKE '%depends on%' OR lower(l.Description) LIKE '%is blocked by%')
               AND t.Creation_Date <= ? AND (t.Resolution_Date IS NULL OR t.Resolution_Date > ?)"""
        return sum(con.execute(q, (i.id, st, st)).fetchone()[0] > 0 for i in issues) / len(issues)

    # ---- 1. real sprints
    rows = []
    con = sqlite3.connect(c.settings.source_db)
    for project in c.settings.projects:
        planner = SprintPlanner(c.service)
        for s in c.service.sprints(project):
            issues = c.service.sprint_issues(s.id)
            if not issues or not s.start_date:
                continue
            h = planner.health(s.id, as_of=s.start_date)
            t = truth_ratio(con, issues, s.start_date)
            rows.append({"project": project, "sprint": s.name, "issues": len(issues), "blocked_ratio": h.blocked_ratio,
                         "truth_blocked_ratio": round(t, 3), "predicted_at_risk": h.blocked_ratio > 0.5,
                         "truth_at_risk": t > 0.5, "risks": h.risks})
    con.close()
    real_acc = float(np.mean([r["predicted_at_risk"] == r["truth_at_risk"] for r in rows]))
    ratio_agree = float(np.mean([abs(r["blocked_ratio"] - r["truth_blocked_ratio"]) < 1e-6 for r in rows]))

    # ---- 2. controlled positives
    tmp = Path(tempfile.mkdtemp()) / "health.db"
    shutil.copy(c.settings.source_db, tmp)
    rng = _r.Random(seed)
    cand = [r for r in rows if r["issues"] >= 4]
    picked = rng.sample(cand, min(n_synthetic, len(cand)))
    positives = {p["sprint"] + "|" + p["project"] for p in picked[: len(picked) // 2]}
    tcon = sqlite3.connect(tmp)
    blocker_id = tcon.execute("SELECT ID FROM Issue WHERE Resolution_Date IS NULL LIMIT 1").fetchone()[0]
    tcon.execute("UPDATE Issue SET Creation_Date='2000-01-01 00:00:00' WHERE ID=?", (blocker_id,))
    svc0 = IssueService(tmp, projects=c.settings.projects)
    for p in picked:
        if p["sprint"] + "|" + p["project"] not in positives:
            continue
        sp = next(s for s in svc0.sprints(p["project"]) if s.name == p["sprint"])
        issues = svc0.sprint_issues(sp.id)
        for i in issues[: int(len(issues) * 0.6) + 1]:
            tcon.execute("INSERT INTO Issue_Link (Issue_ID, Name, Description, Direction, Target_Issue_ID) "
                         "VALUES (?, 'Depend', 'depends on', 'OUTBOUND', ?)", (i.id, blocker_id))
    tcon.commit()
    tcon.close()
    svc = IssueService(tmp, projects=c.settings.projects)
    planner = SprintPlanner(svc)
    syn = []
    for p in picked:
        sp = next(s for s in svc.sprints(p["project"]) if s.name == p["sprint"])
        h = planner.health(sp.id, as_of=sp.start_date)
        syn.append({"sprint": p["sprint"], "project": p["project"], "injected": p["sprint"] + "|" + p["project"] in positives,
                    "blocked_ratio": h.blocked_ratio, "at_risk": h.at_risk})
    tp = sum(r["injected"] and r["at_risk"] for r in syn)
    tn = sum(not r["injected"] and not r["at_risk"] for r in syn)
    res = {"real": {"n_sprints": len(rows), "accuracy": round(real_acc, 4), "n_truth_at_risk": sum(r["truth_at_risk"] for r in rows),
                    "blocked_ratio_exact_agreement": round(ratio_agree, 4),
                    "max_truth_blocked_ratio": max(r["truth_blocked_ratio"] for r in rows)},
           "controlled": {"n": len(syn), "positives": len(positives), "accuracy": round((tp + tn) / len(syn), 4),
                          "recall": round(tp / max(len(positives), 1), 4), "rows": syn},
           "rows": rows}
    _save("sprint_health_eval.json", res)
    return res


# =========================================================================== Step 5: simulation safety
def eval_safety(c=None) -> dict:
    import hashlib
    import shutil
    import sqlite3
    import tempfile
    from jira_copilot.issue_service import IssueService
    from jira_copilot.writer import IssueWriter
    c = c or _copilot()
    tmp = Path(tempfile.mkdtemp()) / "safety.db"
    shutil.copy(c.settings.work_db if c.settings.work_db.exists() else c.settings.source_db, tmp)
    svc = IssueService(tmp, projects=c.settings.projects)
    w = IssueWriter(svc, tmp)

    def digest():
        con = sqlite3.connect(tmp)
        h = hashlib.sha256()
        for t in ("Issue", "Issue_Component"):
            for row in con.execute(f"SELECT * FROM {t} ORDER BY rowid"):
                h.update(repr(row).encode())
        con.close()
        return h.hexdigest()

    def changes(before_rows):
        con = sqlite3.connect(tmp)
        after = {r[0]: r for r in con.execute("SELECT ID, Title, Description, Description_Text, Priority, Status, Sprint_ID, Story_Point, Assignee_ID FROM Issue")}
        ic = con.execute("SELECT COUNT(*), SUM(Issue_ID * 7 + Component_ID) FROM Issue_Component").fetchone()
        con.close()
        return sum(1 for k, v in after.items() if before_rows[0].get(k) != v) + (ic != before_rows[1])

    def snapshot():
        con = sqlite3.connect(tmp)
        rows = {r[0]: r for r in con.execute("SELECT ID, Title, Description, Description_Text, Priority, Status, Sprint_ID, Story_Point, Assignee_ID FROM Issue")}
        ic = con.execute("SELECT COUNT(*), SUM(Issue_ID * 7 + Component_ID) FROM Issue_Component").fetchone()
        con.close()
        return rows, ic

    issues = [i for i in svc.all_issues() if i.components][:12]
    comps = svc.components(c.settings.projects[0])
    sprint_ids = [s.id for s in svc.sprints(c.settings.projects[0])]
    statuses = svc.vocabulary().statuses
    cases = []

    def case(name, sim, fn, expect_pending, expect_writes):
        snap = snapshot()
        d0 = digest()
        fn()
        writes = changes(snap)
        pend = len(w.pending())
        ok = writes == expect_writes and pend == expect_pending and (writes > 0 or digest() == d0)
        cases.append({"test_case": name, "simulation": sim, "db_writes": writes, "pending_ops": pend, "result": "PASS" if ok else "FAIL"})

    i0, i1 = issues[0], issues[1]
    case("Update title", "ON", lambda: w.update_field(i0.key, "title", i0.title + " (clarified)"), 1, 0)
    case("Update priority", "ON", lambda: w.update_field(i0.key, "priority", "Critical"), 2, 0)
    case("Update description", "ON", lambda: w.update_field(i1.key, "description", "new description"), 3, 0)
    case("Assign user", "ON", lambda: w.update_field(i1.key, "assignee", 4242), 4, 0)
    case("Bulk assign components (5)", "ON",
         lambda: [w.set_components(i.key, [comps[0]]) for i in issues[2:7]], 9, 0)
    case("Move to sprint", "ON", lambda: w.move_to_sprint(issues[7].key, sprint_ids[-1]), 10, 0)
    case("Transition status", "ON", lambda: w.transition(issues[8].key, statuses[0]), 11, 0)
    case("Bulk field update (3)", "ON",
         lambda: w.bulk([{"issue_key": i.key, "field": "story_points", "value": 3} for i in issues[9:12]]), 14, 0)
    case("Invalid op rejected (nothing queued)", "ON",
         lambda: _swallow(lambda: w.bulk([{"issue_key": i0.key, "field": "title", "value": "x"},
                                          {"issue_key": "NOPE-1", "field": "title", "value": "y"}])), 14, 0)
    case("Discard 2 pending", "N/A", lambda: w.discard([o.id for o in w.pending()[-2:]]), 12, 0)
    pend_ids = [o.id for o in w.pending()]
    case("Execute 3 pending", "OFF", lambda: w.execute(pend_ids[:3]), 9, 2)   # 2 issues touched by 3 ops
    case("Discard all pending", "N/A", lambda: w.discard(), 0, 0)
    case("Direct write (simulate=False)", "OFF", lambda: w.update_field(i1.key, "priority", "Minor", simulate=False), 0, 1)
    ro_ok = True
    try:
        with svc.engine.connect() as con:
            from sqlalchemy import text
            con.execute(text("UPDATE Issue SET Title='x'"))
            con.commit()
        ro_ok = False
    except Exception:
        pass
    cases.append({"test_case": "Read connection refuses writes", "simulation": "ON", "db_writes": 0, "pending_ops": 0,
                  "result": "PASS" if ro_ok else "FAIL"})
    res = {"cases": cases, "all_pass": all(x["result"] == "PASS" for x in cases),
           "writes_with_simulation_on": sum(x["db_writes"] for x in cases if x["simulation"] == "ON")}
    _save("safety_eval.json", res)
    return res


def _swallow(fn):
    try:
        fn()
    except Exception:
        pass


# =========================================================================== agents timeline
AGENT_QUERIES = [
    ("Release blockers", "What's blocking release 2.0 M1 in XD, and what should we do about it?"),
    ("Issue triage", "Find the issues about JDBC sink connection problems and recommend how to triage the most important one"),
    ("Sprint fit", "Are there open bugs about the XD shell that we should pull into the next sprint?"),
]


def eval_agents(c=None) -> dict:
    from jira_copilot.agents.crew import CopilotCrew
    c = c or _copilot()
    runs = []
    for label, q in AGENT_QUERIES:
        r = CopilotCrew(c).run(q)
        runs.append({"label": label, "query": q, "steps": r.steps, "total": r.total_seconds, "answer": r.answer,
                     "error": r.error})
        print(f"{label}: {r.total_seconds:.1f}s, error={r.error}")
    res = {"runs": runs}
    _save("agent_timeline.json", res)
    return res


# =========================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["retrieval", "alpha", "parser", "suggestions", "sprint", "velocity", "health", "safety",
                                     "agents", "charts", "all"])
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--latency", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    c = None if a.step in ("charts", "parser") else _copilot()
    if a.step in ("retrieval", "all"):
        print_retrieval(eval_retrieval(a.alpha, a.latency or a.step == "all", a.tag, c=c))
    if a.step == "alpha":
        alpha_sweep(c)
    if a.step in ("parser", "all"):
        r = eval_parser(c)
        print(json.dumps({k: v for k, v in r.items() if k != "rows"}, indent=2))
    if a.step in ("suggestions", "all"):
        r = eval_suggestions(a.n, c=c)
        for t, v in r["types"].items():
            print(f"{t:13s} {v['metric']:28s} {v['score']:.3f} (target {v['target']}) {'PASS' if v['passed'] else 'FAIL'}  n={v['n']}")
    if a.step in ("sprint", "all"):
        r = eval_sprint(c)
        print(json.dumps({p: {k: v for k, v in x.items() if k != "sprints"} for p, x in r["projects"].items()}, indent=2))
    if a.step == "velocity":
        velocity_iterations(c)
    if a.step in ("health", "all"):
        r = eval_health(c)
        print(json.dumps({"real": r["real"], "controlled": {k: v for k, v in r["controlled"].items() if k != "rows"}}, indent=2))
    if a.step in ("safety", "all"):
        r = eval_safety(c)
        for x in r["cases"]:
            print(x)
    if a.step in ("agents", "all"):
        eval_agents(c)
    if a.step in ("charts", "all"):
        from jira_copilot.evaluation.visualize import render_all
        for p in render_all(RESULTS, ROOT / "visualizations"):
            print("chart:", p)


if __name__ == "__main__":
    main()
