"""FastAPI app: REST endpoints across nine categories (core, context, issues &
data, suggestions, sprints & planning, write operations, analytics,
documentation, system). OpenAPI docs are served at /docs and /openapi.json.

    uvicorn jira_copilot.api:app --reload
"""
from __future__ import annotations

import time
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel

from .models import (BulkWriteRequest, ChatRequest, ComponentWriteRequest, FeedbackRequest, MoveSprintRequest,
                     QueryRequest, ReleaseNotesRequest, SprintPlanRequest, SuggestionType, SuggestRequest, SyncRequest,
                     TeamMember, TransitionRequest, WriteRequest)
from .writer import WriteError

app = FastAPI(title="Jira Copilot API", version="1.0.0",
              description="Multi-agent Jira copilot over the TAWOS dataset: hybrid RAG search, context assembly, "
                          "AI suggestions, sprint planning, and simulation-first write operations.")
r = APIRouter(prefix="/api/v1")


@lru_cache
def _default_copilot():
    from .copilot import Copilot
    return Copilot()


def get_copilot():
    return _default_copilot()


def _issue_or_404(c, key: str, **kw):
    issue = c.service.get_issue(key, **kw)
    if issue is None:
        raise HTTPException(404, f"issue {key} not found")
    return issue


def _write(fn):
    try:
        return fn()
    except WriteError as exc:
        raise HTTPException(400, str(exc)) from exc


# ============================================================ core
@r.post("/chat", tags=["core"])
def chat(req: ChatRequest, c=Depends(get_copilot)):
    """Conversational endpoint: intent detection -> the right service; remembers context per session_id."""
    return c.chat(req.message, req.session_id)


@r.post("/query", tags=["core"])
def query(req: QueryRequest, c=Depends(get_copilot)):
    """Parse a natural-language query into intent/entities/filters, then run the structured search."""
    t = time.perf_counter()
    parsed = c.parser.parse(req.query)
    filters = {**parsed.filters, **req.filters}
    hits = c.search(parsed.entities.text or req.query, k=req.limit, mode=req.mode, filters=filters)
    return {"parsed": parsed.model_dump(), "results": [h.model_dump() for h in hits],
            "latency_ms": round((time.perf_counter() - t) * 1000, 1)}


@r.post("/search", tags=["core"])
def search(req: QueryRequest, c=Depends(get_copilot)):
    """Hybrid (default), semantic or keyword search with metadata filters."""
    t = time.perf_counter()
    hits = c.search(req.query, k=req.limit, mode=req.mode, filters=req.filters)
    return {"results": [h.model_dump() for h in hits], "mode": req.mode,
            "latency_ms": round((time.perf_counter() - t) * 1000, 1)}


@r.get("/search", tags=["core"])
def search_get(q: str, limit: int = Query(10, ge=1, le=100), mode: str = "hybrid", status: str | None = None,
               priority: str | None = None, issue_type: str | None = None, component: str | None = None,
               assignee: int | None = None, sprint_id: int | None = None, c=Depends(get_copilot)):
    filters = {k: v for k, v in dict(status=status, priority=priority, issue_type=issue_type, components=component,
                                     assignee=assignee, sprint_id=sprint_id).items() if v is not None}
    return {"results": [h.model_dump() for h in c.search(q, k=limit, mode=mode, filters=filters)]}


@r.post("/parse", tags=["core"])
def parse(req: ChatRequest, c=Depends(get_copilot)):
    """Intent + entities + structured query (filters and equivalent SQL) without executing anything."""
    return c.parser.parse(req.message).model_dump()


@r.post("/crew", tags=["core"])
def crew(req: ChatRequest, c=Depends(get_copilot)):
    """Run the 5-agent CrewAI crew (Retrieval -> Context -> Suggestion -> Sprint Planner -> Documentation)."""
    from .agents.crew import CopilotCrew
    run = CopilotCrew(c).run(req.message)
    return {"answer": run.answer, "steps": run.steps, "total_seconds": run.total_seconds, "error": run.error}


# ============================================================ context
@r.get("/issues/{key}/context", tags=["context"])
def issue_context(key: str, c=Depends(get_copilot)):
    _issue_or_404(c, key)
    return c.context.build(key).model_dump()


@r.get("/issues/{key}/links", tags=["context"])
def issue_links(key: str, c=Depends(get_copilot)):
    _issue_or_404(c, key)
    return [l.model_dump() for l in c.service.links(key)]


@r.get("/issues/{key}/comments", tags=["context"])
def issue_comments(key: str, c=Depends(get_copilot)):
    return [x.model_dump() for x in _issue_or_404(c, key, with_comments=True).comments]


@r.get("/issues/{key}/history", tags=["context"])
def issue_history(key: str, c=Depends(get_copilot)):
    _issue_or_404(c, key)
    return c.service.status_history(key)


@r.get("/issues/{key}/similar", tags=["context"])
def issue_similar(key: str, k: int = Query(5, ge=1, le=50), c=Depends(get_copilot)):
    issue = _issue_or_404(c, key)
    return [{"key": n.key, "title": n.title, "similarity": round(s, 4), "story_points": n.story_points,
             "components": n.components} for n, s in c.engine.neighbours(issue, k)]


# ============================================================ issues & data
@r.get("/issues/{key}", tags=["issues"])
def get_issue(key: str, c=Depends(get_copilot)):
    return _issue_or_404(c, key).model_dump()


@r.get("/issues", tags=["issues"])
def list_issues(project: str | None = None, status: str | None = None, priority: str | None = None,
                issue_type: str | None = None, component: str | None = None, assignee: int | None = None,
                sprint_id: int | None = None, limit: int = Query(50, ge=1, le=500), c=Depends(get_copilot)):
    """Structured issue listing with metadata filters (SQL over TAWOS)."""
    filters = {k: v for k, v in dict(project=project, status=status, priority=priority, issue_type=issue_type,
                                     component=component, assignee=assignee, sprint_id=sprint_id).items() if v is not None}
    return [i.model_dump(exclude={"description", "comments"}) for i in c.service.find_issues(filters, limit)]


@r.get("/projects", tags=["issues"])
def projects(c=Depends(get_copilot)):
    return c.service.projects()


@r.get("/projects/{project}/components", tags=["issues"])
def components(project: str, c=Depends(get_copilot)):
    return c.service.components(project)


@r.get("/projects/{project}/versions", tags=["issues"])
def versions(project: str, c=Depends(get_copilot)):
    return c.service.versions(project)


@r.get("/users/{user_id}/workload", tags=["issues"])
def workload(user_id: int, c=Depends(get_copilot)):
    return c.service.user_workload(user_id)


@r.post("/sync", tags=["issues"])
def sync(req: SyncRequest, c=Depends(get_copilot)):
    """(Re)index a project's issues into ChromaDB. Embeddings are cached, so re-syncing is cheap."""
    issues = c.service.all_issues([req.project_key])[: req.max_results]
    if not issues:
        raise HTTPException(404, f"no issues for project {req.project_key}")
    new = c.store.index(c.service.all_issues())
    return {"project": req.project_key, "issues": len(issues), "newly_indexed": new, "index_size": len(c.store.keys)}


@r.get("/stats", tags=["issues"])
def stats(c=Depends(get_copilot)):
    return {**c.service.stats(), "indexed": len(c.store.keys)}


# ============================================================ suggestions
@r.post("/suggest", tags=["suggestions"])
def suggest(req: SuggestRequest, c=Depends(get_copilot)):
    """AI suggestions (summary, components, priority, story_points, assignee), each with a confidence score."""
    _issue_or_404(c, req.issue_key)
    t = time.perf_counter()
    sug = c.suggest(req.issue_key, req.suggestion_types)
    return {"suggestions": [s.model_dump() for s in sug], "latency_ms": round((time.perf_counter() - t) * 1000, 1)}


@r.post("/suggest/{suggestion_type}/{key}", tags=["suggestions"])
def suggest_one(suggestion_type: SuggestionType, key: str, c=Depends(get_copilot)):
    _issue_or_404(c, key)
    return [s.model_dump() for s in c.suggest(key, [suggestion_type])]


@r.get("/suggestions", tags=["suggestions"])
def list_suggestions(issue_key: str | None = None, limit: int = 100, c=Depends(get_copilot)):
    return [s.model_dump() for s in c.analytics.list_suggestions(issue_key, limit)]


@r.get("/suggestions/{suggestion_id}", tags=["suggestions"])
def get_suggestion(suggestion_id: str, c=Depends(get_copilot)):
    s = c.analytics.get_suggestion(suggestion_id)
    if s is None:
        raise HTTPException(404, "suggestion not found")
    return s.model_dump()


# ============================================================ sprints & planning
@r.get("/sprints", tags=["sprints"])
def sprints(project: str, state: str | None = None, c=Depends(get_copilot)):
    return [s.model_dump() for s in c.service.sprints(project) if state is None or (s.state or "").lower() == state.lower()]


@r.get("/sprints/{sprint_id}", tags=["sprints"])
def sprint(sprint_id: int, c=Depends(get_copilot)):
    s = c.service.get_sprint(sprint_id)
    if s is None:
        raise HTTPException(404, "sprint not found")
    return {**s.model_dump(), "velocity": c.planner.sprint_velocity(s).model_dump()}


@r.get("/sprints/{sprint_id}/issues", tags=["sprints"])
def sprint_issues(sprint_id: int, c=Depends(get_copilot)):
    return [i.model_dump(exclude={"description", "comments"}) for i in c.service.sprint_issues(sprint_id)]


@r.get("/sprints/{sprint_id}/health", tags=["sprints"])
def sprint_health(sprint_id: int, c=Depends(get_copilot)):
    if c.service.get_sprint(sprint_id) is None:
        raise HTTPException(404, "sprint not found")
    return c.planner.health(sprint_id).model_dump()


@r.get("/velocity/{project}", tags=["sprints"])
def velocity(project: str, lookback: int | None = None, c=Depends(get_copilot)):
    if lookback:
        from .sprint_planner import SprintPlanner
        return SprintPlanner(c.service, lookback=lookback).velocity_report(project).model_dump()
    return c.planner.velocity_report(project).model_dump()


@r.post("/sprint/plan", tags=["sprints"])
def plan_sprint(req: SprintPlanRequest, c=Depends(get_copilot)):
    """Recommend a sprint composition at 80-100% of capacity (team capacity, or predicted velocity)."""
    cands = None
    if req.candidate_keys:
        cands = [_issue_or_404(c, k) for k in req.candidate_keys]
    return c.planner.plan(req.project_key, req.team_members or None, cands, req.capacity_override).model_dump()


class CapacityRequest(BaseModel):
    team_members: list[TeamMember]


@r.post("/sprint/capacity", tags=["sprints"])
def capacity(req: CapacityRequest, c=Depends(get_copilot)):
    return {"total_capacity": c.planner.capacity(req.team_members),
            "members": [{"id": m.id, "effective": m.capacity * m.availability} for m in req.team_members]}


# ============================================================ write operations (simulation by default)
@r.post("/write/update", tags=["write"])
def write_update(req: WriteRequest, c=Depends(get_copilot)):
    if req.field is None:
        raise HTTPException(422, "field is required")
    return _write(lambda: c.writer.update_field(req.issue_key, req.field, req.value, simulate=req.simulate)).model_dump()


@r.post("/write/components", tags=["write"])
def write_components(req: ComponentWriteRequest, c=Depends(get_copilot)):
    return _write(lambda: c.writer.set_components(req.issue_key, req.components, simulate=req.simulate)).model_dump()


@r.post("/write/move-sprint", tags=["write"])
def write_move(req: MoveSprintRequest, c=Depends(get_copilot)):
    return _write(lambda: c.writer.move_to_sprint(req.issue_key, req.sprint_id, simulate=req.simulate)).model_dump()


@r.post("/write/transition", tags=["write"])
def write_transition(req: TransitionRequest, c=Depends(get_copilot)):
    return _write(lambda: c.writer.transition(req.issue_key, req.status, simulate=req.simulate)).model_dump()


@r.post("/write/bulk", tags=["write"])
def write_bulk(req: BulkWriteRequest, c=Depends(get_copilot)):
    ops = [{"issue_key": w.issue_key, "field": w.field, "value": w.value} for w in req.operations]
    return [o.model_dump() for o in _write(lambda: c.writer.bulk(ops, simulate=req.simulate))]


@r.get("/write/pending", tags=["write"])
def write_pending(c=Depends(get_copilot)):
    return [o.model_dump() for o in c.writer.pending()]


class OpIds(BaseModel):
    operation_ids: list[str] | None = None


@r.post("/write/execute", tags=["write"])
def write_execute(req: OpIds, c=Depends(get_copilot)):
    """Apply pending operations (all, or the given ids) to the working database in one transaction."""
    return [o.model_dump() for o in c.writer.execute(req.operation_ids)]


@r.post("/write/discard", tags=["write"])
def write_discard(req: OpIds, c=Depends(get_copilot)):
    return {"discarded": c.writer.discard(req.operation_ids)}


@r.get("/write/history", tags=["write"])
def write_history(limit: int = 100, c=Depends(get_copilot)):
    return [o.model_dump() for o in c.writer.history(limit)]


# ============================================================ analytics
@r.post("/feedback", tags=["analytics"])
def feedback(req: FeedbackRequest, c=Depends(get_copilot)):
    try:
        return c.analytics.record_feedback(req).model_dump()
    except KeyError:
        raise HTTPException(404, "suggestion not found") from None


@r.get("/analytics/acceptance", tags=["analytics"])
def acceptance(c=Depends(get_copilot)):
    return c.analytics.acceptance_rates()


@r.get("/analytics/quality", tags=["analytics"])
def quality(c=Depends(get_copilot)):
    return c.analytics.quality_metrics()


@r.get("/analytics/calibration", tags=["analytics"])
def calibration(c=Depends(get_copilot)):
    return c.analytics.confidence_calibration()


# ============================================================ documentation
@r.post("/docs/release-notes", tags=["documentation"])
def release_notes(req: ReleaseNotesRequest, c=Depends(get_copilot)):
    return c.docs.release_notes(req.project_key, req.version, use_llm=req.use_llm).model_dump()


@r.get("/releases/{project}/{version}/blocking", tags=["documentation"])
def release_blocking(project: str, version: str, c=Depends(get_copilot)):
    """What's blocking release X? Unresolved issues targeted at the version and their blockers."""
    return c.docs.blocking(project, version).model_dump()


# ============================================================ system
@r.get("/health", tags=["system"])
def health(c=Depends(get_copilot)) -> dict[str, Any]:
    return {"status": "ok", "indexed": len(c.store.keys), "llm": getattr(c.llm, "model", None),
            "simulation_default": c.settings.simulate_by_default, "pending_operations": len(c.writer.pending())}


app.include_router(r)
