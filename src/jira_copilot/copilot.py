"""Copilot: wires the core services together and implements chat.

The chat path is the fast, deterministic route (parse -> one service call ->
formatted answer). The CrewAI crew (agents/crew.py) is the deep route for
complex questions, where the agents collaborate across several steps.

Conversational context: each session remembers the issue keys, project and
version from earlier turns, so "what about its components?" after a question
about XD-1234 resolves to XD-1234."""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from .analytics import Analytics
from .config import Settings, get_settings
from .context import ContextBuilder
from .documentation import DocumentationService
from .issue_service import IssueService
from .llm import LLMClient, LLMError
from .models import Intent, ParsedQuery, Suggestion, SuggestionType
from .query_parser import QueryParser
from .sprint_planner import SprintPlanner
from .suggestions import SuggestionEngine
from .vector_store import VectorStore
from .writer import IssueWriter, WriteError

log = logging.getLogger(__name__)
PRONOUN = re.compile(r"\b(it|its|this( issue)?|that( issue| one)?|the same( issue)?)\b", re.I)


class _WriteSpec(BaseModel):
    action: str = Field(description="one of: update_field, transition, set_components, move_to_sprint, none")
    field: str | None = Field(None, description="for update_field: title, description, priority, assignee, story_points")
    value: Any = Field(None, description="new value (status name for transition, list for set_components, sprint id for move_to_sprint)")


@dataclass
class Session:
    issue_keys: list[str] = field(default_factory=list)
    project: str | None = None
    version: str | None = None
    history: list[dict] = field(default_factory=list)


class Copilot:
    def __init__(self, settings: Settings | None = None, service: IssueService | None = None, store: VectorStore | None = None,
                 llm=None, embedder=None, analytics: Analytics | None = None, writer: IssueWriter | None = None):
        self.settings = s = settings or get_settings()
        self.service = service or IssueService(s.work_db if s.work_db.exists() else s.source_db, projects=s.projects)
        if store is None:
            from .embeddings import OpenAIEmbedder
            embedder = embedder or OpenAIEmbedder(s.embedding_model, cache_path=s.cache_dir / "embeddings.sqlite")
            store = VectorStore(embedder, s.chroma_dir, s.collection, alpha=s.hybrid_alpha, candidate_k=s.candidate_k,
                                doc_max_chars=s.doc_max_chars)
            if not store.keys:
                store.index(self.service.all_issues())
        self.store = store
        self.llm = llm if llm is not None else LLMClient(s.llm_model, cache_dir=s.cache_dir / "llm")
        self.parser = QueryParser(self.service.vocabulary(), self.llm)
        self.engine = SuggestionEngine(self.service, self.store, self.llm, s)
        self.planner = SprintPlanner(self.service, lookback=s.velocity_lookback, default_capacity=s.default_capacity)
        self.context = ContextBuilder(self.service)
        self.docs = DocumentationService(self.service, self.llm)
        self.analytics = analytics or Analytics(s.cache_dir.parent / "analytics.db")
        self.writer = writer or IssueWriter(self.service, s.work_db, s.cache_dir.parent / "pending_ops.db")
        self.sessions: dict[str, Session] = {}

    # ------------------------------------------------------------------ suggestions (logged)
    def suggest(self, key: str, types: list[SuggestionType] | None = None) -> list[Suggestion]:
        return [self.analytics.log_suggestion(s) for s in self.engine.suggest(key, types)]

    # ------------------------------------------------------------------ search
    def search(self, query: str, k: int = 10, mode: str = "hybrid", filters: dict | None = None):
        filters = dict(filters or {})
        not_in = filters.pop("status_not_in", None)
        if not_in:
            statuses = [x for x in self.service.vocabulary().statuses if x not in not_in]
            filters["status"] = statuses
        t = time.perf_counter()
        hits = self.store.search(query, k=k, mode=mode, filters=filters)
        self.analytics.log_query(f"search:{mode}", query, (time.perf_counter() - t) * 1000)
        return hits

    # ------------------------------------------------------------------ chat
    def _resolve(self, parsed: ParsedQuery, sess: Session) -> ParsedQuery:
        e = parsed.entities
        if not e.issue_keys and sess.issue_keys and (PRONOUN.search(parsed.query) or parsed.intent in (Intent.suggest, Intent.write)):
            e.issue_keys = sess.issue_keys[:1]
        if not e.projects and sess.project:
            e.projects = [sess.project]
        if not e.versions and sess.version and parsed.intent == Intent.analyze:
            e.versions = [sess.version]
        return parsed

    def _write_spec(self, message: str) -> _WriteSpec:
        m = message.lower()
        if (x := re.search(r"\bsprint\s*#?\s*(\d+)", m)) and re.search(r"\b(move|put|add)\b", m):
            return _WriteSpec(action="move_to_sprint", value=int(x.group(1)))
        if (x := re.search(r"\b(?:to|as)\s+(blocker|critical|major|minor|trivial)\b", m)) and "priority" in m:
            return _WriteSpec(action="update_field", field="priority", value=x.group(1).capitalize())
        if (x := re.search(r"\b(?:assign|reassign)\b.*\buser\s*#?\s*(\d+)", m)):
            return _WriteSpec(action="update_field", field="assignee", value=int(x.group(1)))
        if (x := re.search(r"\b(\d+(?:\.\d+)?)\s*(?:story\s*)?points?\b", m)) and re.search(r"\b(set|estimate|change|update)\b", m):
            return _WriteSpec(action="update_field", field="story_points", value=float(x.group(1)))
        statuses = {s.lower(): s for s in self.service.vocabulary().statuses}
        if (x := re.search(r"\b(?:transition|move|mark|set status of)\b.*\b(?:to|as)\s+([a-z ]+?)\s*$", m)) and x.group(1).strip() in statuses:
            return _WriteSpec(action="transition", value=statuses[x.group(1).strip()])
        if re.search(r"\bclose\b", m) and "Closed" in statuses.values():
            return _WriteSpec(action="transition", value="Closed")
        if re.search(r"\breopen\b", m) and "Reopened" in statuses.values():
            return _WriteSpec(action="transition", value="Reopened")
        if self.llm is not None:
            try:
                return self.llm.structured(f"Extract the single write operation requested in this Jira command: "
                                           f"{message!r}. Valid statuses: {sorted(statuses.values())}.", _WriteSpec)
            except LLMError:
                pass
        return _WriteSpec(action="none")

    def chat(self, message: str, session_id: str = "default") -> dict:
        t0 = time.perf_counter()
        sess = self.sessions.setdefault(session_id, Session())
        parsed = self._resolve(self.parser.parse(message), sess)
        e = parsed.entities
        out: dict[str, Any] = {"intent": parsed.intent.value, "entities": e.model_dump(), "filters": parsed.filters}
        try:
            out.update(self._dispatch(parsed, message))
        except (KeyError, WriteError, ValueError) as exc:
            out["answer"] = f"I couldn't complete that: {exc}"
        if e.issue_keys:
            sess.issue_keys = e.issue_keys + [k for k in sess.issue_keys if k not in e.issue_keys]
        elif out.get("results"):
            sess.issue_keys = [r["key"] for r in out["results"][:3]]
        sess.project = (e.projects or [sess.project])[0]
        sess.version = (e.versions or [sess.version])[0]
        sess.history.append({"message": message, "intent": parsed.intent.value, "answer": out.get("answer", "")[:500]})
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        self.analytics.log_query("chat", message, out["latency_ms"], parsed.intent.value)
        return out

    def _dispatch(self, p: ParsedQuery, message: str) -> dict:
        e = p.entities
        project = (e.projects or [self.settings.projects[0]])[0]
        if p.intent == Intent.search:
            if e.issue_keys and not e.text.strip():
                ctxs = [self.context.build(k) for k in e.issue_keys[:3] if self.service.get_issue(k)]
                return {"answer": "\n".join(c.summary for c in ctxs) or "No such issue.",
                        "results": [{"key": c.issue.key, "title": c.issue.title} for c in ctxs]}
            hits = self.search(e.text or message, k=10, filters=p.filters)
            lines = [f"{h.key} [{h.status}] {h.title}" for h in hits]
            return {"answer": f"Found {len(hits)} issues:\n" + "\n".join(lines), "results": [h.model_dump() for h in hits]}
        if p.intent == Intent.suggest:
            if not e.issue_keys:
                return {"answer": "Which issue? Give me an issue key like XD-1234."}
            types = _types_from_text(message)
            sug = self.suggest(e.issue_keys[0], types)
            lines = [f"{s.suggestion_type.value}: {s.original_value!r} -> {s.suggested_value!r} (confidence {s.confidence:.2f})"
                     for s in sug]
            return {"answer": "\n".join(lines), "suggestions": [s.model_dump() for s in sug]}
        if p.intent == Intent.plan:
            plan = self.planner.plan(project)
            return {"answer": f"Planned {plan.planned_points:.0f}/{plan.capacity:.0f} points ({plan.utilization:.0%}) "
                              f"across {len(plan.issues)} issues.", "plan": plan.model_dump()}
        if p.intent == Intent.write:
            if not e.issue_keys:
                return {"answer": "Which issue should I change?"}
            spec = self._write_spec(message)
            key = e.issue_keys[0]
            if spec.action == "update_field" and spec.field:
                op = self.writer.update_field(key, spec.field, spec.value, simulate=True)
            elif spec.action == "transition":
                op = self.writer.transition(key, spec.value, simulate=True)
            elif spec.action == "move_to_sprint":
                op = self.writer.move_to_sprint(key, int(spec.value), simulate=True)
            elif spec.action == "set_components":
                op = self.writer.set_components(key, list(spec.value), simulate=True)
            else:
                return {"answer": "I couldn't tell what to change."}
            return {"answer": f"Simulated: {op.issue_key}.{op.field}: {op.old_value!r} -> {op.new_value!r}. "
                              f"Review it at /api/v1/write/pending and execute to apply.", "operation": op.model_dump()}
        # analyze
        low = message.lower()
        if "release note" in low and e.versions:
            notes = self.docs.release_notes(project, e.versions[0])
            return {"answer": notes.markdown, "release_notes": notes.model_dump()}
        if re.search(r"block", low) and e.versions:
            rep = self.docs.blocking(project, e.versions[0])
            return {"answer": rep.summary, "blocking": rep.model_dump()}
        if re.search(r"health|risk", low) and e.sprints:
            sprint = self.service.find_sprint(project, e.sprints[0])
            if sprint:
                h = self.planner.health(sprint.id)
                return {"answer": f"{h.sprint_name}: {'AT RISK' if h.at_risk else 'healthy'}; " + ("; ".join(h.risks) or "no risks"),
                        "health": h.model_dump()}
        if re.search(r"block", low) and e.issue_keys:
            ctx = self.context.build(e.issue_keys[0])
            return {"answer": f"{ctx.issue.key} is blocked by: {', '.join(ctx.blockers) or 'nothing unresolved'}"}
        rep = self.planner.velocity_report(project)
        return {"answer": f"{project} velocity: average {rep.average_velocity:.1f} pts over the last {len(rep.sprints)} sprints, "
                          f"predicted next {rep.predicted_velocity:.1f}, trend {rep.trend}.", "velocity": rep.model_dump()}


def _types_from_text(text: str) -> list[SuggestionType] | None:
    t = text.lower()
    found = []
    if re.search(r"summary|title|rewrite|reword", t):
        found.append(SuggestionType.summary)
    if re.search(r"component", t):
        found.append(SuggestionType.components)
    if re.search(r"priority|urgent", t):
        found.append(SuggestionType.priority)
    if re.search(r"point|estimate|size", t):
        found.append(SuggestionType.story_points)
    if re.search(r"assign|who should|owner", t):
        found.append(SuggestionType.assignee)
    return found or None
