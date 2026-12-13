"""The five CrewAI agents, their tools and the sequential crew.

Retrieval -> Context -> Suggestion -> Sprint Planner -> Documentation

Each agent has a role, goal, backstory and its own tools. The tools are thin
wrappers over the core services and return compact JSON, so the LLM reasons
over facts from TAWOS rather than inventing them. Tasks run with
Process.sequential, and every task lists the earlier tasks as `context`, so
its agent receives their outputs (e.g. the Context agent gets the Retrieval
agent's issue keys).

Per-agent wall-clock time is recorded through task callbacks, for the agent
execution timeline chart.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

AGENT_SPECS = {
    "Retrieval": dict(
        role="Retrieval Expert",
        goal="Find the Jira issues most relevant to the user's request using hybrid (semantic + keyword) search "
             "and structured filters.",
        backstory="You have indexed every issue in the TAWOS Jira projects. You know semantic search catches "
                  "paraphrases ('login' ~ 'authentication') while keyword search catches exact identifiers, so you "
                  "always use hybrid search and add filters for status, type, priority or component when the "
                  "request implies them."),
    "Context": dict(
        role="Context Analyst",
        goal="Assemble deep context for the retrieved issues: links (blockers, duplicates), components, sprint, "
             "comments and development info.",
        backstory="You are the team's institutional memory. Before anyone acts on an issue you pull in what it "
                  "depends on, what duplicates it, which sprint it sits in and whether a pull request exists."),
    "Suggestion": dict(
        role="Issue Quality Advisor",
        goal="Recommend concrete improvements for the issues in focus: clearer summary, components, priority, "
             "story points and assignee, each with a confidence score.",
        backstory="You are a senior triager. Your estimates and recommendations are grounded in how the team "
                  "handled similar issues in the past, and you say how confident you are."),
    "Sprint Planner": dict(
        role="Sprint Planner",
        goal="Relate the work to sprint planning: velocity, capacity, sprint health, and whether the issues fit "
             "in the next sprint.",
        backstory="You are an agile coach who plans with data: historical velocity, capacity and risk signals "
                  "(blocked work, unestimated work, overloaded people)."),
    "Documentation": dict(
        role="Technical Writer",
        goal="Write the final answer for the user: a concise, well-structured response that cites issue keys, "
             "and release notes when asked.",
        backstory="You turn the team's findings into clear documentation. You never invent issue keys or facts "
                  "that are not in the previous agents' outputs."),
}


@dataclass
class CrewRun:
    query: str
    answer: str
    steps: list[dict] = field(default_factory=list)   # {"agent", "start", "end", "output"}
    total_seconds: float = 0.0
    error: str | None = None


def _j(obj) -> str:
    return json.dumps(obj, default=str)[:6000]


class CopilotCrew:
    def __init__(self, copilot, llm_model: str | None = None, verbose: bool = False):
        self.copilot = copilot                  # jira_copilot.copilot.Copilot (services)
        self.llm_model = llm_model or copilot.settings.llm_model
        self.verbose = verbose

    # ------------------------------------------------------------------ tools
    def _tools(self) -> dict[str, list]:
        from crewai.tools import tool
        c = self.copilot

        @tool("hybrid_search")
        def hybrid_search(query: str, status: str = "", issue_type: str = "", priority: str = "", limit: int = 8) -> str:
            """Hybrid semantic+keyword search over Jira issues. Optional filters: status, issue_type, priority
            (exact values like 'Bug', 'Major'; prefix status with '!' to exclude). Returns key, title, score."""
            filters = {k: v for k, v in {"status": status, "issue_type": issue_type, "priority": priority}.items() if v}
            hits = c.store.search(query, k=int(limit), filters=filters)
            return _j([{"key": h.key, "title": h.title, "status": h.status, "type": h.issue_type,
                        "priority": h.priority, "score": h.score} for h in hits])

        @tool("parse_query")
        def parse_query(query: str) -> str:
            """Parse a natural-language request into intent, entities (issue keys, versions, statuses...) and filters."""
            p = c.parser.parse(query)
            return _j({"intent": p.intent, "entities": p.entities.model_dump(), "filters": p.filters})

        @tool("issue_context")
        def issue_context(issue_key: str) -> str:
            """Full context for one issue key: links, blockers, duplicates, components, sprint, comments, PR."""
            try:
                ctx = c.context.build(issue_key)
            except KeyError:
                return f"unknown issue {issue_key}"
            return _j({"summary": ctx.summary, "blockers": ctx.blockers, "duplicates": ctx.duplicates,
                       "links": [l.model_dump() for l in ctx.linked_issues[:10]],
                       "comments": [x.body[:300] for x in ctx.comments[-3:]], "pr": ctx.pull_request_url,
                       "description": (ctx.issue.description or "")[:800]})

        @tool("release_blockers")
        def release_blockers(project: str, version: str) -> str:
            """Unresolved issues targeted at a release (fix version) and the issues blocking them."""
            return _j(c.docs.blocking(project, version).model_dump())

        @tool("suggest_improvements")
        def suggest_improvements(issue_key: str, types: str = "summary,components,priority,story_points,assignee") -> str:
            """AI suggestions for an issue. types: comma list of summary, components, priority, story_points, assignee."""
            from ..models import SuggestionType
            try:
                sug = c.suggest(issue_key, [SuggestionType(t.strip()) for t in types.split(",") if t.strip()])
            except KeyError:
                return f"unknown issue {issue_key}"
            return _j([{"type": s.suggestion_type, "current": s.original_value, "suggested": s.suggested_value,
                        "confidence": s.confidence, "why": s.rationale} for s in sug])

        @tool("velocity_report")
        def velocity_report(project: str) -> str:
            """Historical velocity for a project: last N sprints, average, predicted next velocity, trend."""
            r = c.planner.velocity_report(project)
            return _j({"predicted_velocity": r.predicted_velocity, "average": r.average_velocity, "trend": r.trend,
                       "sprints": [{"name": v.sprint_name, "completed": v.completed_points,
                                    "committed": v.committed_points} for v in r.sprints]})

        @tool("sprint_health")
        def sprint_health(sprint_id: int) -> str:
            """Health analysis for a sprint id: blocked ratio, unestimated ratio, overloaded assignees, risks."""
            return _j(c.planner.health(int(sprint_id)).model_dump())

        @tool("plan_sprint")
        def plan_sprint(project: str, issue_keys: str = "") -> str:
            """Recommend a sprint composition for a project, from comma-separated candidate keys or the open backlog."""
            cands = [c.service.get_issue(k.strip()) for k in issue_keys.split(",") if k.strip()] or None
            p = c.planner.plan(project, candidates=[x for x in cands or [] if x] or None)
            return _j({"capacity": p.capacity, "planned_points": p.planned_points, "utilization": p.utilization,
                       "issues": [i.key for i in p.issues], "warnings": p.warnings})

        @tool("release_notes")
        def release_notes(project: str, version: str) -> str:
            """Draft release notes for a project version from its resolved issues (template, no LLM)."""
            return c.docs.release_notes(project, version, use_llm=False).markdown[:5000]

        return {"Retrieval": [parse_query, hybrid_search], "Context": [issue_context, release_blockers],
                "Suggestion": [suggest_improvements], "Sprint Planner": [velocity_report, sprint_health, plan_sprint],
                "Documentation": [release_notes]}

    # ------------------------------------------------------------------ crew
    def build(self, query: str):
        from crewai import LLM, Agent, Crew, Process, Task
        llm = LLM(model=self.llm_model, max_tokens=1500)
        tools = self._tools()
        agents = {name: Agent(llm=llm, tools=tools[name], verbose=self.verbose, allow_delegation=False,
                              max_iter=4, **spec) for name, spec in AGENT_SPECS.items()}
        t_retrieve = Task(
            description=f"User request: {query!r}\nParse the request, then find the most relevant issues with "
                        "hybrid search (use filters the request implies). If it names issue keys, include them.",
            expected_output="A JSON-like list of up to 8 relevant issue keys with titles and one line on why each matters.",
            agent=agents["Retrieval"])
        t_context = Task(
            description=f"User request: {query!r}\nIf the request names a release/version, FIRST call release_blockers "
                        "for it: its open_issues and blocking_chains are the authoritative answer (search results not in "
                        "that list are not targeted at the release). Then gather context (blockers, duplicates, links, "
                        "sprint, PR) for the top 3 issues: the release's open issues, or else the Retrieval Expert's results.",
            expected_output="Per issue: key, status, blockers, duplicates, sprint and any risk worth noting.",
            agent=agents["Context"], context=[t_retrieve])
        t_suggest = Task(
            description=f"User request: {query!r}\nFor the single most important issue from the context, get AI "
                        "suggestions (components, priority, story_points, assignee; include summary only if the title is vague).",
            expected_output="Suggestions with current value, suggested value and confidence.",
            agent=agents["Suggestion"], context=[t_retrieve, t_context])
        t_plan = Task(
            description=f"User request: {query!r}\nRelate the findings to sprint planning for the project involved: "
                        "get the velocity report and say whether the issues in focus fit in the next sprint and what risks exist.",
            expected_output="Predicted velocity, fit assessment and risks in 3-5 bullet points.",
            agent=agents["Sprint Planner"], context=[t_retrieve, t_context, t_suggest])
        t_doc = Task(
            description=f"User request: {query!r}\nWrite the final answer for the user from the previous agents' "
                        "outputs. Answer the request directly first, cite issue keys, then list recommended next steps. "
                        "For a release question, only issues from the release_blockers result count as release work. "
                        "If the user asked for release notes, call release_notes and include them.",
            expected_output="A concise markdown answer (<= 250 words) citing issue keys.",
            agent=agents["Documentation"], context=[t_retrieve, t_context, t_suggest, t_plan])
        tasks = [t_retrieve, t_context, t_suggest, t_plan, t_doc]
        names = ["Retrieval", "Context", "Suggestion", "Sprint Planner", "Documentation"]
        return Crew(agents=list(agents.values()), tasks=tasks, process=Process.sequential, verbose=self.verbose), tasks, names

    def run(self, query: str) -> CrewRun:
        crew, tasks, names = self.build(query)
        t0 = time.perf_counter()
        marks: list[float] = []
        for t in tasks:
            t.callback = lambda out, _m=marks: _m.append(time.perf_counter() - t0)
        try:
            result = crew.kickoff()
            answer, err = str(result), None
        except Exception as exc:   # an LLM outage must not take the API down
            answer, err = f"The agent crew failed: {type(exc).__name__}: {exc}", str(exc)
        total = time.perf_counter() - t0
        steps, start = [], 0.0
        for name, task, end in zip(names, tasks, marks):
            out = getattr(task, "output", None)
            steps.append({"agent": name, "start": round(start, 3), "end": round(end, 3),
                          "output": str(getattr(out, "raw", "") or "")[:1500]})
            start = end
        return CrewRun(query=query, answer=answer, steps=steps, total_seconds=round(total, 3), error=err)
