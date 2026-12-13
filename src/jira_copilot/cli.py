"""Typer CLI: `jira-copilot --help` (or `python -m jira_copilot.cli`)."""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Optional

import typer

app = typer.Typer(help="AI Jira copilot over the TAWOS dataset.", no_args_is_help=True, add_completion=False)
write_app = typer.Typer(help="Write operations (simulation mode by default).", no_args_is_help=True)
app.add_typer(write_app, name="write")


@lru_cache
def _c():
    from .copilot import Copilot
    return Copilot()


def _print(obj) -> None:
    typer.echo(json.dumps(obj, indent=2, default=str))


@app.command()
def sync(project: str = typer.Argument("XD"), max_results: int = 100_000):
    """Index a project's issues into ChromaDB (embeddings are cached)."""
    c = _c()
    n = c.store.index(c.service.all_issues(), progress=True)
    typer.echo(f"{project}: {len([k for k in c.store.keys if k.startswith(project + '-')])} issues indexed ({n} new)")


@app.command()
def search(query: str, limit: int = 10, mode: str = typer.Option("hybrid", help="hybrid | semantic | keyword"),
           status: Optional[str] = None, priority: Optional[str] = None, issue_type: Optional[str] = None,
           component: Optional[str] = None):
    """Hybrid search with optional metadata filters."""
    filters = {k: v for k, v in dict(status=status, priority=priority, issue_type=issue_type, components=component).items() if v}
    for h in _c().search(query, k=limit, mode=mode, filters=filters):
        typer.echo(f"{h.score:.3f}  {h.key:10s} [{h.issue_type}/{h.priority}/{h.status}] {h.title}")


@app.command()
def query(text: str, limit: int = 10):
    """Parse a natural-language query (intent, entities, structured query) and run it."""
    c = _c()
    p = c.parser.parse(text)
    typer.echo(f"intent: {p.intent.value} ({p.method})\nfilters: {p.filters}\nsql: {p.sql}\n")
    for h in c.search(p.entities.text or text, k=limit, filters=p.filters):
        typer.echo(f"{h.score:.3f}  {h.key:10s} [{h.status}] {h.title}")


@app.command()
def suggest(issue_key: str, types: Optional[str] = typer.Option(None, help="comma list: summary,components,priority,story_points,assignee")):
    """AI suggestions for an issue, with confidence scores."""
    from .models import SuggestionType
    ts = [SuggestionType(t.strip()) for t in types.split(",")] if types else None
    for s in _c().suggest(issue_key, ts):
        typer.echo(f"[{s.id}] {s.suggestion_type.value:12s} {s.original_value!r} -> {s.suggested_value!r}  "
                   f"(confidence {s.confidence:.2f})\n    {s.rationale}")


@app.command("plan-sprint")
def plan_sprint(project: str = typer.Argument("XD"), members: Optional[str] = typer.Option(
        None, help="comma list of user_id[:availability], e.g. 12:1,15:0.5"), capacity: Optional[float] = None):
    """Recommend the next sprint's composition (80-100% of capacity)."""
    from .models import TeamMember
    team = None
    if members:
        team = [TeamMember(id=int(m.split(":")[0]), availability=float(m.split(":")[1]) if ":" in m else 1.0)
                for m in members.split(",")]
    plan = _c().planner.plan(project, team, None, capacity)
    typer.echo(f"capacity {plan.capacity:.1f} ({plan.capacity_source}); planned {plan.planned_points:.0f} pts "
               f"= {plan.utilization:.0%}")
    for i in plan.issues:
        typer.echo(f"  {i.key:10s} {i.story_points:>4.0f} pts  {i.priority:9s} {i.title[:70]}")
    for w in plan.warnings:
        typer.echo(f"  ! {w}")


@app.command()
def velocity(project: str = typer.Argument("XD"), lookback: int = 5):
    """Velocity over the last N sprints and the predicted next velocity."""
    from .sprint_planner import SprintPlanner
    rep = SprintPlanner(_c().service, lookback=lookback).velocity_report(project)
    for v in rep.sprints:
        typer.echo(f"  {v.sprint_name:28s} committed {v.committed_points:5.0f}  completed {v.completed_points:5.0f}  ({v.completion_rate:.0%})")
    typer.echo(f"average {rep.average_velocity:.1f}, predicted {rep.predicted_velocity:.1f}, trend {rep.trend}")


@app.command()
def health(sprint_id: int):
    """Sprint health: blocked work, unestimated work, overloaded assignees, critical bugs."""
    _print(_c().planner.health(sprint_id).model_dump())


@app.command("release-notes")
def release_notes(version: str, project: str = "XD", no_llm: bool = False):
    """Release notes for a fix version, from its resolved issues."""
    typer.echo(_c().docs.release_notes(project, version, use_llm=not no_llm).markdown)


@app.command()
def blocking(version: str, project: str = "XD"):
    """What's blocking a release?"""
    rep = _c().docs.blocking(project, version)
    typer.echo(rep.summary)
    for ch in rep.blocking_chains:
        typer.echo(f"  {ch['issue']} blocked by {', '.join(ch['blocked_by'])}")


@app.command()
def context(issue_key: str):
    """Deep context for an issue: links, blockers, sprint, comments, PR."""
    _print(_c().context.build(issue_key).model_dump(exclude={"issue": {"description"}}))


@app.command()
def chat(message: Optional[str] = typer.Argument(None)):
    """Chat (one message, or an interactive session that keeps conversational context)."""
    c = _c()
    if message:
        typer.echo(c.chat(message)["answer"])
        return
    typer.echo("Jira copilot chat. Empty line to quit.")
    while (msg := typer.prompt("you", default="", show_default=False)).strip():
        out = c.chat(msg, "cli")
        typer.echo(f"copilot [{out['intent']}]: {out['answer']}\n")


@app.command()
def crew(message: str):
    """Run the 5-agent CrewAI crew on a complex request."""
    from .agents.crew import CopilotCrew
    run = CopilotCrew(_c()).run(message)
    for s in run.steps:
        typer.echo(f"[{s['agent']:14s} {s['start']:6.1f}s -> {s['end']:6.1f}s]")
    typer.echo("\n" + run.answer)


@app.command()
def feedback(suggestion_id: str, accepted: bool = typer.Option(..., "--accepted/--rejected"), modified: bool = False,
             reason: Optional[str] = None):
    """Record feedback on a suggestion."""
    from .models import FeedbackRequest
    s = _c().analytics.record_feedback(FeedbackRequest(suggestion_id=suggestion_id, accepted=accepted,
                                                       modified=modified, reason=reason))
    typer.echo(f"{s.id}: {s.feedback_status.value}")


@app.command()
def stats():
    """Dataset, index, acceptance and latency statistics."""
    c = _c()
    _print({"dataset": c.service.stats(), "indexed": len(c.store.keys), "acceptance": c.analytics.acceptance_rates(),
            "quality": c.analytics.quality_metrics()})


# ------------------------------------------------------------------ write subcommands
@write_app.command("update")
def write_update(issue_key: str, field: str, value: str,
                 execute: bool = typer.Option(False, "--execute", help="apply immediately instead of simulating")):
    """Update a field (simulated unless --execute)."""
    op = _c().writer.update_field(issue_key, field, value, simulate=not execute)
    typer.echo(f"{'EXECUTED' if op.executed else 'SIMULATED'} [{op.id}] {op.issue_key}.{op.field}: {op.old_value!r} -> {op.new_value!r}")


@write_app.command("transition")
def write_transition(issue_key: str, status: str, execute: bool = typer.Option(False, "--execute")):
    op = _c().writer.transition(issue_key, status, simulate=not execute)
    typer.echo(f"{'EXECUTED' if op.executed else 'SIMULATED'} [{op.id}] {op.issue_key}: {op.old_value} -> {op.new_value}")


@write_app.command("pending")
def write_pending():
    """List simulated operations awaiting review."""
    for op in _c().writer.pending():
        typer.echo(f"[{op.id}] {op.operation_type.value:15s} {op.issue_key}.{op.field}: {op.old_value!r} -> {op.new_value!r}")


@write_app.command("execute")
def write_execute(op_id: Optional[list[str]] = typer.Argument(None), yes: bool = typer.Option(False, "--yes")):
    """Apply pending operations (all, or the given ids)."""
    c = _c()
    ops = [o for o in c.writer.pending() if not op_id or o.id in op_id]
    if not ops:
        typer.echo("nothing pending")
        return
    if not yes:
        typer.confirm(f"Apply {len(ops)} operation(s) to {c.settings.work_db.name}?", abort=True)
    for op in c.writer.execute([o.id for o in ops]):
        typer.echo(f"[{op.id}] {op.result}")


@write_app.command("discard")
def write_discard(op_id: Optional[list[str]] = typer.Argument(None)):
    typer.echo(f"discarded {_c().writer.discard(op_id or None)}")


if __name__ == "__main__":
    app()
