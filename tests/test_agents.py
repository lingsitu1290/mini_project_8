"""Unit tests for each agent's core service in isolation, and for the CrewAI
agent definitions and tools."""
import json

import pytest

from jira_copilot.models import SuggestionType, TeamMember
from jira_copilot.sprint_planner import SprintPlanner
from jira_copilot.suggestions import SuggestionEngine


# ------------------------------------------------------------------ Suggestion agent
@pytest.fixture
def engine(service, store, fake_llm):
    return SuggestionEngine(service, store, fake_llm)


def test_story_points_from_similar_issues(engine, service):
    issue = service.get_issue("XD-131")            # 6th JDBC variant: earlier JDBC issues have 5 or 6 points
    s = engine.story_points(issue)
    assert s.suggested_value in (5, 6) and 0 < s.confidence <= 1 and s.evidence


def test_neighbours_never_come_from_the_future(engine, service):
    issue = service.get_issue("XD-113")
    for n, _ in engine.neighbours(issue, 20):
        assert n.created < issue.created and n.key != issue.key


def test_components_suggestion(engine, service):
    s = engine.components(service.get_issue("XD-131"))
    assert s.suggested_value == ["Sinks"] and s.confidence > 0.3


def test_priority_suggestion_and_urgency_cue(engine, service):
    s = engine.priority(service.get_issue("XD-132"))   # LDAP login failure: earlier ones were Major
    assert s.suggested_value in service.priority_order() and s.rationale


def test_assignee_suggestion(engine, service):
    s = engine.assignee(service.get_issue("XD-133"))   # Kafka source: always user 13
    assert s.suggested_value == 13


def test_summary_suggestion_uses_llm(engine, service, fake_llm):
    s = engine.summary(service.get_issue("XD-101"))
    assert s.suggested_value.startswith("JDBC sink") and 0 < s.confidence <= 1
    assert "XD-101" in fake_llm.prompts[-1]


def test_all_types_have_confidence(engine):
    sug = engine.suggest("XD-131")
    assert {s.suggestion_type for s in sug} == set(SuggestionType)
    assert all(0 <= s.confidence <= 1 for s in sug)


# ------------------------------------------------------------------ Sprint planner agent
def test_capacity_formula(service):
    p = SprintPlanner(service)
    assert p.capacity([TeamMember(id=1, capacity=10, availability=1), TeamMember(id=2, capacity=10, availability=0.5)]) == 15


def test_velocity_history_and_prediction(service):
    p = SprintPlanner(service, lookback=3, recency_weighting=False, drop_outliers=False, min_sprint_points=1)
    hist = p.history("XD")
    assert len(hist) == 7 and all(v.completion_rate == 1.0 for v in hist)
    assert p.predict([10, 20, 30]) == pytest.approx(20)
    assert SprintPlanner(service, lookback=3).predict([10, 20, 30]) == pytest.approx((10 + 40 + 90) / 6)
    bt = p.backtest("XD", n_test=3)
    assert len(bt) == 3 and all({"actual", "predicted", "error_pct"} <= set(b) for b in bt)


def test_outlier_sprint_is_dropped(service):
    p = SprintPlanner(service, lookback=6)
    assert p.predict([20, 21, 19, 20, 22, 200]) < 25


def test_plan_hits_utilization_band(service):
    p = SprintPlanner(service)
    cands = [i for i in service.all_issues() if i.story_points][:20]
    plan = p.plan("XD", candidates=cands, capacity_override=30)
    assert 0.8 <= plan.utilization <= 1.0 and plan.planned_points <= 30


def test_plan_respects_member_capacity(service):
    cands = [i for i in service.all_issues() if i.story_points and i.assignee == 11]
    plan = SprintPlanner(service).plan("XD", members=[TeamMember(id=11, capacity=10)], candidates=cands)
    assert plan.member_load.get("11", 0) <= 10


def test_health_flags_blocked_and_critical(service):
    p = SprintPlanner(service)
    h = p.health(8)                                       # active sprint
    assert 0 <= h.health_score <= 1 and isinstance(h.risks, list)
    assert service.is_blocked("XD-500") and not service.is_blocked("XD-501")


# ------------------------------------------------------------------ Context + Documentation agents
def test_context_assembles_links_and_dev_info(copilot):
    ctx = copilot.context.build("XD-101")
    assert "XD-107" in ctx.duplicates and ctx.pull_request_url and ctx.comments and ctx.status_history


def test_release_blockers(copilot):
    rep = copilot.docs.blocking("XD", "1.0 GA")
    expected = {i.key for i in copilot.service.issues_for_version("XD", "1.0 GA") if not i.is_done}
    assert {r["key"] for r in rep.open_issues} == expected and {"XD-500", "XD-501"} <= expected
    assert rep.blocking_chains == [{"issue": "XD-500", "title": rep.blocking_chains[0]["title"], "blocked_by": ["XD-501"]}]


def test_release_notes_template(copilot):
    notes = copilot.docs.release_notes("XD", "1.0 GA", use_llm=False)
    assert "## Bug fixes" in notes.markdown and notes.issue_count > 0 and set(notes.unresolved) >= {"XD-500"}


# ------------------------------------------------------------------ CrewAI definitions
def test_crew_has_five_agents_with_role_goal_backstory_tools(copilot):
    from jira_copilot.agents.crew import AGENT_SPECS, CopilotCrew
    crew, tasks, names = CopilotCrew(copilot, llm_model="anthropic/claude-haiku-5-5").build("What's blocking 1.0 GA?")
    assert names == ["Retrieval", "Context", "Suggestion", "Sprint Planner", "Documentation"]
    assert len(crew.agents) == 5 and len(tasks) == 5
    for a in crew.agents:
        assert a.role and a.goal and a.backstory and a.tools
    # output passing: each task receives all earlier tasks as context
    for i, t in enumerate(tasks[1:], 1):
        assert t.context == tasks[:i]
    assert set(AGENT_SPECS) == set(names)


def test_crew_tools_return_grounded_json(copilot):
    from jira_copilot.agents.crew import CopilotCrew
    tools = CopilotCrew(copilot)._tools()
    by_name = {t.name: t for ts in tools.values() for t in ts}
    hits = json.loads(by_name["hybrid_search"].run(query="jdbc connection leak", limit=3))
    assert hits and hits[0]["key"].startswith("XD-")
    blockers = json.loads(by_name["release_blockers"].run(project="XD", version="1.0 GA"))
    assert blockers["blocking_chains"][0]["blocked_by"] == ["XD-501"]
    vel = json.loads(by_name["velocity_report"].run(project="XD"))
    assert vel["predicted_velocity"] > 0
