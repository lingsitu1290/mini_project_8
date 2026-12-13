"""Integration tests: full pipeline (query -> response) through chat and the REST API."""
import pytest
from fastapi.testclient import TestClient

from jira_copilot.api import app, get_copilot


@pytest.fixture
def client(copilot):
    app.dependency_overrides[get_copilot] = lambda: copilot
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_at_least_30_endpoints_and_openapi(client):
    spec = client.get("/openapi.json").json()
    ops = [(p, m) for p, item in spec["paths"].items() for m in item]
    assert len(ops) >= 30
    assert client.get("/docs").status_code == 200


def test_chat_search_then_follow_up_uses_context(copilot):
    out = copilot.chat("find issues about jdbc connection leaks", session_id="s1")
    assert out["intent"] == "search" and out["results"]
    first = out["results"][0]["key"]
    follow = copilot.chat("suggest components for it", session_id="s1")
    assert follow["intent"] == "suggest" and follow["entities"]["issue_keys"] == [first]
    assert follow["suggestions"][0]["suggestion_type"] == "components"


def test_chat_write_is_simulated(copilot):
    out = copilot.chat("set the priority of XD-101 to Blocker")
    assert out["intent"] == "write" and out["operation"]["simulated"] and not out["operation"]["executed"]
    assert copilot.service.get_issue("XD-101").priority != "Blocker"


def test_chat_analyze_release_blocking(copilot):
    out = copilot.chat("What's blocking release 1.0 GA?")
    assert out["intent"] == "analyze" and "XD-500" in str(out["blocking"])


def test_api_search_filters_and_latency(client):
    r = client.post("/api/v1/search", json={"query": "sink", "filters": {"issue_type": "Bug"}, "limit": 5}).json()
    assert r["results"] and all(h["issue_type"] == "Bug" for h in r["results"]) and r["latency_ms"] < 2000


def test_api_query_parses_and_searches(client):
    r = client.post("/api/v1/query", json={"query": "critical bugs about jdbc"}).json()
    assert r["parsed"]["filters"]["priority"] == "Critical"
    assert all(h["priority"] == "Critical" for h in r["results"])


def test_api_suggest_feedback_and_acceptance(client):
    sug = client.post("/api/v1/suggest", json={"issue_key": "XD-131",
                                               "suggestion_types": ["story_points", "components"]}).json()["suggestions"]
    assert len(sug) == 2
    assert client.post("/api/v1/feedback", json={"suggestion_id": sug[0]["id"], "accepted": True}).status_code == 200
    client.post("/api/v1/feedback", json={"suggestion_id": sug[1]["id"], "accepted": False, "reason": "wrong"})
    rates = client.get("/api/v1/analytics/acceptance").json()
    assert rates["story_points"]["acceptance_rate"] == 1.0 and rates["components"]["acceptance_rate"] == 0.0
    assert client.get("/api/v1/analytics/quality").json()["suggestions_reviewed"] == 2


def test_api_write_workflow(client, copilot):
    op = client.post("/api/v1/write/update", json={"issue_key": "XD-101", "field": "title", "value": "Better"}).json()
    assert op["simulated"] and not op["executed"]
    assert [p["id"] for p in client.get("/api/v1/write/pending").json()] == [op["id"]]
    assert copilot.service.get_issue("XD-101").title != "Better"
    done = client.post("/api/v1/write/execute", json={}).json()
    assert done[0]["result"] == "applied" and copilot.service.get_issue("XD-101").title == "Better"
    client.post("/api/v1/write/transition", json={"issue_key": "XD-102", "status": "Done"})
    assert client.post("/api/v1/write/discard", json={}).json()["discarded"] == 1


def test_api_validation_and_404s(client):
    assert client.post("/api/v1/write/update", json={"issue_key": "XD-101", "field": "Resolution", "value": 1}).status_code == 422
    assert client.get("/api/v1/issues/XD-99999").status_code == 404
    assert client.post("/api/v1/write/components", json={"issue_key": "XD-101", "components": ["Nope"]}).status_code == 400


def test_api_sprint_endpoints(client):
    sprints = client.get("/api/v1/sprints", params={"project": "XD"}).json()
    assert len(sprints) == 8
    assert client.get(f"/api/v1/sprints/{sprints[0]['id']}/health").status_code == 200
    v = client.get("/api/v1/velocity/XD").json()
    assert v["predicted_velocity"] >= 0 and "trend" in v
    plan = client.post("/api/v1/sprint/plan", json={"project_key": "XD", "capacity_override": 20}).json()
    assert plan["planned_points"] <= 20


def test_api_context_and_docs(client):
    assert client.get("/api/v1/issues/XD-101/context").json()["duplicates"] == ["XD-107"]
    assert client.get("/api/v1/releases/XD/1.0 GA/blocking").json()["blocking_chains"]
    notes = client.post("/api/v1/docs/release-notes", json={"project_key": "XD", "version": "1.0 GA", "use_llm": False})
    assert notes.json()["issue_count"] > 0
