from jira_copilot.llm import FakeLLM
from jira_copilot.models import Intent
from jira_copilot.query_parser import QueryParser


def _parser(service, llm=None):
    return QueryParser(service.vocabulary(), llm)


def test_issue_keys_and_project(service):
    e = _parser(service).extract_entities("Is XD-101 a duplicate of XD-107? Also see FOO-1")
    assert e.issue_keys == ["XD-101", "XD-107"]      # FOO is not a known project
    assert e.projects == ["XD"]


def test_status_priority_type_component(service):
    e = _parser(service).extract_entities("show me open critical bugs in the Sinks component")
    assert e.statuses == ["Open"] and e.priorities == ["Critical"] and e.issue_types == ["Bug"]
    assert e.components == ["Sinks"]


def test_blocking_question_is_not_a_blocker_priority(service):
    e = _parser(service).extract_entities("What's blocking release 1.0 GA?")
    assert e.priorities == [] and e.statuses == [] and e.versions == ["1.0 GA"]


def test_sprint_and_user_entities(service):
    e = _parser(service).extract_entities("move XD-120 into sprint 7 and assign to user 12")
    assert e.sprints == ["7"] and e.assignees == [12] and e.issue_keys == ["XD-120"]


def test_structured_query_generation(service):
    p = _parser(service).parse("open bugs about authentication")
    assert p.filters["issue_type"] == "Bug" and "Done" in p.filters["status_not_in"]
    assert "authentication" in p.entities.text
    assert "i.Type = 'Bug'" in p.sql and "LIKE '%authentication%'" in p.sql


def test_rule_fallback_when_llm_down(service):
    p = _parser(service, FakeLLM(fail=True)).parse("plan the next sprint for XD")
    assert p.intent == Intent.plan and p.method == "rules"


def test_llm_intent_used_when_available(service, fake_llm):
    p = _parser(service, fake_llm).parse("set the priority of XD-101 to Critical")
    assert p.intent == Intent.write and p.method == "llm"
