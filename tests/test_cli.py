from typer.testing import CliRunner

from jira_copilot import cli


def test_cli_commands(copilot, monkeypatch):
    monkeypatch.setattr(cli, "_c", lambda: copilot)
    r = CliRunner()
    out = r.invoke(cli.app, ["search", "jdbc connection pool", "--limit", "3"])
    assert out.exit_code == 0 and "XD-" in out.output
    out = r.invoke(cli.app, ["query", "critical bugs about jdbc"])
    assert out.exit_code == 0 and "intent:" in out.output
    out = r.invoke(cli.app, ["suggest", "XD-131", "--types", "story_points,components"])
    assert out.exit_code == 0 and "story_points" in out.output
    out = r.invoke(cli.app, ["plan-sprint", "XD", "--capacity", "20"])
    assert out.exit_code == 0 and "capacity" in out.output
    out = r.invoke(cli.app, ["write", "update", "XD-101", "title", "New title"])
    assert out.exit_code == 0 and "SIMULATED" in out.output
    assert copilot.service.get_issue("XD-101").title != "New title"
    out = r.invoke(cli.app, ["write", "pending"])
    assert "XD-101.title" in out.output
    out = r.invoke(cli.app, ["write", "execute", "--yes"])
    assert "applied" in out.output and copilot.service.get_issue("XD-101").title == "New title"
    out = r.invoke(cli.app, ["chat", "what's blocking release 1.0 GA?"])
    assert out.exit_code == 0 and "unresolved" in out.output
    for cmd in (["velocity", "XD"], ["blocking", "1.0 GA"], ["release-notes", "1.0 GA", "--no-llm"], ["stats"]):
        assert r.invoke(cli.app, cmd).exit_code == 0, cmd
