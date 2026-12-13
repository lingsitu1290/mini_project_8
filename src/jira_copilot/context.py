"""ContextBuilder: everything a person (or an agent) needs to act on an issue.

Linked issues with their current status, components, sprint, recent comments,
dev info (pull request URL, status history from the change log) and the
unresolved issues blocking it."""
from __future__ import annotations

from pydantic import BaseModel, Field

from .models import Comment, Issue, LinkedIssue, Sprint


class StatusChange(BaseModel):
    when: str | None
    from_status: str | None
    to_status: str | None


class IssueContext(BaseModel):
    issue: Issue
    linked_issues: list[LinkedIssue]
    blockers: list[str]
    duplicates: list[str]
    sprint: Sprint | None
    comments: list[Comment]
    pull_request_url: str | None
    status_history: list[StatusChange]
    component_peers: dict[str, int] = Field(default_factory=dict)   # open issues per component
    summary: str = ""


class ContextBuilder:
    def __init__(self, service):
        self.service = service

    def build(self, key: str, max_comments: int = 5) -> IssueContext:
        issue = self.service.get_issue(key, with_comments=True)
        if issue is None:
            raise KeyError(key)
        links = self.service.links(key)
        blockers = self.service.unresolved_blockers(key)
        dups = [l.key for l in links if l.link_type.lower().startswith("dup")]
        sprint = self.service.get_sprint(issue.sprint_id) if issue.sprint_id else None
        history = [StatusChange(**h) for h in self.service.status_history(key)]
        peers = {c: self.service.open_count_for_component(issue.project, c) for c in issue.components}
        parts = [f"{issue.key} [{issue.issue_type}/{issue.priority}/{issue.status}] {issue.title}"]
        if issue.components:
            parts.append("components: " + ", ".join(issue.components))
        if sprint:
            parts.append(f"sprint: {sprint.name} ({sprint.state})")
        if links:
            parts.append(f"{len(links)} linked issues" + (f", blocked by {', '.join(blockers)}" if blockers else ""))
        if dups:
            parts.append("duplicates: " + ", ".join(dups))
        if issue.pull_request_url:
            parts.append(f"PR: {issue.pull_request_url}")
        comments = issue.comments[-max_comments:]
        issue = issue.model_copy(update={"comments": []})
        return IssueContext(issue=issue, linked_issues=links, blockers=blockers, duplicates=dups, sprint=sprint,
                            comments=comments, pull_request_url=issue.pull_request_url, status_history=history,
                            component_peers=peers, summary="; ".join(parts))
