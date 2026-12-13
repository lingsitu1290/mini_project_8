"""Documentation: release notes from completed issues, and "what's blocking
release X?" analysis."""
from __future__ import annotations

import logging
from collections import defaultdict

from pydantic import BaseModel, Field

from .llm import LLMError

log = logging.getLogger(__name__)

SECTION_ORDER = [("New Feature", "New features"), ("Story", "New features"), ("Epic", "New features"),
                 ("Improvement", "Improvements"), ("Task", "Other changes"), ("Technical task", "Other changes"),
                 ("Sub-task", "Other changes"), ("Bug", "Bug fixes")]

NOTES_PROMPT = """Write release notes for {project} {version} from the resolved issues below.
Group them under these headings in this order, omitting empty ones: New features, Improvements, Bug fixes,
Other changes. One bullet per user-visible change, in plain language for a user of the product, each ending
with its issue key in parentheses. Merge near-duplicate issues into one bullet listing both keys. Skip pure
internal chores (build, test, refactor) unless they change behaviour. Start with a 2-sentence highlights
paragraph. Use only the information given.

Issues:
{issues}"""


class ReleaseNotes(BaseModel):
    project: str
    version: str
    issue_count: int
    sections: dict[str, list[str]]
    markdown: str
    generated_by: str
    unresolved: list[str] = Field(default_factory=list)


class BlockingReport(BaseModel):
    project: str
    version: str
    open_issues: list[dict]
    blocking_chains: list[dict]
    summary: str


class DocumentationService:
    def __init__(self, service, llm=None):
        self.service, self.llm = service, llm

    def release_notes(self, project: str, version: str, use_llm: bool = True) -> ReleaseNotes:
        issues = self.service.issues_for_version(project, version)
        done = [i for i in issues if i.is_done and (i.resolution or "").lower() not in
                {"won't fix", "duplicate", "invalid", "cannot reproduce", "incomplete", "won't do"}]
        unresolved = [i.key for i in issues if not i.is_done]
        sections: dict[str, list[str]] = defaultdict(list)
        names = dict(SECTION_ORDER)
        for i in sorted(done, key=lambda i: i.key):
            sections[names.get(i.issue_type, "Other changes")].append(f"{i.title} ({i.key})")
        template = [f"# {project} {version} release notes", "",
                    f"{len(done)} resolved issues." + (f" {len(unresolved)} issues targeted at this version are still open." if unresolved else ""), ""]
        for heading in dict.fromkeys(h for _, h in SECTION_ORDER):
            if sections.get(heading):
                template += [f"## {heading}", *[f"- {line}" for line in sections[heading]], ""]
        md, by = "\n".join(template), "template"
        if use_llm and self.llm is not None and done:
            listing = "\n".join(f"- {i.key} [{i.issue_type}] {i.title} :: {(i.description or '')[:160].strip()}"
                                for i in done[:120])
            try:
                md = self.llm.generate(NOTES_PROMPT.format(project=project, version=version, issues=listing))
                by = getattr(self.llm, "model", "llm")
            except LLMError as exc:
                log.warning("LLM release notes failed (%s); using template", exc)
        return ReleaseNotes(project=project, version=version, issue_count=len(done), sections=dict(sections),
                            markdown=md, generated_by=by, unresolved=unresolved)

    def blocking(self, project: str, version: str) -> BlockingReport:
        issues = self.service.issues_for_version(project, version)
        open_issues = [i for i in issues if not i.is_done]
        chains = []
        for i in open_issues:
            blockers = self.service.unresolved_blockers(i.key)
            if blockers:
                chains.append({"issue": i.key, "title": i.title, "blocked_by": blockers})
        prio = {p: r for r, p in enumerate(self.service.priority_order())}
        open_sorted = sorted(open_issues, key=lambda i: (prio.get(i.priority, 99), i.key))
        rows = [{"key": i.key, "title": i.title, "priority": i.priority, "status": i.status, "type": i.issue_type,
                 "assignee": i.assignee} for i in open_sorted]
        top = ", ".join(f"{r['key']} ({r['priority']})" for r in rows[:5])
        summary = (f"{len(open_issues)} of {len(issues)} issues targeted at {version} are unresolved"
                   + (f"; highest priority: {top}" if rows else "")
                   + (f"; {len(chains)} of them are blocked by other unresolved issues." if chains else "."))
        return BlockingReport(project=project, version=version, open_issues=rows, blocking_chains=chains, summary=summary)
