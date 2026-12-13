"""Natural language -> intent + entities + structured query.

Entities are extracted deterministically first (regex for issue keys, sprint
numbers and versions; dictionary match against the *database's own*
vocabularies for projects, statuses, priorities, types and components). The LLM
then classifies the intent with few-shot examples and isolates the free-text
topic. If the LLM is unavailable, a keyword rule classifier is used instead,
so the parser never fails outright.

The structured query is a filter dict the VectorStore and IssueService both
understand, plus the equivalent SQL WHERE clause for transparency:

    "open bugs in authentication" -> {"issue_type": "Bug", "status": [open statuses]}
                                     + text "authentication"
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from .llm import LLMError
from .models import Intent, ParsedQuery, QueryEntities

log = logging.getLogger(__name__)

KEY_RE = re.compile(r"\b([A-Z][A-Z0-9]{1,9})-(\d+)\b")
SPRINT_RE = re.compile(r"\bsprint\s*#?\s*(\d+)\b", re.I)
VERSION_RE = re.compile(r"\b(?:release|version|v)\s*(\d+(?:\.\d+){1,2}(?:[ .-]?(?:M|RC|GA|RELEASE)\d*)?)\b", re.I)
USER_RE = re.compile(r"\buser\s*#?\s*(\d+)\b", re.I)

STATUS_SYNONYMS = {
    "open": "Open", "opened": "Open", "unresolved": "Open", "in progress": "In Progress", "in-progress": "In Progress",
    "done": "Done", "closed": "Closed", "resolved": "Resolved", "reopened": "Reopened", "to do": "To Do",
    "todo": "To Do", "in review": "In PR", "in pr": "In PR", "blocked": "Blocked",
}
TYPE_SYNONYMS = {"bug": "Bug", "bugs": "Bug", "defect": "Bug", "defects": "Bug", "story": "Story", "stories": "Story",
                 "task": "Task", "tasks": "Task", "epic": "Epic", "epics": "Epic", "improvement": "Improvement",
                 "improvements": "Improvement", "sub-task": "Sub-task", "subtask": "Sub-task", "subtasks": "Sub-task",
                 "new feature": "New Feature", "feature request": "New Feature", "spike": "Spike",
                 "technical task": "Technical task"}
PRIORITY_SYNONYMS = {"blocker": "Blocker", "blockers": "Blocker", "critical": "Critical", "major": "Major",
                     "minor": "Minor", "trivial": "Trivial"}
DONE_STATUSES = ["Done", "Closed", "Resolved", "Complete", "Completed"]

INTENT_DEFINITIONS = """\
- search: find, list, show or look up issues (by topic, key, status, type, component, assignee...).
- suggest: ask for an AI recommendation about an issue: improve/rewrite a summary, recommend components,
  estimate story points, recommend priority, recommend an assignee, "what should X be".
- plan: sprint planning: plan/compose the next sprint, capacity, what fits in a sprint, team availability.
- write: change data: update/set/rename a field, assign, add component, move to a sprint, transition/close/
  reopen an issue, bulk edits, execute or discard pending changes.
- analyze: analytics and reports: velocity, sprint health/risk, what is blocking a release, release notes,
  statistics and counts ("how many..."), trends, acceptance rates, summaries of the state of a
  project/sprint/version."""

FEW_SHOT = """\
"Find issues about JDBC sink connection leaks" -> search
"show me open bugs in the shell component" -> search
"XD-1234" -> search
"Can you suggest better components for XD-2001?" -> suggest
"How many story points should XD-3100 be?" -> suggest
"who should work on XD-2950?" -> suggest
"Plan the next sprint for XD with 4 developers" -> plan
"what can we fit into the sprint if Alice is on vacation half the time?" -> plan
"set the priority of XD-1111 to Critical" -> write
"move XD-1500 into sprint 40" -> write
"close XD-777 as won't fix" -> write
"What's blocking release 1.0 GA?" -> analyze
"what is our velocity over the last 5 sprints?" -> analyze
"generate release notes for 1.2.0" -> analyze
"is sprint 52 at risk?" -> analyze
"how many critical bugs are still open in XD?" -> analyze"""

RULES = [  # fallback classifier: first match wins
    (Intent.write, r"\b(set|change|update|rename|assign (?!.*\?)|reassign|move|transition|close|reopen|mark|add (the )?component|remove|execute|discard|apply|bulk)\b"),
    (Intent.plan, r"\b(plan|planning|capacity|fit into|next sprint|sprint composition|availability)\b"),
    (Intent.suggest, r"\b(suggest|recommend|estimate|improve|rewrite|better (title|summary)|who should|how many (story )?points|what priority should)\b"),
    (Intent.analyze, r"\b(velocity|health|at risk|risk|blocking|blocked|release notes|statistics|stats|trend|how many|acceptance|report|progress)\b"),
]


@dataclass
class Vocabulary:
    projects: dict[str, str] = field(default_factory=dict)        # lower name/key -> key
    statuses: list[str] = field(default_factory=list)
    priorities: list[str] = field(default_factory=list)
    issue_types: list[str] = field(default_factory=list)
    components: list[str] = field(default_factory=list)
    versions: list[str] = field(default_factory=list)


class _LLMIntent(BaseModel):
    reasoning: str = Field(description="one short sentence")
    intent: Intent
    topic: str = Field("", description="the free-text subject to search for, without filler words, keys, "
                                        "statuses, priorities, types or project names; empty if none")
    confidence: float = Field(0.9, ge=0, le=1)


def _contains_phrase(text: str, phrase: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(phrase)}(?![\w-])", text, re.I) is not None


class QueryParser:
    def __init__(self, vocab: Vocabulary, llm=None):
        self.vocab, self.llm = vocab, llm
        self._status_vocab = {s.lower(): s for s in vocab.statuses}
        self._prio_vocab = {p.lower(): p for p in vocab.priorities}
        self._type_vocab = {t.lower(): t for t in vocab.issue_types}

    # ---------------------------------------------------------------- entities
    def extract_entities(self, query: str) -> QueryEntities:
        e = QueryEntities()
        known = set(self.vocab.projects.values())
        for proj, num in KEY_RE.findall(query):
            if not known or proj in known:
                e.issue_keys.append(f"{proj}-{num}")
        stripped = KEY_RE.sub(" ", query)
        low = stripped.lower()
        for name, key in sorted(self.vocab.projects.items(), key=lambda kv: -len(kv[0])):
            if _contains_phrase(low, name) and key not in e.projects:
                e.projects.append(key)
        for k in e.issue_keys:
            proj = k.split("-")[0]
            if proj not in e.projects:
                e.projects.append(proj)
        for phrase, canon in sorted({**STATUS_SYNONYMS, **self._status_vocab}.items(), key=lambda kv: -len(kv[0])):
            if _contains_phrase(low, phrase) and canon not in e.statuses:
                # "open" inside "re-open"/"reopen" or "open the" (verb) is not a status filter
                if phrase == "open" and re.search(r"\b(re-?open|open (the|a|an)\b)", low):
                    continue
                if phrase == "blocked" and re.search(r"\bblock(ing|ed by|s)\b", low):
                    continue
                e.statuses.append(canon)
        e.statuses = [s for s in e.statuses if not any(s != o and s.lower() in o.lower() for o in e.statuses)]
        for phrase, canon in sorted({**PRIORITY_SYNONYMS, **self._prio_vocab}.items(), key=lambda kv: -len(kv[0])):
            if _contains_phrase(low, phrase) and canon not in e.priorities:
                if phrase.startswith("blocker") and re.search(r"\b(what'?s|what is|which).{0,20}block", low):
                    continue
                e.priorities.append(canon)
        type_phrases = {**TYPE_SYNONYMS, **self._type_vocab, **{t + "s": c for t, c in self._type_vocab.items()}}
        for phrase, canon in sorted(type_phrases.items(), key=lambda kv: -len(kv[0])):
            if _contains_phrase(low, phrase) and canon not in e.issue_types \
                    and not any(canon.lower() in t.lower() and canon != t for t in e.issue_types):
                if canon == "Task" and re.search(r"sub-?tasks?", low):
                    continue
                if canon == "Story" and not re.search(r"\bstor(y|ies)\b(?!\s*-?\s*points?)", low):
                    continue          # "story points" is an estimate, not the Story issue type
                e.issue_types.append(canon)
        for comp in sorted(self.vocab.components, key=len, reverse=True):
            if len(comp) > 2 and _contains_phrase(low, comp.lower()) and \
                    not any(comp.lower() in c.lower() for c in e.components):
                e.components.append(comp)
        e.sprints = SPRINT_RE.findall(stripped)
        e.versions = [v for v in VERSION_RE.findall(stripped)]
        # versions the project actually has ("1.1 GA", "M5", "OData 1.0.0"), matched as whole phrases
        for v in sorted(self.vocab.versions, key=len, reverse=True):
            if len(v) >= 2 and re.search(r"\d", v) and _contains_phrase(stripped, v) \
                    and not any(v.lower() in x.lower() for x in e.versions):
                e.versions.append(v)
        e.versions = [v for v in e.versions if not any(v != o and v.lower() in o.lower() for o in e.versions)]
        e.assignees = [int(u) for u in USER_RE.findall(stripped)]
        return e

    # ---------------------------------------------------------------- intent
    def classify_rules(self, query: str) -> Intent:
        q = query.lower()
        for intent, pat in RULES:
            if re.search(pat, q):
                return intent
        return Intent.search

    def _llm_intent(self, query: str) -> _LLMIntent:
        prompt = (f"Classify a Jira copilot user query into exactly one intent.\n\nIntents:\n{INTENT_DEFINITIONS}\n\n"
                  f"Examples:\n{FEW_SHOT}\n\nQuery: {query!r}\n\n"
                  "Return JSON with reasoning, intent, topic and confidence.")
        return self.llm.structured(prompt, _LLMIntent)

    @staticmethod
    def _topic_fallback(query: str, e: QueryEntities) -> str:
        t = KEY_RE.sub(" ", query)
        for words in [*e.statuses, *e.priorities, *e.issue_types, *e.projects]:
            t = re.sub(rf"\b{re.escape(words)}s?\b", " ", t, flags=re.I)
        t = re.sub(r"\b(show|me|find|list|search|all|issues?|tickets?|about|related|to|in|the|for|with|of|any|are|"
                   r"what|which|there|please|can|you|give|get)\b", " ", t, flags=re.I)
        return re.sub(r"[^\w\s.-]", " ", re.sub(r"\s+", " ", t)).strip()

    # ---------------------------------------------------------------- structured query
    @staticmethod
    def to_filters(e: QueryEntities) -> dict:
        f: dict = {}
        if e.projects:
            f["project"] = e.projects if len(e.projects) > 1 else e.projects[0]
        if e.issue_types:
            f["issue_type"] = e.issue_types if len(e.issue_types) > 1 else e.issue_types[0]
        if e.priorities:
            f["priority"] = e.priorities if len(e.priorities) > 1 else e.priorities[0]
        if e.components:
            f["components"] = e.components
        if e.assignees:
            f["assignee"] = e.assignees[0]
        if e.statuses:
            if e.statuses == ["Open"]:
                f["status_not_in"] = DONE_STATUSES          # "open" = not done
            else:
                f["status"] = e.statuses if len(e.statuses) > 1 else e.statuses[0]
        return f

    @staticmethod
    def to_sql(filters: dict, text: str) -> str:
        where = []
        col = {"project": "p.Project_Key", "issue_type": "i.Type", "priority": "i.Priority", "status": "i.Status",
               "assignee": "i.Assignee_ID"}
        for k, v in filters.items():
            if k == "status_not_in":
                where.append("i.Status NOT IN (" + ", ".join(f"'{s}'" for s in v) + ")")
            elif k == "components":
                where.append("c.Name IN (" + ", ".join(f"'{s}'" for s in v) + ")")
            elif isinstance(v, list):
                where.append(f"{col[k]} IN (" + ", ".join(f"'{s}'" for s in v) + ")")
            else:
                where.append(f"{col[k]} = '{v}'" if isinstance(v, str) else f"{col[k]} = {v}")
        for w in [w for w in re.findall(r"[A-Za-z0-9_.]+", text) if len(w) > 2][:4]:
            where.append(f"(i.Title LIKE '%{w}%' OR i.Description LIKE '%{w}%')")
        return "SELECT i.Issue_Key, i.Title FROM Issue i JOIN Project p ON p.ID = i.Project_ID" + \
            (" LEFT JOIN Issue_Component ic ON ic.Issue_ID = i.ID LEFT JOIN Component c ON c.ID = ic.Component_ID"
             if "components" in filters else "") + (" WHERE " + " AND ".join(where) if where else "")

    def parse(self, query: str) -> ParsedQuery:
        e = self.extract_entities(query)
        method, conf = "rules", 0.6
        intent = self.classify_rules(query)
        topic = self._topic_fallback(query, e)
        if self.llm is not None:
            try:
                out = self._llm_intent(query)
                intent, conf, method = out.intent, out.confidence, "llm"
                if out.topic.strip():
                    topic = out.topic.strip()
            except LLMError as exc:
                log.warning("LLM intent detection failed (%s); using rules", exc)
        e.text = topic
        filters = self.to_filters(e)
        return ParsedQuery(query=query, intent=intent, entities=e, filters=filters,
                           sql=self.to_sql(filters, topic), confidence=conf, method=method)
