"""Pydantic v2 models: core entities normalised from TAWOS rows, and the API
request/response models."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------- core entities
class LinkedIssue(BaseModel):
    key: str
    title: str
    status: str | None = None
    link_type: str                      # Duplicate / Depend / Supersede / Relate / ...
    direction: Literal["INBOUND", "OUTBOUND"] | str
    description: str | None = None      # e.g. "is depended on by"


class Comment(BaseModel):
    author_id: int | None = None
    body: str
    created: datetime | None = None


class Issue(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    key: str
    project: str
    title: str
    description: str | None = None
    issue_type: str | None = None
    status: str | None = None
    priority: str | None = None
    resolution: str | None = None
    assignee: int | None = None         # TAWOS user IDs are anonymised but consistent
    reporter: int | None = None
    created: datetime | None = None
    updated: datetime | None = None
    resolved: datetime | None = None
    components: list[str] = Field(default_factory=list)
    fix_versions: list[str] = Field(default_factory=list)
    story_points: float | None = None
    sprint_id: int | None = None
    sprint: str | None = None
    pull_request_url: str | None = None
    comments: list[Comment] = Field(default_factory=list)

    @property
    def is_done(self) -> bool:
        return (self.status or "").lower() in {"done", "closed", "resolved", "complete", "completed"}


class Sprint(BaseModel):
    id: int
    name: str
    state: str | None = None
    start_date: datetime | None = None
    end_date: datetime | None = None
    activated_date: datetime | None = None
    complete_date: datetime | None = None
    project: str | None = None


class VelocityData(BaseModel):
    sprint_id: int
    sprint_name: str
    committed_points: float
    completed_points: float
    completion_rate: float
    issue_count: int
    start_date: datetime | None = None


class VelocityReport(BaseModel):
    project: str
    sprints: list[VelocityData]
    average_velocity: float
    predicted_velocity: float
    average_completion_rate: float
    trend: Literal["improving", "declining", "stable"]
    lookback: int


class SuggestionType(str, Enum):
    summary = "summary"
    components = "components"
    priority = "priority"
    story_points = "story_points"
    assignee = "assignee"


class FeedbackStatus(str, Enum):
    pending = "pending"
    accepted = "accepted"
    rejected = "rejected"
    modified = "modified"


class Suggestion(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    suggestion_type: SuggestionType
    issue_key: str
    original_value: Any = None
    suggested_value: Any
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""
    evidence: list[str] = Field(default_factory=list)   # keys of the similar issues used
    timestamp: datetime = Field(default_factory=utcnow)
    feedback_status: FeedbackStatus = FeedbackStatus.pending


class WriteOperationType(str, Enum):
    update_field = "update_field"
    set_components = "set_components"
    move_to_sprint = "move_to_sprint"
    transition = "transition"


WRITABLE_FIELDS = {"title", "description", "priority", "assignee", "story_points", "status"}


class WriteOperation(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    operation_type: WriteOperationType
    issue_key: str
    field: str
    old_value: Any = None
    new_value: Any = None
    timestamp: datetime = Field(default_factory=utcnow)
    simulated: bool = True
    executed: bool = False
    result: str | None = None


class SearchHit(BaseModel):
    key: str
    title: str
    score: float
    semantic_score: float | None = None
    keyword_score: float | None = None
    cosine: float | None = None          # raw cosine similarity of query and issue embedding
    status: str | None = None
    issue_type: str | None = None
    priority: str | None = None
    components: list[str] = Field(default_factory=list)
    snippet: str = ""


class Intent(str, Enum):
    search = "search"
    suggest = "suggest"
    plan = "plan"
    write = "write"
    analyze = "analyze"


class QueryEntities(BaseModel):
    issue_keys: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    statuses: list[str] = Field(default_factory=list)
    priorities: list[str] = Field(default_factory=list)
    issue_types: list[str] = Field(default_factory=list)
    components: list[str] = Field(default_factory=list)
    versions: list[str] = Field(default_factory=list)
    assignees: list[int] = Field(default_factory=list)
    sprints: list[str] = Field(default_factory=list)
    text: str = ""                       # remaining free-text topic for search


class ParsedQuery(BaseModel):
    query: str
    intent: Intent
    entities: QueryEntities
    filters: dict[str, Any] = Field(default_factory=dict)  # structured query (SQL-ish filters)
    sql: str | None = None
    confidence: float = 1.0
    method: str = "llm"                  # llm / rules (fallback)


# --------------------------------------------------------------------------- API request models
class SyncRequest(BaseModel):
    project_key: str
    max_results: int = Field(500, ge=1, le=50_000)
    include_comments: bool = False


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    filters: dict[str, Any] = Field(default_factory=dict)
    limit: int = Field(10, ge=1, le=100)
    mode: Literal["hybrid", "semantic", "keyword"] = "hybrid"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str = "default"


class SuggestRequest(BaseModel):
    issue_key: str
    suggestion_types: list[SuggestionType] = Field(default_factory=lambda: list(SuggestionType))


class TeamMember(BaseModel):
    id: int
    capacity: float = 10.0
    availability: float = Field(1.0, ge=0.0, le=1.0)


class SprintPlanRequest(BaseModel):
    project_key: str
    team_members: list[TeamMember] = Field(default_factory=list)
    candidate_keys: list[str] | None = None
    capacity_override: float | None = None


class WriteRequest(BaseModel):
    issue_key: str
    field: str | None = None
    value: Any = None
    simulate: bool = True

    @field_validator("field")
    @classmethod
    def _known(cls, v):
        if v is not None and v not in WRITABLE_FIELDS:
            raise ValueError(f"field must be one of {sorted(WRITABLE_FIELDS)}")
        return v


class ComponentWriteRequest(BaseModel):
    issue_key: str
    components: list[str]
    simulate: bool = True


class MoveSprintRequest(BaseModel):
    issue_key: str
    sprint_id: int
    simulate: bool = True


class TransitionRequest(BaseModel):
    issue_key: str
    status: str
    simulate: bool = True


class BulkWriteRequest(BaseModel):
    operations: list[WriteRequest]
    simulate: bool = True


class FeedbackRequest(BaseModel):
    suggestion_id: str
    accepted: bool
    modified: bool = False
    reason: str | None = None


class ReleaseNotesRequest(BaseModel):
    project_key: str
    version: str
    use_llm: bool = True
