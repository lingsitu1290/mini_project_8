"""Settings (pydantic-settings). Every tunable here can be overridden with an
environment variable prefixed `JC_` (e.g. `JC_HYBRID_ALPHA=0.5`) or in `.env`.

Each non-obvious default names the ITERATION_LOG.md entry that chose it."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="JC_", env_file=ROOT / ".env", extra="ignore")

    # --- data -------------------------------------------------------------
    source_db: Path = ROOT / "data" / "tawos.db"           # read-only reference copy (SQLite export)
    work_db: Path = ROOT / "data" / "tawos_work.db"         # the copy IssueWriter may modify
    projects: list[str] = Field(default_factory=lambda: ["XD", "APIKIT"])

    # --- models -------------------------------------------------------------
    llm_model: str = "anthropic/claude-haiku-5-5"
    judge_model: str = "anthropic/claude-sonnet-5-5"
    embedding_model: str = "text-embedding-3-small"
    cache_dir: Path = ROOT / "data" / "cache"

    # --- retrieval ----------------------------------------------------------
    chroma_dir: Path = ROOT / "data" / "chroma"
    collection: str = "tawos_issues"
    hybrid_alpha: float = 0.7          # spec default; alpha sweep plateau 0.5-0.9 (ITERATION_LOG #4)
    candidate_k: int = 50              # candidates pulled from each retriever before fusion
    doc_max_chars: int = 2000          # title + description chars embedded (2000 vs 1000: +9% tokens, README)
    similarity_threshold: float = 0.75

    # --- suggestions (all chosen on the validation window; ITERATION_LOG #9-#12) -----
    sp_neighbors: int = 15             # #9: 10 -> 15 neighbours,
    sp_same_type: bool = True          #     same issue type only,
    sp_recency_days: float = 365.0     #     older estimates fade (team calibration drifts)
    component_neighbors: int = 30      # #10: wider vote,
    component_recency_days: float = 180.0
    max_components: int = 1            #     suggest the single best component,
    component_llm: bool = True         #     and let the LLM choose among the voted candidates
    component_llm_below: float = 0.6   #     only when the top vote share is < 60%
    priority_neighbors: int = 40       # #11: wider, recency-weighted vote,
    priority_recency_days: float = 90.0
    priority_cues: bool = False        #      keyword urgency cues hurt (reverted),
    priority_reporter_weight: float = 4.0  #  reporter's own priority habits added
    assignee_neighbors: int = 20       # #12
    assignee_recency_days: float = 180.0
    reporter_boost: float = 0.3        #      reporter gets a boost if active,
    self_assign_threshold: float = 0.6 #      habitual self-assigners (>= 60%) get their own issue

    # --- sprint planning ------------------------------------------------------
    velocity_lookback: int = 5         # sprints used for velocity prediction (ITERATION_LOG #8)
    default_capacity: float = 10.0     # story points per person per sprint (spec default)

    # --- writes ---------------------------------------------------------------
    simulate_by_default: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
