# Mini Project 8: AI Jira Copilot (TAWOS)

A multi-agent Jira copilot over real open-source Jira data. It does five jobs:
- **Search:** finds issues by meaning *and* by exact identifier.
- **Context:** assembles linked issues, components, sprint and PR info.
- **Suggestions:** proposes summaries, components, priorities, story points and assignees, each with a confidence score.
- **Sprint planning:** plans sprints from velocity and capacity.
- **Writes:** makes changes safely, simulated by default.

```
User query ─► QueryParser (regex + DB vocab entities, LLM intent) ─► Copilot.chat  (fast path: one service call)
                                                                └► CopilotCrew   (deep path: 5 CrewAI agents)
CrewAI, Process.sequential, each task gets all earlier outputs as context:
  Retrieval ─► Context ─► Suggestion ─► Sprint Planner ─► Documentation
Core services:
  IssueService (SQLAlchemy, read-only SQLite) · VectorStore (ChromaDB + BM25, α-fusion, key boost)
  SuggestionEngine · SprintPlanner · DocumentationService · IssueWriter (simulation) · Analytics
Interfaces: FastAPI (46 endpoints, /docs) · Typer CLI (`jira-copilot`) · charts in visualizations/
```

**Data.** The [TAWOS dataset](https://github.com/SOLAR-group/TAWOS) (MSR 2022, Apache-2.0): 458,232 issues from 39 projects. The
MySQL dump is converted to SQLite without MySQL (`scripts/convert_tawos.py`), and the copilot uses two projects, as the spec
recommends:

| Project | Issues | Story points | In a sprint | Assignee | Components | Closed sprints |
|---|---|---|---|---|---|---|
| **XD** (Spring XD) | 3,707 | 100% | 58% | 70% | 34% | 66 |
| **APIKIT** (Mule APIkit) | 886 | 53% | 57% | 85% | 33% | 122 |

---

## Architecture

![Architecture](docs/architecture.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TB
    API["FastAPI · api.py<br/>46 endpoints /api/v1"] --> CP
    CLI["Typer CLI · cli.py<br/>jira-copilot"] --> CP
    CP["Copilot · copilot.py<br/>wiring + chat session"] --> QP["QueryParser<br/>regex + DB-vocabulary entities<br/>LLM intent · filters / SQL"]

    subgraph CREW["Deep path: CopilotCrew (CrewAI, Process.sequential)"]
        direction LR
        A1["Retrieval<br/>parse_query<br/>hybrid_search"] --> A2["Context<br/>issue_context<br/>release_blockers"] --> A3["Suggestion<br/>suggest_improvements"] --> A4["Sprint Planner<br/>velocity · health · plan"] --> A5["Documentation<br/>release_notes"]
    end

    subgraph SVC["Core services"]
        direction LR
        VS["VectorStore<br/>ChromaDB + BM25<br/>α = 0.7 + key boost"]
        IS["IssueService<br/>SQLAlchemy, read-only"]
        CTX["ContextBuilder"]
        SUG["SuggestionEngine<br/>5 suggestion types"]
        SP["SprintPlanner"]
        DOC["DocumentationService"]
        WR["IssueWriter<br/>simulate → review → execute"]
        AN["Analytics"]
    end

    QP -->|"fast path: one service call"| SVC
    QP -->|"deep path"| CREW
    CREW -->|"agents call tools"| SVC

    subgraph STORE["Storage"]
        direction LR
        DB[("tawos.db<br/>XD + APIKIT, read-only")]
        WDB[("tawos_work.db<br/>writes + audit")]
        CH[("ChromaDB index")]
        AC[("analytics.db")]
    end
    subgraph MOD["Models (LiteLLM, disk-cached)"]
        direction LR
        EMB["OpenAI<br/>text-embedding-3-small"]
        LLM["Claude Haiku 5.5"]
    end
    SVC --> STORE
    SVC -.-> MOD
    CREW -.-> LLM
    TZ[("TAWOS.sql.zip")] -->|"convert_tawos.py"| DB
```

</details>

## Quick start

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
cp .env.example .env          # OPENAI_API_KEY (embeddings) + ANTHROPIC_API_KEY (chat/agents/judge)

# data: download TAWOS.sql.zip (638 MB, md5 e9c5ecc7649d55f0cf2fb4efb5664494) into data/raw/, then
python scripts/convert_tawos.py full                       # 4.3 GB dump -> data/raw/tawos_full.db (~3 min)
python scripts/convert_tawos.py subset --projects XD APIKIT
cp data/tawos.db data/tawos_work.db                        # the copy IssueWriter may modify

jira-copilot sync XD                                       # embeds 4,593 issues (~428k tokens, ~12 min at 40k TPM; cached)
jira-copilot search "jdbc connection pool exhausted"
jira-copilot query "open critical bugs in the Batch component"
jira-copilot suggest XD-3620
jira-copilot plan-sprint XD --members 84:1,112:0.5
jira-copilot velocity XD
jira-copilot blocking "2.0 M1"
jira-copilot release-notes "1.2 GA"
jira-copilot chat                                          # interactive, keeps conversational context
jira-copilot crew "What's blocking release 2.0 M1 in XD, and what should we do about it?"
jira-copilot write update XD-3620 priority Critical        # SIMULATED; review with `write pending`
jira-copilot write execute                                 # asks for confirmation

uvicorn jira_copilot.api:app --reload                      # OpenAPI docs at http://localhost:8000/docs

python scripts/evaluate.py all                             # all 6 steps + charts (LLM/embeddings cached; the CrewAI step runs live)
python -m pytest                                           # 53 tests, 78% coverage
```

**Models.**
- **Embeddings:** `text-embedding-3-small`, as the spec requires.
- **Chat, agents and suggestions:** `anthropic/claude-haiku-5-5` through LiteLLM. The spec says GPT-4, but the available OpenAI key is on a no-billing tier (see *Deviations*). Set `JC_LLM_MODEL=gpt-4` to use OpenAI.
- **Judge and test-query writer:** `claude-sonnet-5-5`, a stronger model than the one being judged.

Every LLM and embedding response is cached on disk, so the evaluation reproduces at no cost.

---

## Results against the final success criteria

All numbers come from `results/*.json`, produced by `scripts/evaluate.py`. How each value was reached is in [ITERATION_LOG.md](ITERATION_LOG.md).

### Step 1: Retrieval (33 labelled queries, `results/retrieval_eval.json`)

The relevant issues are **known from TAWOS itself**, not from any retriever. There are four query families:

| Family | Queries | What it tests | Where the relevant issues come from |
|---|---|---|---|
| Paraphrase | 12 | Finding an issue described in different words | Claude Sonnet rewrites a real issue the way a developer would vaguely remember it; relevant = that issue and its duplicates |
| Duplicate | 9 | "Has this been reported already?" | The title of an issue that Jira users marked as a duplicate; relevant = the original |
| Identifier | 9 | Exact code names | A class, exception or property name that appears in at most 3 issues |
| Key | 3 | Issue-key lookup | `what is the status of XD-1838` |

| Search mode | Recall@5 | Precision@5\* | MRR | Avg latency | p95 latency |
|---|---|---|---|---|---|
| Semantic only (ChromaDB) | 0.742 | 0.412 | 0.628 | 216 ms | 373 ms |
| Keyword only (BM25) | 0.788 | 0.333 | 0.746 | 3 ms | 6 ms |
| **Hybrid (α = 0.7)** | **0.879** | **0.442** | **0.795** | **202 ms** | **257 ms** |

Latency includes the live OpenAI query-embedding call, with no cache. \*Precision@5 also counts issues that Claude Sonnet judged relevant from a pool of every mode's top 10, because each query has only 1–3 known relevant issues.

| Recall@5 by family | Paraphrase | Duplicate | Identifier | Key |
|---|---|---|---|---|
| Semantic | 1.00 | 0.56 | 0.83 | 0.00 |
| Keyword | 0.83 | 0.44 | 1.00 | 1.00 |
| Hybrid | 1.00 | 0.56 | 1.00 | 1.00 |

**Why hybrid beats semantic-only.** Embeddings understand paraphrases ("connection pool exhausted" ≈ "pool errors"), but they cannot tell
`XD-1838` from `XD-1835`, or `NoSuchBatchJobException` from any other exception. Those tokens carry almost no meaning to an embedding model. BM25
matches them exactly, but misses paraphrases (0.83). Fusion keeps the best of both on every family. Linear fusion alone was not enough for issue
keys: at α = 0.7 the semantic side outvoted a perfect keyword match, so an exact key in the query also pins that issue to the top
(ITERATION_LOG #2). The headline +18.4% depends on the query mix: without the 3 key lookups, the gain is +6% (0.817 → 0.867).

### Step 2: Query parsing (`results/parser_eval*.json`)

| Set | Queries | Intent accuracy | Entity F1 | Entity exact-match |
|---|---|---|---|---|
| Main set (after fixes #5–#6; 14 search, 11 suggest, 7 plan, 10 write, 9 analyze; includes held-out set 1) | 51 | **100%** | **1.00** | **100%** |
| Held-out set 2 (written after the fixes, scored once) | 10 | **100%** | **0.966** | 90% |
| Held-out set 1 (first exposure, before #6) | 12 | 100% | 0.933 | 83% |

How it works:
- **Entities:** regex for issue keys, sprints and users, plus phrase matching against the database's own vocabularies: projects, statuses, priorities, types, components and versions.
- **Intent:** Claude with few-shot examples, falling back to rules if the LLM is down.
- **Structured query:** filters are generated (e.g. "open bugs" → `issue_type=Bug, status NOT IN done-statuses`), together with the equivalent SQL.
- **Latency:** about 0.6–1.0 s per query, nearly all of it the LLM call.

### Step 3: Suggestions (held-out test window, `results/suggestion_eval_test_n200.json`)

**Method:**
- **Test window:** each project's most recent 25% of issues.
- **No future leakage:** suggestions may only use issues created *before* the one being judged.
- **Tuning:** done only on a separate validation window (ITERATION_LOG #9–#12).
- **Summaries:** generated by Claude Haiku, then judged blind by Claude Sonnet. The new title is accepted only if it is faithful to the issue *and* preferred over the original, with A/B order randomised.

| Suggestion | Metric | Test (n = 200) | Test (n = 60) | Target | Baseline | Status |
|---|---|---|---|---|---|---|
| Summary improvement | Judge acceptance | **93.3%** (n = 30) | – | > 60% | – | ✅ |
| Components | Precision | **0.735** | 0.783 | > 0.70 | 0.595 before tuning | ✅ |
| Story points | MAE | **1.715** (75% within ±2) | 1.75 | < 2.0 (and > 65% within ±2) | 1.825 (historical median) | ✅ |
| Priority | Agreement | **0.830** | 0.800 | > 0.70 | 0.695 (always the majority class) | ✅ |
| Assignee | Top-1 match | **0.600** (top-3 0.79) | 0.583 | > 0.60 | 0.45 before tuning | ⚠️ equal to the target, not above it |

Every suggestion has a 0–1 confidence and a rationale citing the evidence (similar issues, vote shares, the reporter's history). Each one is
logged, and feedback goes to `/api/v1/feedback` for acceptance tracking (`/api/v1/analytics/acceptance`, `/calibration`, `/quality`).

The two rejected summaries:
- **XD-3416:** a genuine factual slip. Haiku placed the work in the wrong repository (s-c-s instead of s-c-d), and the judge caught it.
- **XD-3225:** an inconsistent verdict. The judge *preferred* the new title but flagged it unfaithful, and the strict acceptance rule counts that as a rejection.

### Step 4: Sprint planning (`results/sprint_eval.json`, `sprint_health_eval.json`)

Walk-forward backtest: each sprint's velocity is predicted only from earlier sprints. The prediction is a recency-weighted mean of the last 5 sprints.

| Project | Test sprints | Velocity MAPE | Median error | Sprints within ±15% | Capacity utilisation | Sprints in 80–100% band |
|---|---|---|---|---|---|---|
| XD | 15 | 46.5% | 28.3% | 20% | **96.1%** | 93% |
| APIKIT | 9 | 16.7% | **10.2%** | 56% | **98.7%** | 100% |

- **Capacity:** `Σ capacity × availability` (10 points per person by default). Without a team list, the plan uses predicted velocity.
- **Plan composition:** filled in priority order, respecting dependencies and each person's capacity, then a best-fit pass to reach the 80% floor.
- **Plan precision:** 66% (XD) and 82% (APIKIT) of the planned issues were really in that sprint.
- **Sprint health (blocked > 50%, unestimated > 30%, overloaded assignees, critical bugs):** on 162 real sprints, the blocked ratios match an independent SQL ground truth exactly. No real sprint is more than 12.5% blocked, so detection was also tested on 20 controlled sprints with injected blockers: **100% accuracy and recall**.
- **Velocity ±15%: ❌ not met on XD.** XD's completed points swing from 15 to 231 between sprints. Every predictor I tried was within a few points of the others: lookbacks 3/5/8, recency weighting, outlier removal, commitment × completion rate, and a per-issue completion model (ITERATION_LOG #7–#8). Across all TAWOS projects with enough sprints, the best simple predictor misses by 30–60%. APIKIT, a steadier team, has a median error of 10%. The planner reports its expected error range rather than claiming more precision than the data supports.

### Step 5: Simulation safety (`results/safety_eval.json`, `tests/test_simulation_safety.py`)

| Test case | Simulation | DB writes | Pending ops | Result |
|---|---|---|---|---|
| Update title / priority / description / assignee | ON | 0 | 1 → 4 | PASS |
| Bulk assign components (5) | ON | 0 | 9 | PASS |
| Move to sprint | ON | 0 | 10 | PASS |
| Transition status | ON | 0 | 11 | PASS |
| Bulk field update (3) | ON | 0 | 14 | PASS |
| Invalid operation in a bulk request (nothing queued) | ON | 0 | 14 | PASS |
| Discard 2 pending | N/A | 0 | 12 | PASS |
| Execute 3 pending | OFF | 2 rows | 9 | PASS |
| Discard all | N/A | 0 | 0 | PASS |
| Direct write (`simulate=False`) | OFF | 1 | 0 | PASS |
| Read connection refuses writes | ON | 0 | 0 | PASS |

Why it's hard to write by accident:
1. **Simulation is the default everywhere:** in the model, the method, the API and the CLI.
2. **Reads can't write:** they use a SQLite `mode=ro` connection, and SQLite itself rejects writes through it.
3. **Every change is recorded first:** it becomes a `WriteOperation` (old value, new value, timestamp) in a separate store before anything else happens.
4. **Execute is guarded:** it re-checks each old value (a stale operation fails instead of overwriting newer edits), applies everything in one transaction, and writes an audit row.
5. **The CLI's `write execute` asks for confirmation.**

The suite found one real bug (ITERATION_LOG #13).

### Step 6: Self-evaluation

- **Can it find relevant issues for ambiguous queries?** Mostly. Paraphrased queries score 100% Recall@5 in hybrid mode. "What's blocking release 2.0 M1?" is answered from fix-version data (11 open issues, with the blocking chain XD-3294 → XD-3301). It is weakest at duplicate detection (0.56): duplicates in this data are often worded completely differently.
- **Do suggestions improve issue quality?** Summaries: yes, a stronger model preferred 93% of the rewrites. Story points beat the historical-median baseline (1.715 vs 1.825 MAE), but only modestly. Priority gains are real (0.83 vs 0.695) but come mostly from reporter habits and recency, not from understanding urgency.
- **Would a PM trust the sprint plans?** The capacity filling and the health checks, yes. The velocity forecast, only as a range: on XD it is off by about 28% in a typical sprint.
- **Is simulation mode foolproof?** As far as the tests show: no simulated operation wrote anything, and the read path physically cannot write. Execution needs an explicit call and re-validates every change.
- **Do acceptance rates vary by type?** Yes, from 93% (summary) down to 60% (assignee). That is the signal for where to improve next: an assignee model that also uses who comments on and transitions an issue.

### Performance (`results/api_benchmark.json`, through the real FastAPI app)

| Endpoint | Average | Maximum | Target |
|---|---|---|---|
| `/search` (hybrid, live query embedding) | 316 ms | 693 ms | < 2 s ✅ |
| `/query` (LLM parse + search) | 885 ms | 1,151 ms | < 2 s ✅ |
| `/suggest` (all 5 types, incl. LLM summary and component pick) | 1,343 ms | 2,472 ms | < 5 s ✅ |
| `/chat` | 755 ms | 1,228 ms | – |
| CrewAI 5-agent run (`/crew`) | 54–60 s | – | deep path, not interactive |

### Checklist

| Area | Criterion | Status |
|---|---|---|
| Data | TAWOS loaded (MySQL dump → SQLite) | ✅ 458,232 issues; 4,593 used |
| | IssueService: issues, comments, links, sprints, components, users | ✅ |
| | Pydantic models; metadata filtering (status, priority, sprint, assignee, components) | ✅ |
| RAG | ChromaDB embeddings; BM25; α = 0.7 fusion; filters on both retrievers | ✅ |
| | Search Recall@5 > 0.80 | ✅ 0.879 (hybrid); semantic-only alone is 0.742 |
| | Hybrid > semantic-only by > 15% recall | ✅ +18.4% (+6% without the key lookups) |
| Parsing | Intent > 90% | ✅ 100% (held-out 100%) |
| | Entities > 95% | ✅ F1 1.00 (held-out 0.966) |
| | Structured query; chat with conversational context | ✅ |
| Agents | 5 CrewAI agents with role/goal/backstory/tools; sequential with output passing | ✅ |
| Suggestions | Summary > 60% | ✅ 93% |
| | Components > 70% | ✅ 0.735 |
| | Story points MAE < 2 | ✅ 1.715 |
| | Priority > 70% | ✅ 0.83 |
| | Assignee > 60% | ⚠️ 0.600 (equal, not above) |
| | Confidence scores | ✅ |
| Sprints | Capacity; velocity tracking; health; 80–100% utilisation | ✅ |
| | Velocity within ±15% | ❌ XD 46.5% MAPE / APIKIT 16.7% (median 10.2%); see Step 4 |
| Writes | Simulation default; 0 writes when on; pending/execute/discard | ✅ 14/14 |
| API/CLI | 46 endpoints; Pydantic; OpenAPI; Typer CLI | ✅ |
| Charts | All 6 PNGs in `visualizations/` | ✅ |
| Logs | ≥ 3 iteration entries; config traceable | ✅ 15 entries |
| Tests | Agent units, pipeline integration, safety, ground truth | ✅ 53 tests, 78% coverage |

---

## Deviations from the spec

1. **LLM: Claude instead of GPT-4.** The OpenAI key is on a no-billing tier (50 chat requests per day), and the evaluation alone makes about 750 LLM calls (756 cached responses). Embeddings stay on `text-embedding-3-small`; chat runs on Claude Haiku 5.5 through LiteLLM, with Claude Sonnet 5.5 as an independent judge. Set `JC_LLM_MODEL=gpt-4` to switch.
2. **Similarity threshold 0.75** is drawn on the chart but not used as a cut-off. With `text-embedding-3-small`, relevant results sit at cosine 0.50–0.70 (mean 0.54; only 1.4% reach 0.75), so a 0.75 cut-off would discard almost everything. Ranking uses fusion scores instead.
3. **Velocity "within ±15%"** is not achievable on XD with any predictor I tried; see Step 4.
4. **Assignee match** is 60.0%, equal to the target rather than above it.

## Project layout

```
src/jira_copilot/
  config.py            pydantic-settings (JC_* env vars); every tuned value cites ITERATION_LOG
  models.py            Issue, LinkedIssue, Sprint, VelocityData, Suggestion, WriteOperation + request models
  issue_service.py     SQLAlchemy over SQLite (read-only); normalisation, links, sprints, change-log scope
  vector_store.py      ChromaDB + BM25 hybrid search, filters, key boost
  embeddings.py        OpenAI embeddings with SQLite cache and TPM pacing
  query_parser.py      intent + entities + filters + SQL
  suggestions.py       the 5 suggestion types
  sprint_planner.py    capacity, velocity, prediction, health, plan
  context.py           ContextBuilder        documentation.py  release notes, release blockers
  writer.py            IssueWriter (simulation)  analytics.py  suggestion/feedback/latency tracking
  copilot.py           wiring + chat         agents/crew.py   5 CrewAI agents, tools, timing
  api.py               FastAPI (46 endpoints) cli.py          Typer CLI
  evaluation/          metrics.py, visualize.py
scripts/  convert_tawos.py, build_retrieval_set.py, evaluate.py, tune_suggestions.py, benchmark_api.py
data/eval/  retrieval_queries.json, retrieval_judgments.json, parser_queries*.json
results/    every evaluation output        visualizations/  the 6 charts
tests/      53 tests (synthetic TAWOS-schema DB, offline embedder, fake LLM)
```
