# Iteration Log

Every configuration, threshold or weight change, with the metric before and after. Numbers come from the
result files in `results/`. Each tuned value in `src/jira_copilot/config.py` names the entry that chose it.

How the tuning was kept honest:
- **Suggestions** were tuned only on a *validation* window: each project's issues from 55–75% of its timeline. The
  *test* window (each project's last 25%) was scored at the end. Neighbours are always restricted to issues
  created before the issue being judged.
- **Query parser fixes** that came from looking at a test set were then checked on a new held-out set, scored once.
- **Velocity** variants are walk-forward backtests: each sprint is predicted only from the sprints before it.

All entries are dated 2026-11-19.

---

## Hybrid search

### #1: Baseline: linear fusion, α = 0.7

| Field | Value |
| --- | --- |
| Component | Hybrid Search |
| Change | Baseline: ChromaDB cosine + BM25, both min-max normalised over the union of the candidates; `0.7 × semantic + 0.3 × keyword` |
| Reason | The spec's design; this is the reference point |
| Before Metric | – |
| After Metric | Hybrid Recall@5 0.788 vs semantic-only 0.742 (keyword-only 0.788); hybrid MRR 0.705 |
| Delta | Hybrid vs semantic: +6.1% recall (target > 15%) |
| Keep/Revert | Keep as the baseline. The per-family breakdown showed the gap: issue-key lookups scored 0/3 in hybrid, even though BM25 ranked the issue first |

### #2: Exact issue-key boost (metadata boosting)

| Field | Value |
| --- | --- |
| Component | Hybrid Search |
| Change | An issue whose key appears verbatim in the query is pinned to the top of the hybrid results (`score += 1`) |
| Reason | With α = 0.7 the semantic side outvotes a perfect keyword match whose embedding is unrelated to "what is the status of XD-1838". This is exactly the case the spec gives for adding keyword search |
| Before Metric | Hybrid R@5 0.788, MRR 0.705, key family 0.00 |
| After Metric | Hybrid R@5 0.879, MRR 0.795, key family 1.00 |
| Delta | +0.091 R@5. The gain over semantic-only went from +6.1% to +18.4% |
| Keep/Revert | **Keep.** The gain depends on the query mix: excluding the 3 key lookups, hybrid gains +0.05 R@5 over semantic (0.817 → 0.867, +6% relative; identifier family 0.83 → 1.00). Per-family results are reported everywhere |

### #3: Title-embedding blend

| Field | Value |
| --- | --- |
| Component | Semantic search |
| Change | Embedded titles separately and blended cosine = (1 − w)·cos(doc) + w·cos(title), w ∈ {0.3, 0.5, 0.7} |
| Reason | Duplicate-report queries are titles, and the duplicate family was the weakest (0.56) |
| Before Metric | Hybrid R@5 0.879, duplicate family 0.56 |
| After Metric | w = 0.3: 0.864; w = 0.5: 0.864; w = 0.7: 0.833. Duplicate family unchanged at 0.56 |
| Delta | −0.015 to −0.046 |
| Keep/Revert | **Revert.** The missed duplicates are genuinely different wordings (e.g. "Tests Fail because HSQL not started"), not a field-weighting problem |

### #4: α sweep

| Field | Value |
| --- | --- |
| Component | Hybrid Search |
| Change | α ∈ {0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0} |
| Reason | Confirm the spec's α = 0.7 on this data |
| Before Metric | α = 0.7: R@5 0.879, P@5 0.442, MRR 0.796 |
| After Metric | R@5 is flat at 0.879 for α = 0.5–0.9. α = 0.0 (keyword) gives 0.788 and α = 1.0 (semantic) 0.833. MRR peaks at 0.808 (α = 0.6); P@5 peaks at 0.449 (α = 0.8) |
| Delta | Best alternative: +0.012 MRR, about one query moving one rank |
| Keep/Revert | **Keep α = 0.7** (the spec value, in the middle of the plateau) |

---

## Query parsing

### #5: "Story points" is not the Story type; counting questions are analytics

| Field | Value |
| --- | --- |
| Component | Query Parser |
| Change | (a) The issue-type matcher ignores "story" when it is followed by "point(s)". (b) Added the few-shot example "how many critical bugs are still open in XD?" → analyze, and "counts" to the analyze definition |
| Reason | 3 misses on the 39-query set: "How many story points should XD-3100 be?" produced a spurious Story type, and "how many blocker bugs are still open" was classified as search |
| Before Metric | Intent 97.4%, entity exact-match 94.9%, entity F1 0.987 (n = 39) |
| After Metric | Intent 100%, exact-match 100%, F1 1.00 (n = 39) |
| Delta | +2.6 pts intent, +5.1 pts entities |
| Keep/Revert | **Keep**, then checked on unseen queries (#6) |

### #6: Plural issue types; versions matched against the DB's version list

| Field | Value |
| --- | --- |
| Component | Query Parser |
| Change | Plural forms of the DB's issue types ("technical tasks"); versions matched as whole phrases from the project's own version list ("1.1 GA release", later also "M5") |
| Reason | Held-out set 1 (12 new queries, scored once) missed "major technical tasks…" and "what is holding up the 1.1 GA release?" |
| Before Metric | Held-out 1: intent 100%, exact-match 83.3%, F1 0.933. Combined 51 queries: exact-match 96.1% |
| After Metric | Combined 51 queries: intent 100%, exact-match 100%, F1 1.00 |
| Delta | +3.9 pts exact-match on the combined set |
| Keep/Revert | **Keep.** Generalisation check on held-out set 2 (10 more new queries, scored once *after* this fix): **intent 100%, entity F1 0.966, exact-match 90%**. Its one miss ("M5": a 2-character version name) was then fixed; that score stays as measured |

---

## Sprint planner

### #7: Velocity data cleaning

| Field | Value |
| --- | --- |
| Component | Sprint Planner (velocity) |
| Change | (a) Committed points are reconstructed from the change log (sprint membership at sprint start). (b) Estimates are capped at 40 points (TAWOS has a 2,567-point XD story and other data-entry errors). (c) Sprints that completed fewer than 20 points (XD's wind-down sprints with 1–16 points) are skipped as history and as test targets |
| Reason | With final `Sprint_ID` membership, committed ≈ completed (about 100% "completion"), and a single 1-point wind-down sprint creates a 5,000% error |
| Before Metric | XD walk-forward MAPE 271.5% (lookback 5, recency-weighted) |
| After Metric | XD MAPE 46.5% (median 28.3%); APIKIT MAPE 16.7% (median 10.2%) |
| Delta | −225 pts MAPE on XD (mostly from (c)) |
| Keep/Revert | **Keep** |

### #8: Velocity predictor variants

| Field | Value |
| --- | --- |
| Component | Sprint Planner (prediction) |
| Change | Lookback 3/5/8, recency weighting on/off, outlier drop on/off. Also tried: committed-at-start × historical completion ratio, and a per-issue completion model (status at start, carried over, size, type) |
| Reason | The target is ±15%. Raw XD velocity swings 15 → 231 points between sprints |
| Before Metric | Lookback 5, unweighted: XD 47.8% / APIKIT 18.0% MAPE |
| After Metric | Lookback 3: 46.0 / 17.2. **Lookback 5 + recency: 46.5 / 16.7 (median 28.3 / 10.2)**. Lookback 8 + recency: 44.2 / 16.7. Commitment × ratio (XD): ~40%. Per-issue model (XD): 51.5% |
| Delta | ≤ 3.6 pts between variants (all within noise) |
| Keep/Revert | **Keep lookback 5 + recency weighting** (spec default; best APIKIT median). **Target not met on XD.** XD's sprint-to-sprint variation is the noise floor. Across all TAWOS projects with enough sprints, the best simple predictor misses by 30–60% MAPE (DM 57%, TIMOB 62%, MULE 50%, MESOS 33%) |

---

## Suggestions (validation window only)

### #9: Story points

| Field | Value |
| --- | --- |
| Component | Suggestion Agent: story points |
| Change | Neighbours 10 → 15, same issue type only, similarity × recency weighting (365-day decay), weighted median snapped to the project's point scale |
| Reason | The spec's advice: more similar issues, same-type filter, recency |
| Before Metric | Validation MAE 1.74 (n = 200) |
| After Metric | Validation MAE 1.51 (k = 20 same-type: 1.57; k = 30 any type: 1.56 on n = 100) |
| Delta | −0.23 MAE |
| Keep/Revert | **Keep.** Test: MAE 1.715, 75% within ±2, vs 1.825 for predicting the project's historical median |

### #10: Components

| Field | Value |
| --- | --- |
| Component | Suggestion Agent: components |
| Change | Suggest the single best component (it was up to 3), widen the vote to 30 neighbours with 180-day decay, and let the LLM choose among the top-5 voted candidates when the top vote share is below 60% |
| Reason | Precision is the metric, and runner-up components were mostly wrong |
| Before Metric | Validation precision 0.595 (n = 200) |
| After Metric | Top-1 + k = 30 + recency: 0.67. **+ LLM pick when share < 0.6: 0.745.** (Component-centroid blend: 0.64 → 0.65, reverted) |
| Delta | +0.15 precision |
| Keep/Revert | **Keep.** Test precision 0.735 |

### #11: Priority

| Field | Value |
| --- | --- |
| Component | Suggestion Agent: priority |
| Change | 40 neighbours with 90-day decay; turned off keyword urgency cues; added the reporter's own priority habits (same issue type, weight 4) |
| Reason | XD is about 85% Minor, so the vote almost always said Minor. Urgency keywords ("crash", "regression") over-escalated; reporters have consistent habits |
| Before Metric | Validation agreement 0.705 (n = 200) |
| After Metric | k = 40 + recency, cues off: 0.74. **+ reporter habit: 0.78.** (Recent-issues prior: no gain, reverted) |
| Delta | +0.075 |
| Keep/Revert | **Keep.** Test agreement 0.830 vs majority-class baseline 0.695 |

### #12: Assignee

| Field | Value |
| --- | --- |
| Component | Suggestion Agent: assignee |
| Change | Habitual self-assigners: if the reporter assigned ≥ 60% of their earlier issues to themselves, suggest the reporter. Otherwise use the similarity vote among active people, with a 0.3 reporter boost |
| Reason | 37–48% of issues are assigned to their reporter, concentrated in specific people. For reporters with a ≥ 60% self-assign history, 90% of their next issues go to them |
| Before Metric | Validation top-1 match 0.45 (top-3 0.735, n = 200) |
| After Metric | **0.63** (top-3 0.795). Active-window 60/90/180 d, k = 10/40, recency 90/365 d: 0.61–0.635 (no gain) |
| Delta | +0.18 |
| Keep/Revert | **Keep.** Test top-1 = 0.600 (n = 200) and 0.583 (n = 60). **Equal to the 60% target, not above it.** Top-3 0.79 |

---

## Safety, health and agents

### #13: Writer stale check vs TAWOS quoting

| Field | Value |
| --- | --- |
| Component | IssueWriter |
| Change | The optimistic-concurrency check compares *cleaned* text (TAWOS wraps titles/descriptions in quotes); description writes update both `Description` and `Description_Text` |
| Reason | The safety suite's "Execute 3 pending" case found that title/description operations were wrongly rejected as stale |
| Before Metric | Safety suite 13/14 PASS (execute applied 1 of 2 expected row changes) |
| After Metric | 14/14 PASS |
| Delta | +1 case; regression test added |
| Keep/Revert | **Keep** |

### #14: Sprint-health evaluation with controlled positives

| Field | Value |
| --- | --- |
| Component | Sprint Planner (health) evaluation |
| Change | Added a controlled test: 10 of 20 sampled sprints get "depends on" links from 60% of their issues to an unresolved issue, in a temporary DB copy |
| Reason | No real TAWOS sprint is > 50% blocked at its start (max 12.5%), so accuracy on real sprints only measures true negatives |
| Before Metric | 162 real sprints: 100% accuracy, 0 positives |
| After Metric | Controlled: 100% accuracy, 100% recall on 10 positives. Real: blocked ratios agree exactly with an independent SQL ground truth on all 162 sprints |
| Delta | Detection is now actually tested |
| Keep/Revert | **Keep** |

### #15: Crew robustness

| Field | Value |
| --- | --- |
| Component | Multi-agent crew |
| Change | (a) Locks around the shared SQLite connections (embedding cache, analytics, pending ops) and Chroma searches. (b) Context/Documentation task instructions make `release_blockers` authoritative for version questions |
| Reason | CrewAI ran tool calls concurrently, causing "database is locked/malformed" errors in a tool result. The release answer mixed in unrelated open bugs |
| Before Metric | 1 of 3 runs had tool errors; the release answer hedged with off-release issues |
| After Metric | 0 of 3 runs with tool errors; the release answer lists exactly the 11 open 2.0 M1 issues |
| Delta | – |
| Keep/Revert | **Keep** |
