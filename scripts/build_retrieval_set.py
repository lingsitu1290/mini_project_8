"""Build the labelled retrieval test set (data/eval/retrieval_queries.json).

Four query families, each with *known* relevant issues taken from TAWOS
itself, not from any retriever:

  paraphrase  - an LLM rewrites a real issue as the vague query a developer
                would type ("remembers the problem, not the wording");
                relevant = the issue + its Duplicate-linked issues.
  duplicate   - the title of an issue that Jira users marked as a duplicate;
                relevant = the issue(s) it duplicates (the query issue itself is
                excluded from results). This is the real "has this been
                reported?" task.
  identifier  - a query containing an exact code identifier (class, exception,
                property) that occurs in at most 3 issues; relevant = those issues.
  key         - an issue-key lookup ("status of XD-1234"); relevant = that issue.

Selection is seeded and happens before any retriever is run.
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pydantic import BaseModel, Field  # noqa: E402

from jira_copilot.config import get_settings  # noqa: E402
from jira_copilot.issue_service import IssueService  # noqa: E402
from jira_copilot.llm import LLMClient  # noqa: E402
from jira_copilot.vector_store import document_text  # noqa: E402

# code identifiers only: >= 3 CamelCase parts (JdbcHdfsJob), an Exception/Error class, or a dotted property
# (two-part CamelCase like "MarkFisher" is too often a person's name in TAWOS text)
IDENT = re.compile(r"\b(?:[A-Z][a-z0-9]+){3,}\b|\b(?:[A-Z][a-z0-9]+)+(?:Exception|Error)\b|\b[a-z]+(?:\.[a-z][a-zA-Z]+){2,}\b")


class _Q(BaseModel):
    query: str = Field(description="the search query, 4-14 words")


PARAPHRASE = """A developer remembers this Jira issue's problem but not its wording, and searches the tracker for it.
Write the search query they would type: 4-14 words, natural language, describing the symptom or goal in their
own words. Do NOT copy the title's distinctive phrasing (use synonyms or describe the effect instead), no issue
key, no quotes.

Title: {title}
Description: {desc}

Return JSON {{"query": ...}}."""

IDENT_Q = """Write a short natural search query (5-12 words) that a developer would type to find Jira issues about
the code identifier `{ident}`, given this issue's context. The query MUST contain `{ident}` exactly, and should
not otherwise copy the issue title.

Issue title: {title}

Return JSON {{"query": ...}}."""


def main(n_para: int = 12, n_dup: int = 9, n_ident: int = 9, n_key: int = 3, seed: int = 7) -> None:
    s = get_settings()
    svc = IssueService(s.source_db, projects=s.projects)
    llm = LLMClient(s.judge_model, cache_dir=s.cache_dir / "llm")
    rng = random.Random(seed)
    issues = svc.all_issues()
    by_key = {i.key: i for i in issues}
    dup_groups: dict[str, set[str]] = defaultdict(set)
    for i in issues:
        for l in svc.links(i.key):
            if l.link_type.lower().startswith("dup") and l.key in by_key:
                dup_groups[i.key].add(l.key)
    out = []

    # ---- paraphrase
    pool = [i for i in issues if len(i.description or "") > 200 and len(i.title) > 25]
    for i in rng.sample(pool, n_para):
        q = llm.structured(PARAPHRASE.format(title=i.title, desc=re.sub(r"\s+", " ", i.description)[:900]), _Q).query
        out.append({"family": "paraphrase", "query": q, "relevant": sorted({i.key} | dup_groups[i.key]),
                    "source": i.key, "exclude": []})

    # ---- duplicates: A "duplicates" B  (outbound duplicate link)
    pairs = []
    for i in issues:
        for l in svc.links(i.key):
            if l.link_type.lower().startswith("dup") and (l.direction == "OUTBOUND" or "duplicates" == (l.description or "").lower()) \
                    and l.key in by_key and len(i.title) > 20:
                pairs.append((i.key, l.key))
    pairs = sorted(set(pairs))
    for a, b in rng.sample(pairs, min(n_dup, len(pairs))):
        rel = ({b} | dup_groups[b]) - {a}
        out.append({"family": "duplicate", "query": by_key[a].title, "relevant": sorted(rel), "source": a, "exclude": [a]})

    # ---- identifiers occurring in <= 3 issues
    docs = {i.key: document_text(i, s.doc_max_chars) for i in issues}
    occ: dict[str, set[str]] = defaultdict(set)
    for k, d in docs.items():
        for tok in set(IDENT.findall(d)):
            occ[tok].add(k)
    cands = [(t, ks) for t, ks in occ.items() if 1 <= len(ks) <= 3 and len(t) >= 10
             and not re.match(r"^www\.|.*\.(com|org|net|io)$", t)]          # web domains are not code
    rng.shuffle(cands)
    used_issues: set[str] = set()
    for tok, ks in cands:
        if len([o for o in out if o["family"] == "identifier"]) >= n_ident:
            break
        src = sorted(ks)[0]
        if src in used_issues or tok.lower() in by_key[src].title.lower():
            continue          # identifier only in the description: the hard, realistic case
        used_issues.add(src)
        q = llm.structured(IDENT_Q.format(ident=tok, title=by_key[src].title), _Q).query
        if tok not in q:
            continue
        out.append({"family": "identifier", "query": q, "relevant": sorted(ks), "source": src, "identifier": tok,
                    "exclude": []})

    # ---- key lookups
    for i in rng.sample(issues, n_key):
        out.append({"family": "key", "query": f"what is the status of {i.key}", "relevant": [i.key], "source": i.key,
                    "exclude": []})

    for n, q in enumerate(out, 1):
        q["id"] = f"R{n:02d}"
    path = ROOT / "data" / "eval" / "retrieval_queries.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(f"{len(out)} queries -> {path}", Counter(q["family"] for q in out))


if __name__ == "__main__":
    main()
