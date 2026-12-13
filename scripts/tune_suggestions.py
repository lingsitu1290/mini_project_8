"""Tune the retrieval-based suggestion types on the VALIDATION window only
(each project's issues from 55-75% of its timeline). Writes results/suggestion_tuning.json.
The test window (last 25%) is never touched here."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate as ev  # noqa: E402


def score(c, kind: str, n: int = 200) -> float:
    e = c.engine
    issues = ev._test_issues(c, kind, n, seed=3, window="validation")
    if kind == "story_points":
        errs = [abs(s.suggested_value - i.story_points) for i in issues
                if (s := e.story_points(i)).suggested_value is not None]
        return round(float(np.mean(errs)), 3), round(float(np.mean([x <= 2 for x in errs])), 3)
    if kind == "components":
        p = [len(set(s.suggested_value) & set(i.components)) / len(s.suggested_value) for i in issues
             if (s := e.components(i)).suggested_value]
        return round(float(np.mean(p)), 3), len(p)
    if kind == "priority":
        return round(float(np.mean([e.priority(i).suggested_value == i.priority for i in issues])), 3), len(issues)
    if kind == "assignee":
        r = [(s.suggested_value == i.assignee, str(i.assignee) in s.evidence[:3]) for i in issues
             for s in [e.assignee(i)]]
        return round(float(np.mean([a for a, _ in r])), 3), round(float(np.mean([b for _, b in r])), 3)


def main():
    c = ev._copilot()
    e = c.engine
    out = {}

    def trial(kind, label, **attrs):
        saved = {}
        for k, v in attrs.items():
            if k.startswith("rec_"):
                saved[k] = e.recency_days[k[4:]]
                e.recency_days[k[4:]] = v
            elif k.startswith("s_"):
                saved[k] = getattr(e.s, k[2:])
                object.__setattr__(e.s, k[2:], v)
            else:
                saved[k] = getattr(e, k)
                setattr(e, k, v)
        r = score(c, kind)
        out.setdefault(kind, []).append({"variant": label, "result": r})
        print(f"{kind:12s} {label:40s} {r}", flush=True)
        for k, v in saved.items():
            if k.startswith("rec_"):
                e.recency_days[k[4:]] = v
            elif k.startswith("s_"):
                object.__setattr__(e.s, k[2:], v)
            else:
                setattr(e, k, v)

    # round 5: assignee only (validation, n=200); current config = self-assign>=0.6, reporter 0.3, k=20, rec 180, active 120d
    trial("assignee", "current")
    for d in (60, 90, 180):
        trial("assignee", f"active window {d}d", active_days=d)
    for k in (10, 40):
        trial("assignee", f"k={k}", s_assignee_neighbors=k)
    for r in (90, 365):
        trial("assignee", f"recency {r}d", rec_assignee=r)
    trial("assignee", "self-assign>=0.55", self_assign_threshold=0.55)
    (ROOT / "results" / "suggestion_tuning_round5.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
