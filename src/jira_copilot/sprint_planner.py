"""SprintPlanner: capacity, velocity, health and sprint composition.

Capacity:  total = sum(member.capacity * member.availability)   (default 10 pts/person)
Velocity:  completed story points per closed sprint (issues whose last sprint
           is that sprint and that were resolved by the sprint's completion,
           plus a grace day). Committed = all estimated points in the sprint.
Prediction: recency-weighted mean of the last N sprints' velocity (weights
           1..N, newest heaviest) with sprints that are statistical outliers
           (|z| > 2 within the window) left out. See ITERATION_LOG #7-#8.
Health:    flags blocked work (> 50% of issues blocked by an unresolved
           dependency), unestimated work (> 30%), assignee overload (> 120% of
           their capacity) and unresolved Blocker/Critical bugs.
Plan:      greedy fill by priority, then dependency order, then a best-fit pass
           so the plan lands at 80-100% of capacity without overloading anyone.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import timedelta

import numpy as np
from pydantic import BaseModel, Field

from .models import Issue, Sprint, TeamMember, VelocityData, VelocityReport


MAX_POINTS = 40.0


class SprintHealth(BaseModel):
    sprint_id: int
    sprint_name: str
    issue_count: int
    total_points: float
    blocked_issues: list[str]
    blocked_ratio: float
    unestimated_ratio: float
    overloaded_assignees: dict[str, float]
    critical_open_bugs: list[str]
    risks: list[str]
    at_risk: bool
    health_score: float = Field(ge=0, le=1)


class PlannedIssue(BaseModel):
    key: str
    title: str
    priority: str | None
    story_points: float
    assignee: int | None
    reason: str


class SprintPlan(BaseModel):
    project: str
    capacity: float
    capacity_source: str
    predicted_velocity: float | None
    planned_points: float
    utilization: float
    issues: list[PlannedIssue]
    deferred: list[dict]
    member_load: dict[str, float]
    warnings: list[str] = Field(default_factory=list)


class SprintPlanner:
    def __init__(self, service, lookback: int = 5, default_capacity: float = 10.0, recency_weighting: bool = True,
                 drop_outliers: bool = True, min_sprint_points: float = 20.0):
        self.service, self.lookback, self.default_capacity = service, lookback, default_capacity
        self.min_sprint_points = min_sprint_points
        self.recency_weighting, self.drop_outliers = recency_weighting, drop_outliers

    # ------------------------------------------------------------------ capacity
    def capacity(self, members: list[TeamMember]) -> float:
        return float(sum((m.capacity or self.default_capacity) * m.availability for m in members))

    # ------------------------------------------------------------------ velocity
    def sprint_velocity(self, sprint: Sprint) -> VelocityData:
        """completed = points of the sprint's issues resolved by its completion (+1 day grace);
        committed = points in the sprint at its start (reconstructed from the change log).
        Estimates above MAX_POINTS are data errors in TAWOS (e.g. a 2567-point story) and are capped."""
        issues = self.service.sprint_issues(sprint.id)
        done_by = (sprint.complete_date or sprint.end_date)
        pts = lambda i: min(i.story_points or 0.0, MAX_POINTS)
        scope = self.service.sprint_scope_at(sprint.id, sprint.start_date + timedelta(hours=12)) \
            if sprint.start_date else issues
        committed = sum(pts(i) for i in scope)
        completed = 0.0
        for i in issues:
            if not i.story_points:
                continue
            resolved_in_time = i.resolved is not None and (done_by is None or i.resolved <= done_by + timedelta(days=1))
            if i.is_done and resolved_in_time:
                completed += pts(i)
        return VelocityData(sprint_id=sprint.id, sprint_name=sprint.name, committed_points=committed,
                            completed_points=completed, completion_rate=completed / committed if committed else 0.0,
                            issue_count=len(issues), start_date=sprint.start_date)

    def history(self, project: str, min_points: float | None = None) -> list[VelocityData]:
        """Closed sprints in chronological order. Sprints that delivered < min_points (project wind-down,
        holiday or aborted sprints, e.g. XD's last sprints with 1-16 points) are not representative of the
        team's pace and are skipped, both as history and as test targets (ITERATION_LOG #7)."""
        min_points = self.min_sprint_points if min_points is None else min_points
        out = []
        for s in self.service.sprints(project):
            if (s.state or "").lower() != "closed" or not s.start_date:
                continue
            v = self.sprint_velocity(s)
            if v.completed_points >= min_points:
                out.append(v)
        return sorted(out, key=lambda v: v.start_date)

    def predict(self, previous: list[float]) -> float:
        window = list(previous[-self.lookback:])
        if not window:
            return 0.0
        arr = np.array(window, dtype=float)
        keep = np.ones(len(arr), dtype=bool)
        if self.drop_outliers and len(arr) >= 4:
            z = (arr - arr.mean()) / (arr.std() + 1e-9)
            keep = np.abs(z) <= 2.0 - 1e-9
        weights = np.arange(1, len(arr) + 1, dtype=float) if self.recency_weighting else np.ones(len(arr))
        return float(np.average(arr[keep], weights=weights[keep]))

    def velocity_report(self, project: str) -> VelocityReport:
        hist = self.history(project)
        recent = hist[-self.lookback:]
        vel = [v.completed_points for v in hist]
        avg = float(np.mean([v.completed_points for v in recent])) if recent else 0.0
        trend = "stable"
        if len(recent) >= 3:
            slope = np.polyfit(np.arange(len(recent)), [v.completed_points for v in recent], 1)[0]
            if abs(slope) > 0.05 * max(avg, 1):
                trend = "improving" if slope > 0 else "declining"
        return VelocityReport(project=project, sprints=recent, average_velocity=round(avg, 2),
                              predicted_velocity=round(self.predict(vel), 2),
                              average_completion_rate=round(float(np.mean([v.completion_rate for v in recent])) if recent else 0.0, 3),
                              trend=trend, lookback=self.lookback)

    def backtest(self, project: str, n_test: int = 10) -> list[dict]:
        """Walk-forward: predict each of the last n_test sprints from the sprints before it."""
        hist = self.history(project)
        out = []
        for i in range(max(self.lookback, len(hist) - n_test), len(hist)):
            prev = [v.completed_points for v in hist[:i]]
            pred, actual = self.predict(prev), hist[i].completed_points
            out.append({"sprint_id": hist[i].sprint_id, "name": hist[i].sprint_name, "actual": actual,
                        "start": hist[i].start_date.strftime("%Y-%m-%d") if hist[i].start_date else None,
                        "predicted": round(pred, 2), "error_pct": round((pred - actual) / actual * 100, 2) if actual else 0.0,
                        "committed": hist[i].committed_points})
        return out

    # ------------------------------------------------------------------ health
    def health(self, sprint_id: int, members: list[TeamMember] | None = None, as_of=None) -> SprintHealth:
        sprint = self.service.get_sprint(sprint_id)
        issues = self.service.sprint_issues(sprint_id)
        as_of = as_of or sprint.start_date
        n = len(issues) or 1
        blocked = [i.key for i in issues if self.service.is_blocked(i.key, as_of=as_of)]
        unest = [i.key for i in issues if not i.story_points]
        load: dict[int, float] = defaultdict(float)
        for i in issues:
            if i.assignee is not None:
                load[i.assignee] += i.story_points or 0
        caps = {m.id: (m.capacity or self.default_capacity) * m.availability for m in (members or [])}
        total_pts = sum(i.story_points or 0 for i in issues)
        overloaded = {}
        for uid, pts in load.items():
            cap = caps.get(uid)
            limit = cap * 1.2 if cap else max(self.default_capacity * 1.2, 0.5 * total_pts if len(load) > 2 else float("inf"))
            if pts > limit:
                overloaded[str(uid)] = pts
        crit = [i.key for i in issues if (i.issue_type or "").lower() == "bug" and i.priority in ("Blocker", "Critical")
                and not (i.resolved and as_of and i.resolved <= as_of)]
        risks = []
        if len(blocked) / n > 0.5:
            risks.append(f"{len(blocked)}/{len(issues)} issues blocked by unresolved dependencies")
        if len(unest) / n > 0.3:
            risks.append(f"{len(unest) / n:.0%} of issues unestimated")
        if overloaded:
            risks.append("overloaded assignees: " + ", ".join(f"user {u} ({p:.0f} pts)" for u, p in overloaded.items()))
        if crit:
            risks.append(f"{len(crit)} unresolved Blocker/Critical bugs")
        score = 1.0 - min(1.0, 0.5 * len(blocked) / n + 0.25 * (len(unest) / n > 0.3) + 0.15 * bool(overloaded) + 0.1 * bool(crit))
        return SprintHealth(sprint_id=sprint_id, sprint_name=sprint.name, issue_count=len(issues), total_points=total_pts,
                            blocked_issues=blocked, blocked_ratio=round(len(blocked) / n, 3),
                            unestimated_ratio=round(len(unest) / n, 3), overloaded_assignees=overloaded,
                            critical_open_bugs=crit, risks=risks, at_risk=len(blocked) / n > 0.5 or len(risks) >= 3,
                            health_score=round(max(score, 0.0), 3))

    # ------------------------------------------------------------------ plan
    def plan(self, project: str, members: list[TeamMember] | None = None, candidates: list[Issue] | None = None,
             capacity_override: float | None = None) -> SprintPlan:
        report = self.velocity_report(project)
        warnings = []
        if capacity_override:
            cap, source = capacity_override, "override"
        elif members:
            cap, source = self.capacity(members), "team capacity (sum of capacity x availability)"
            if report.predicted_velocity and cap > 1.3 * report.predicted_velocity:
                warnings.append(f"team capacity {cap:.0f} is well above predicted velocity "
                                f"{report.predicted_velocity:.0f}; consider planning to velocity")
        else:
            cap, source = report.predicted_velocity, f"predicted velocity (last {self.lookback} sprints)"
        if candidates is None:
            candidates = self.service.backlog(project)
        member_caps = {m.id: (m.capacity or self.default_capacity) * m.availability for m in (members or [])}
        prio = {p: r for r, p in enumerate(self.service.priority_order())}
        candidate_keys = {c.key for c in candidates}

        def blocked_by_outside(i: Issue) -> bool:
            return any(b not in candidate_keys for b in self.service.unresolved_blockers(i.key))

        pool = sorted([c for c in candidates if c.story_points],
                      key=lambda i: (prio.get(i.priority, 99), blocked_by_outside(i), i.created or 0))
        plan: list[PlannedIssue] = []
        deferred: list[dict] = []
        load: dict = defaultdict(float)
        used = 0.0
        planned_keys: set[str] = set()

        def fits(i: Issue) -> str | None:
            if used + i.story_points > cap + 1e-9:
                return "exceeds remaining capacity"
            if member_caps and i.assignee in member_caps and load[i.assignee] + i.story_points > member_caps[i.assignee] * 1.0 + 1e-9:
                return f"assignee user {i.assignee} would be over capacity"
            if blocked_by_outside(i):
                return "blocked by an unresolved issue outside the sprint"
            return None

        for i in pool:                          # pass 1: priority order
            why = fits(i)
            if why:
                deferred.append({"key": i.key, "story_points": i.story_points, "reason": why})
                continue
            plan.append(PlannedIssue(key=i.key, title=i.title, priority=i.priority, story_points=i.story_points,
                                     assignee=i.assignee, reason=f"priority {i.priority}"))
            used += i.story_points
            load[i.assignee] += i.story_points
            planned_keys.add(i.key)
        if cap and used / cap < 0.8:            # pass 2: best fit to reach the 80% floor
            for d in sorted(deferred, key=lambda d: -d["story_points"]):
                i = next(c for c in pool if c.key == d["key"])
                if i.key not in planned_keys and fits(i) is None:
                    plan.append(PlannedIssue(key=i.key, title=i.title, priority=i.priority, story_points=i.story_points,
                                             assignee=i.assignee, reason="best fit for remaining capacity"))
                    used += i.story_points
                    load[i.assignee] += i.story_points
                    planned_keys.add(i.key)
            deferred = [d for d in deferred if d["key"] not in planned_keys]
        util = used / cap if cap else 0.0
        if util < 0.8:
            warnings.append(f"only {util:.0%} of capacity could be filled from the {len(pool)} estimated candidates")
        unest = [c.key for c in candidates if not c.story_points]
        if unest:
            warnings.append(f"{len(unest)} candidate issues are unestimated and were not planned")
        return SprintPlan(project=project, capacity=round(cap, 2), capacity_source=source,
                          predicted_velocity=report.predicted_velocity, planned_points=used, utilization=round(util, 3),
                          issues=plan, deferred=deferred[:50], member_load={str(k): v for k, v in load.items()},
                          warnings=warnings)
