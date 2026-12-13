"""IssueService: SQLAlchemy data access over the TAWOS SQLite export.

Reads go through a *read-only* connection (`mode=ro`): SQLite itself refuses
any write through it, which is the first layer of simulation safety. Rows are
normalised into the Pydantic models in models.py."""
from __future__ import annotations

import threading
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import create_engine, text

from .models import Comment, Issue, LinkedIssue, Sprint
from .query_parser import Vocabulary

PRIORITY_ORDER = ["Blocker", "Critical", "Major", "Minor", "Trivial"]
DONE = {"done", "closed", "resolved", "complete", "completed"}
BLOCKING_LINKS = ("depend", "block")


def clean(v: str | None) -> str | None:
    """TAWOS stores text fields wrapped in quotes ("title", \"\"\"description\"\"\"); strip them."""
    if v is None:
        return None
    v = v.strip()
    for _ in range(3):
        if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
            v = v[1:-1].strip()
    return v or None


def _dt(v) -> datetime | None:
    if v in (None, "", "0000-00-00 00:00:00"):
        return None
    if isinstance(v, datetime):
        return v
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d"):
        try:
            return datetime.strptime(str(v)[:26], fmt)
        except ValueError:
            continue
    return None


class IssueService:
    def __init__(self, db_path: Path | str, projects: list[str] | None = None):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"{self.db_path} not found - run scripts/convert_tawos.py first")
        self.engine = create_engine(f"sqlite:///file:{self.db_path}?mode=ro&uri=true",
                                    connect_args={"check_same_thread": False})
        self._lock = threading.RLock()
        all_projects = {r[1]: r[0] for r in self._q("SELECT ID, Project_Key FROM Project")}
        self.project_ids = {k: v for k, v in all_projects.items() if not projects or k in projects}
        self.project_keys = {v: k for k, v in self.project_ids.items()}
        self._load()

    # ------------------------------------------------------------------ low level
    def _q(self, sql: str, params: dict | None = None) -> list[tuple]:
        with self._lock, self.engine.connect() as con:
            return [tuple(r) for r in con.execute(text(sql), params or {})]

    def invalidate(self) -> None:
        """Reload after writes were executed against the working DB."""
        self._load()

    def _load(self) -> None:
        """Load the (small) issue table for the selected projects into memory once."""
        pids = ",".join(str(p) for p in self.project_ids.values()) or "-1"
        comps = defaultdict(list)
        for iid, name in self._q(f"""SELECT ic.Issue_ID, c.Name FROM Issue_Component ic JOIN Component c
                                     ON c.ID = ic.Component_ID WHERE c.Project_ID IN ({pids})"""):
            comps[iid].append(name)
        fixv = defaultdict(list)
        for iid, name in self._q(f"""SELECT f.Issue_ID, v.Name FROM Fix_Version f JOIN Version v
                                     ON v.ID = f.Fix_Version_ID WHERE v.Project_ID IN ({pids})"""):
            fixv[iid].append(name)
        sprints = {r[0]: r[1] for r in self._q(f"SELECT ID, Name FROM Sprint WHERE Project_ID IN ({pids})")}
        rows = self._q(f"""SELECT ID, Issue_Key, Project_ID, Title, Description_Text, Type, Status, Priority, Resolution,
                                  Assignee_ID, Reporter_ID, Creation_Date, Last_Updated, Resolution_Date, Story_Point,
                                  Sprint_ID, Pull_Request_URL, Description
                           FROM Issue WHERE Project_ID IN ({pids})""")
        self._issues: dict[str, Issue] = {}
        self._by_id: dict[int, str] = {}
        for (iid, key, pid, title, desc_text, typ, status, prio, res, asg, rep, created, updated, resolved, sp,
             sprint_id, pr, desc_raw) in rows:
            issue = Issue(id=iid, key=key, project=self.project_keys[pid], title=clean(title) or "",
                          description=clean(desc_text) or clean(desc_raw), issue_type=typ, status=status, priority=prio,
                          resolution=res, assignee=asg, reporter=rep, created=_dt(created), updated=_dt(updated),
                          resolved=_dt(resolved), components=sorted(comps.get(iid, [])),
                          fix_versions=fixv.get(iid, []), story_points=float(sp) if sp not in (None, "") else None,
                          sprint_id=sprint_id, sprint=sprints.get(sprint_id), pull_request_url=pr or None)
            self._issues[key] = issue
            self._by_id[iid] = key
        self._links = defaultdict(list)
        for iid, target, name, desc, direction in self._q(
                f"""SELECT l.Issue_ID, l.Target_Issue_ID, l.Name, l.Description, l.Direction FROM Issue_Link l
                    JOIN Issue i ON i.ID = l.Issue_ID WHERE i.Project_ID IN ({pids})"""):
            self._links[iid].append((target, name or "", desc or "", direction or ""))
        self._sev = None
        self._by_project_time = {}
        self.get_sprint.cache_clear()
        self.vocabulary.cache_clear()

    # ------------------------------------------------------------------ issues
    def get_issue(self, key: str, with_comments: bool = False) -> Issue | None:
        issue = self._issues.get(key)
        if issue is None or not with_comments:
            return issue
        rows = self._q("SELECT Author_ID, Comment_Text, Comment, Creation_Date FROM Comment WHERE Issue_ID=:i "
                       "ORDER BY Creation_Date", {"i": issue.id})
        return issue.model_copy(update={"comments": [Comment(author_id=a, body=(clean(t) or clean(c) or ""), created=_dt(d))
                                                     for a, t, c, d in rows]})

    def all_issues(self, projects: list[str] | None = None) -> list[Issue]:
        return [i for i in self._issues.values() if not projects or i.project in projects]

    def find_issues(self, filters: dict[str, Any], limit: int = 50) -> list[Issue]:
        out = []
        for i in self._issues.values():
            if self._match(i, filters):
                out.append(i)
                if len(out) >= limit:
                    break
        return out

    @staticmethod
    def _match(i: Issue, f: dict[str, Any]) -> bool:
        def ok(val, want):
            if want is None:
                return True
            if isinstance(want, (list, tuple, set)):
                return val in want
            return val == want
        return (ok(i.project, f.get("project")) and ok(i.status, f.get("status")) and ok(i.priority, f.get("priority"))
                and ok(i.issue_type, f.get("issue_type")) and ok(i.assignee, f.get("assignee"))
                and ok(i.sprint_id, f.get("sprint_id"))
                and (not f.get("component") or f["component"] in i.components)
                and (not f.get("status_not_in") or i.status not in f["status_not_in"]))

    def history_mask(self, keys: list[str], issue: Issue, require: str | None = None) -> np.ndarray:
        """Issues usable as evidence for `issue`: same project, created before it, and (optionally) with the
        field we want to learn from (story_points / components / priority / assignee) filled in."""
        cut = issue.created or datetime.max
        mask = np.zeros(len(keys), dtype=bool)
        for n, k in enumerate(keys):
            o = self._issues.get(k)
            if o is None or o.project != issue.project or o.key == issue.key:
                continue
            if o.created and o.created >= cut:
                continue
            if require == "story_points" and not o.story_points:
                continue
            if require == "components" and not o.components:
                continue
            if require == "priority" and not o.priority:
                continue
            if require == "assignee" and o.assignee is None:
                continue
            mask[n] = True
        return mask

    def recent_issues(self, project: str, before: datetime | None, n: int = 30) -> list[Issue]:
        """The project's n most recently created issues before a moment (time-aware priors)."""
        if not hasattr(self, "_by_project_time"):
            self._by_project_time = {}
        if project not in self._by_project_time:
            self._by_project_time[project] = sorted((i for i in self._issues.values() if i.project == project and i.created),
                                                    key=lambda i: i.created)
        lst = self._by_project_time[project]
        if before is None:
            return lst[-n:]
        import bisect
        idx = bisect.bisect_left([i.created for i in lst], before)
        return lst[max(0, idx - n):idx]

    def self_assign_rate(self, project: str, reporter: int, before: datetime | None) -> tuple[float, int]:
        """Share of a reporter's earlier (assigned) issues that they assigned to themselves."""
        hist = [i for i in self.recent_issues(project, before, n=10 ** 9) if i.reporter == reporter and i.assignee is not None]
        return (sum(i.assignee == reporter for i in hist) / len(hist), len(hist)) if hist else (0.0, 0)

    def reporter_priorities(self, project: str, reporter: int, issue_type: str | None, before: datetime | None) -> dict[str, int]:
        hist = [i for i in self.recent_issues(project, before, n=10 ** 9) if i.reporter == reporter and i.priority]
        same = [i for i in hist if i.issue_type == issue_type]
        return dict(Counter(i.priority for i in (same if len(same) >= 3 else hist)))

    def story_point_values(self, project: str) -> dict[float, int]:
        return dict(Counter(i.story_points for i in self._issues.values() if i.project == project and i.story_points))

    # ------------------------------------------------------------------ links / context
    def links(self, key: str) -> list[LinkedIssue]:
        issue = self._issues.get(key)
        if not issue:
            return []
        out = []
        for target, name, desc, direction in self._links.get(issue.id, []):
            tkey = self._by_id.get(target)
            t = self._issues.get(tkey) if tkey else None
            if t is None:
                row = self._q("SELECT Issue_Key, Title, Status FROM Issue WHERE ID=:i", {"i": target})
                if not row:
                    continue
                tkey, title, status = row[0]
                title = clean(title)
            else:
                title, status = t.title, t.status
            out.append(LinkedIssue(key=tkey, title=title or "", status=status, link_type=name, direction=direction,
                                   description=desc))
        return out

    def unresolved_blockers(self, key: str, as_of: datetime | None = None) -> list[str]:
        """Issues this one depends on / is blocked by that are not resolved (as of a date, if given)."""
        out = []
        for l in self.links(key):
            name, desc = l.link_type.lower(), (l.description or "").lower()
            blocking = (name.startswith("depend") and ("depends on" in desc or l.direction == "OUTBOUND")) or \
                       (name.startswith("block") and ("blocked by" in desc or l.direction == "INBOUND"))
            if not blocking:
                continue
            t = self._issues.get(l.key)
            if t is not None:
                done_then = t.resolved is not None and (as_of is None or t.resolved <= as_of) and t.is_done
                if as_of is not None and t.created and t.created > as_of:
                    continue
                if not done_then:
                    out.append(l.key)
            elif (l.status or "").lower() not in DONE:
                out.append(l.key)
        return out

    def is_blocked(self, key: str, as_of: datetime | None = None) -> bool:
        i = self._issues.get(key)
        if i and (i.status or "").lower() == "blocked":
            return True
        return bool(self.unresolved_blockers(key, as_of))

    def status_history(self, key: str) -> list[dict]:
        issue = self._issues.get(key)
        if not issue:
            return []
        rows = self._q("""SELECT Creation_Date, From_String, To_String FROM Change_Log
                          WHERE Issue_ID=:i AND lower(Field)='status' ORDER BY Creation_Date""", {"i": issue.id})
        return [{"when": str(d) if d else None, "from_status": f, "to_status": t} for d, f, t in rows]

    def open_count_for_component(self, project: str, component: str) -> int:
        return sum(1 for i in self._issues.values() if i.project == project and component in i.components and not i.is_done)

    # ------------------------------------------------------------------ people
    def active_assignees(self, project: str, when: datetime | None, days: int = 120) -> set[int]:
        if when is None:
            return set()
        lo = when - timedelta(days=days)
        return {i.assignee for i in self._issues.values() if i.project == project and i.assignee is not None
                and i.created and lo <= i.created < when}

    def component_experts(self, project: str, component: str, before: datetime | None = None, days: int = 365) -> dict[int, int]:
        lo = before - timedelta(days=days) if before else None
        c = Counter(i.assignee for i in self._issues.values() if i.project == project and component in i.components
                    and i.assignee is not None and (before is None or (i.created and lo <= i.created < before)))
        return dict(c)

    def user_workload(self, user_id: int) -> dict:
        mine = [i for i in self._issues.values() if i.assignee == user_id]
        open_ = [i for i in mine if not i.is_done]
        return {"user_id": user_id, "assigned": len(mine), "open": len(open_),
                "open_points": sum(i.story_points or 0 for i in open_),
                "components": Counter(c for i in mine for c in i.components).most_common(5),
                "open_issues": [i.key for i in open_[:20]]}

    # ------------------------------------------------------------------ sprints
    def sprints(self, project: str) -> list[Sprint]:
        pid = self.project_ids.get(project)
        rows = self._q("""SELECT ID, Name, State, Start_Date, End_Date, Activated_Date, Complete_Date FROM Sprint
                          WHERE Project_ID=:p ORDER BY Start_Date""", {"p": pid})
        return [Sprint(id=r[0], name=r[1], state=r[2], start_date=_dt(r[3]), end_date=_dt(r[4]),
                       activated_date=_dt(r[5]), complete_date=_dt(r[6]), project=project) for r in rows]

    @lru_cache(maxsize=4096)
    def get_sprint(self, sprint_id: int) -> Sprint | None:
        r = self._q("""SELECT ID, Name, State, Start_Date, End_Date, Activated_Date, Complete_Date, Project_ID
                       FROM Sprint WHERE ID=:i""", {"i": sprint_id})
        if not r:
            return None
        r = r[0]
        return Sprint(id=r[0], name=r[1], state=r[2], start_date=_dt(r[3]), end_date=_dt(r[4]), activated_date=_dt(r[5]),
                      complete_date=_dt(r[6]), project=self.project_keys.get(r[7]))

    def find_sprint(self, project: str, ref: str) -> Sprint | None:
        sp = self.sprints(project)
        for s in sp:
            if s.name.lower().endswith(f" {ref}".lower()) or s.name == ref or str(s.id) == ref:
                return s
        return None

    def _sprint_events(self) -> dict[int, list[tuple[datetime, set[str]]]]:
        """Sprint-membership history per issue from the change log (To_Value = sprint JiraID list)."""
        if getattr(self, "_sev", None) is None:
            pids = ",".join(str(p) for p in self.project_ids.values()) or "-1"
            ev: dict[int, list] = defaultdict(list)
            for iid, d, tv in self._q(f"""SELECT c.Issue_ID, c.Creation_Date, c.To_Value FROM Change_Log c
                                          JOIN Issue i ON i.ID = c.Issue_ID WHERE i.Project_ID IN ({pids})
                                          AND c.Field = 'Sprint' ORDER BY c.Creation_Date"""):
                ev[iid].append((_dt(d), {x.strip() for x in (tv or "").split(",") if x.strip()}))
            self._sev = ev
            self._jira = {r[0]: str(r[1]) for r in self._q(f"SELECT ID, JiraID FROM Sprint WHERE Project_ID IN ({pids})")}
        return self._sev

    def sprint_scope_at(self, sprint_id: int, when: datetime) -> list[Issue]:
        """Issues that were in the sprint at a moment in time (reconstructed from the change log).
        Falls back to final membership when the change log has no sprint history."""
        events = self._sprint_events()
        jira = self._jira.get(sprint_id)
        if not events or jira is None:
            return self.sprint_issues(sprint_id)
        out = []
        for iid, evs in events.items():
            cur: set[str] = set()
            for d, sprints in evs:
                if d and d <= when:
                    cur = sprints
            if jira in cur and (key := self._by_id.get(iid)):
                out.append(self._issues[key])
        return out

    def sprint_issues(self, sprint_id: int) -> list[Issue]:
        return [i for i in self._issues.values() if i.sprint_id == sprint_id]

    def backlog(self, project: str) -> list[Issue]:
        """Open, estimated, not-in-an-active-sprint issues: candidates for the next sprint."""
        return [i for i in self._issues.values() if i.project == project and not i.is_done
                and (i.sprint_id is None or (self.get_sprint(i.sprint_id) and
                                             (self.get_sprint(i.sprint_id).state or "").lower() != "active"))]

    # ------------------------------------------------------------------ versions
    def versions(self, project: str) -> list[dict]:
        rows = self._q("SELECT ID, Name, Release_Date, Released FROM Version WHERE Project_ID=:p ORDER BY Release_Date",
                       {"p": self.project_ids.get(project)})
        return [{"id": r[0], "name": r[1], "release_date": r[2], "released": r[3]} for r in rows]

    def issues_for_version(self, project: str, version: str) -> list[Issue]:
        v = version.strip().lower()
        out = [i for i in self._issues.values() if i.project == project and any(f.lower() == v for f in i.fix_versions)]
        if not out:   # tolerate "1.0 GA" vs "1.0.0.GA" style differences
            norm = lambda s: "".join(ch for ch in s.lower() if ch.isalnum())
            out = [i for i in self._issues.values() if i.project == project and any(norm(f) == norm(version) for f in i.fix_versions)]
        return out

    # ------------------------------------------------------------------ vocab / stats
    def components(self, project: str) -> list[str]:
        return [r[0] for r in self._q("SELECT Name FROM Component WHERE Project_ID=:p ORDER BY Name",
                                      {"p": self.project_ids.get(project)})]

    def priority_order(self) -> list[str]:
        present = {i.priority for i in self._issues.values() if i.priority}
        return [p for p in PRIORITY_ORDER if p in present] + sorted(present - set(PRIORITY_ORDER))

    def majority_priority(self, project: str) -> str:
        c = Counter(i.priority for i in self._issues.values() if i.project == project and i.priority)
        return c.most_common(1)[0][0] if c else "Major"

    @lru_cache(maxsize=1)
    def vocabulary(self) -> Vocabulary:
        issues = self._issues.values()
        names = {}
        for key, pid in self.project_ids.items():
            names[key.lower()] = key
            row = self._q("SELECT Name FROM Project WHERE ID=:p", {"p": pid})
            if row and row[0][0]:
                names[row[0][0].lower()] = key
        comps = sorted({c for k in self.project_ids for c in self.components(k)})
        vers = sorted({v["name"] for k in self.project_ids for v in self.versions(k) if v["name"]})
        return Vocabulary(projects=names, statuses=sorted({i.status for i in issues if i.status}),
                          priorities=self.priority_order(), issue_types=sorted({i.issue_type for i in issues if i.issue_type}),
                          components=comps, versions=vers)

    def projects(self) -> list[dict]:
        out = []
        for key, pid in self.project_ids.items():
            row = self._q("SELECT Name FROM Project WHERE ID=:p", {"p": pid})
            n = sum(1 for i in self._issues.values() if i.project == key)
            out.append({"key": key, "name": row[0][0] if row else key, "issues": n})
        return out

    def stats(self) -> dict:
        issues = list(self._issues.values())
        n = len(issues) or 1
        return {"issues": len(issues), "projects": list(self.project_ids),
                "with_description": round(sum(bool(i.description) for i in issues) / n, 3),
                "with_story_points": round(sum(i.story_points is not None for i in issues) / n, 3),
                "with_assignee": round(sum(i.assignee is not None for i in issues) / n, 3),
                "with_sprint": round(sum(i.sprint_id is not None for i in issues) / n, 3),
                "with_components": round(sum(bool(i.components) for i in issues) / n, 3),
                "types": Counter(i.issue_type for i in issues).most_common(),
                "statuses": Counter(i.status for i in issues).most_common(),
                "priorities": Counter(i.priority for i in issues).most_common()}
