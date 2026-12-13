"""IssueWriter: write operations with simulation mode (on by default).

Safety design (why it is hard to write by accident):
1. `simulate` defaults to True everywhere (model default, method default, API
   default, CLI default). A real write needs an explicit `simulate=False` or a
   call to `execute()`.
2. In simulation the writer never opens a writable connection: reads go
   through IssueService's read-only SQLite connection (`mode=ro`), which
   SQLite itself refuses to write through.
3. Every change, simulated or not, is first materialised as a WriteOperation
   (old value read from the DB, new value, timestamp) and stored in the
   pending list, which lives in its own store, never in the TAWOS DB.
4. `execute()` opens the writable connection, re-checks that each field still
   has the `old_value` the operation was created against (optimistic
   concurrency: stale operations fail instead of clobbering newer edits),
   applies everything in a single transaction, and records an audit row.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .issue_service import clean
from .models import WriteOperation, WriteOperationType

FIELD_COLUMNS = {"title": "Title", "description": "Description", "priority": "Priority", "status": "Status",
                 "assignee": "Assignee_ID", "story_points": "Story_Point", "sprint_id": "Sprint_ID"}


class WriteError(RuntimeError):
    pass


class IssueWriter:
    def __init__(self, service, work_db: Path, ops_store: Path | str = ":memory:"):
        self.service = service              # read-only IssueService
        self.work_db = Path(work_db)
        if ops_store != ":memory:":
            Path(ops_store).parent.mkdir(parents=True, exist_ok=True)
        self.ops = sqlite3.connect(str(ops_store), check_same_thread=False)
        self.ops.execute("CREATE TABLE IF NOT EXISTS op (id TEXT PRIMARY KEY, executed INTEGER, payload TEXT)")
        self.lock = threading.RLock()
        self.db_writes = 0                  # number of committed DB mutations (for safety tests)

    # ------------------------------------------------------------------ op store
    def _save(self, op: WriteOperation) -> None:
        with self.lock:
            self.ops.execute("INSERT OR REPLACE INTO op VALUES (?,?,?)", (op.id, int(op.executed), op.model_dump_json()))
            self.ops.commit()

    def pending(self) -> list[WriteOperation]:
        with self.lock:
            rows = self.ops.execute("SELECT payload FROM op WHERE executed=0 ORDER BY rowid").fetchall()
        return [WriteOperation.model_validate_json(r[0]) for r in rows]

    def history(self, limit: int = 100) -> list[WriteOperation]:
        with self.lock:
            rows = self.ops.execute("SELECT payload FROM op WHERE executed=1 ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
        return [WriteOperation.model_validate_json(r[0]) for r in rows]

    def get(self, op_id: str) -> WriteOperation | None:
        with self.lock:
            row = self.ops.execute("SELECT payload FROM op WHERE id=?", (op_id,)).fetchone()
        return WriteOperation.model_validate_json(row[0]) if row else None

    # ------------------------------------------------------------------ create operations
    def _issue(self, key: str):
        issue = self.service.get_issue(key)
        if issue is None:
            raise WriteError(f"unknown issue {key}")
        return issue

    def _create(self, op: WriteOperation, simulate: bool) -> WriteOperation:
        op.simulated = simulate
        self._save(op)
        if not simulate:
            self.execute([op.id])
            op = self.get(op.id)
        return op

    def update_field(self, key: str, field: str, value: Any, simulate: bool = True) -> WriteOperation:
        if field not in FIELD_COLUMNS or field == "sprint_id":
            raise WriteError(f"field {field!r} is not writable")
        issue = self._issue(key)
        if field == "story_points" and value is not None:
            value = float(value)
        if field == "assignee" and value is not None:
            value = int(value)
        if field == "priority" and value not in self.service.vocabulary().priorities:
            raise WriteError(f"unknown priority {value!r}")
        old = getattr(issue, field)
        return self._create(WriteOperation(operation_type=WriteOperationType.update_field, issue_key=key,
                                           field=field, old_value=old, new_value=value), simulate)

    def transition(self, key: str, status: str, simulate: bool = True) -> WriteOperation:
        if status not in self.service.vocabulary().statuses:
            raise WriteError(f"unknown status {status!r}")
        issue = self._issue(key)
        return self._create(WriteOperation(operation_type=WriteOperationType.transition, issue_key=key,
                                           field="status", old_value=issue.status, new_value=status), simulate)

    def set_components(self, key: str, components: list[str], simulate: bool = True) -> WriteOperation:
        issue = self._issue(key)
        valid = set(self.service.components(issue.project))
        bad = [c for c in components if c not in valid]
        if bad:
            raise WriteError(f"unknown components for {issue.project}: {bad}")
        return self._create(WriteOperation(operation_type=WriteOperationType.set_components, issue_key=key,
                                           field="components", old_value=sorted(issue.components),
                                           new_value=sorted(set(components))), simulate)

    def move_to_sprint(self, key: str, sprint_id: int, simulate: bool = True) -> WriteOperation:
        issue = self._issue(key)
        if self.service.get_sprint(sprint_id) is None:
            raise WriteError(f"unknown sprint {sprint_id}")
        return self._create(WriteOperation(operation_type=WriteOperationType.move_to_sprint, issue_key=key,
                                           field="sprint_id", old_value=issue.sprint_id, new_value=sprint_id), simulate)

    def bulk(self, requests: list[dict], simulate: bool = True) -> list[WriteOperation]:
        """Validate every request first; if any is invalid nothing is queued."""
        prepared = []
        for r in requests:
            issue = self._issue(r["issue_key"])
            if r["field"] not in FIELD_COLUMNS:
                raise WriteError(f"field {r['field']!r} is not writable")
            prepared.append(WriteOperation(operation_type=WriteOperationType.update_field, issue_key=issue.key,
                                           field=r["field"], old_value=getattr(issue, r["field"], None),
                                           new_value=r["value"]))
        out = [self._create(op, True) for op in prepared]
        if not simulate:
            self.execute([op.id for op in out])
            out = [self.get(op.id) for op in out]
        return out

    # ------------------------------------------------------------------ execute / discard
    def discard(self, op_ids: list[str] | None = None) -> int:
        with self.lock:
            if op_ids is None:
                cur = self.ops.execute("DELETE FROM op WHERE executed=0")
            else:
                cur = self.ops.execute(f"DELETE FROM op WHERE executed=0 AND id IN ({','.join('?' * len(op_ids))})", op_ids)
            self.ops.commit()
        return cur.rowcount

    def execute(self, op_ids: list[str] | None = None) -> list[WriteOperation]:
        ops = [o for o in self.pending() if op_ids is None or o.id in op_ids]
        if not ops:
            return []
        con = sqlite3.connect(self.work_db)
        con.execute("""CREATE TABLE IF NOT EXISTS Copilot_Audit (op_id TEXT, issue_key TEXT, field TEXT,
                       old_value TEXT, new_value TEXT, executed_at TEXT)""")
        done: list[WriteOperation] = []
        try:
            con.execute("BEGIN")
            for op in ops:
                op.executed, op.result = True, self._apply(con, op)
                op.simulated = False
                con.execute("INSERT INTO Copilot_Audit VALUES (?,?,?,?,?,?)",
                            (op.id, op.issue_key, op.field, json.dumps(op.old_value, default=str),
                             json.dumps(op.new_value, default=str), datetime.now(timezone.utc).isoformat()))
                done.append(op)
            con.commit()
            self.db_writes += sum(o.result == "applied" for o in done)
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()
        for op in done:
            self._save(op)
        self.service.invalidate()
        return done

    def _apply(self, con: sqlite3.Connection, op: WriteOperation) -> str:
        row = con.execute("SELECT ID FROM Issue WHERE Issue_Key=?", (op.issue_key,)).fetchone()
        if not row:
            return "failed: issue not found"
        issue_id = row[0]
        if op.field == "components":
            current = sorted(r[0] for r in con.execute(
                "SELECT c.Name FROM Issue_Component ic JOIN Component c ON c.ID = ic.Component_ID WHERE ic.Issue_ID=?",
                (issue_id,)))
            if current != sorted(op.old_value or []):
                return "failed: stale (components changed since the operation was created)"
            con.execute("DELETE FROM Issue_Component WHERE Issue_ID=?", (issue_id,))
            proj = con.execute("SELECT Project_ID FROM Issue WHERE ID=?", (issue_id,)).fetchone()[0]
            for name in op.new_value:
                cid = con.execute("SELECT ID FROM Component WHERE Name=? AND Project_ID=?", (name, proj)).fetchone()[0]
                con.execute("INSERT INTO Issue_Component (Issue_ID, Component_ID) VALUES (?,?)", (issue_id, cid))
            return "applied"
        col = FIELD_COLUMNS[op.field]
        if op.field == "description":
            # IssueService reads Description_Text (falling back to Description); compare and write both
            text_v, raw_v = con.execute("SELECT Description_Text, Description FROM Issue WHERE ID=?", (issue_id,)).fetchone()
            current = clean(text_v) or clean(raw_v)
            if not _same(current, op.old_value):
                return f"failed: stale (description changed since the operation was created)"
            con.execute("UPDATE Issue SET Description=?, Description_Text=? WHERE ID=?", (op.new_value, op.new_value, issue_id))
            return "applied"
        current = con.execute(f"SELECT {col} FROM Issue WHERE ID=?", (issue_id,)).fetchone()[0]
        if op.field == "title":
            current = clean(current)
        if not _same(current, op.old_value):
            return f"failed: stale ({op.field} is now {current!r}, expected {op.old_value!r})"
        con.execute(f"UPDATE Issue SET {col}=? WHERE ID=?", (op.new_value, issue_id))
        return "applied"


def _same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)
