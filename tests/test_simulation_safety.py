"""Simulation safety: zero database writes while simulation is on."""
import hashlib
import sqlite3

import pytest

from jira_copilot.writer import WriteError


def _digest(path) -> str:
    con = sqlite3.connect(path)
    h = hashlib.sha256()
    for table in ("Issue", "Issue_Component"):
        for row in con.execute(f"SELECT * FROM {table} ORDER BY 1, 2"):
            h.update(repr(row).encode())
    con.close()
    return h.hexdigest()


def test_simulation_is_default_and_writes_nothing(writer, work_db):
    before, mtime = _digest(work_db), work_db.stat().st_mtime_ns
    ops = [writer.update_field("XD-101", "title", "New title"),
           writer.update_field("XD-101", "priority", "Blocker"),
           writer.set_components("XD-102", ["Sinks", "Shell"]),
           writer.move_to_sprint("XD-103", 2),
           writer.transition("XD-136", "Done")]
    ops += writer.bulk([{"issue_key": f"XD-{n}", "field": "story_points", "value": 2} for n in range(105, 110)])
    assert all(o.simulated and not o.executed for o in ops)
    assert len(writer.pending()) == 10
    assert _digest(work_db) == before and work_db.stat().st_mtime_ns == mtime and writer.db_writes == 0


def test_pending_ops_record_old_and_new_values(writer, service):
    op = writer.update_field("XD-101", "title", "Clearer title")
    assert op.old_value == service.get_issue("XD-101").title and op.new_value == "Clearer title"
    assert op.timestamp is not None and writer.get(op.id) == op


def test_execute_applies_pending(writer, work_db, service):
    writer.update_field("XD-101", "title", "Clearer title")
    writer.set_components("XD-102", ["Shell"])
    writer.move_to_sprint("XD-103", 2)
    done = writer.execute()
    assert [o.result for o in done] == ["applied"] * 3 and writer.pending() == []
    assert service.get_issue("XD-101").title == "Clearer title"
    assert service.get_issue("XD-102").components == ["Shell"]
    assert service.get_issue("XD-103").sprint_id == 2
    assert sqlite3.connect(work_db).execute("SELECT COUNT(*) FROM Copilot_Audit").fetchone()[0] == 3


def test_discard_clears_without_writing(writer, work_db):
    before = _digest(work_db)
    a = writer.update_field("XD-101", "title", "x")
    writer.update_field("XD-102", "title", "y")
    assert writer.discard([a.id]) == 1 and len(writer.pending()) == 1
    assert writer.discard() == 1 and writer.pending() == []
    assert _digest(work_db) == before


def test_explicit_opt_out_writes_immediately(writer, service):
    op = writer.update_field("XD-101", "priority", "Minor", simulate=False)
    assert op.executed and not op.simulated and service.get_issue("XD-101").priority == "Minor"


def test_stale_operation_is_not_applied(writer, service):
    op = writer.update_field("XD-101", "title", "From the copilot")
    writer.update_field("XD-101", "title", "Someone else", simulate=False)   # field changed meanwhile
    res = writer.execute([op.id])[0]
    assert res.result.startswith("failed: stale") and service.get_issue("XD-101").title == "Someone else"


def test_invalid_requests_queue_nothing(writer):
    with pytest.raises(WriteError):
        writer.update_field("XD-101", "Resolution_Date", "x")
    with pytest.raises(WriteError):
        writer.bulk([{"issue_key": "XD-101", "field": "title", "value": "ok"},
                     {"issue_key": "XD-99999", "field": "title", "value": "bad"}])
    with pytest.raises(WriteError):
        writer.set_components("XD-101", ["NoSuchComponent"])
    assert writer.pending() == []


def test_read_connection_is_physically_read_only(service):
    from sqlalchemy import text
    from sqlalchemy.exc import OperationalError
    with pytest.raises(OperationalError):
        with service.engine.connect() as con:
            con.execute(text("UPDATE Issue SET Title='x'"))
            con.commit()


def test_quoted_tawos_text_is_not_mistaken_for_stale(writer, work_db, service):
    """TAWOS stores titles/descriptions wrapped in quotes; the stale check must compare cleaned text."""
    con = sqlite3.connect(work_db)
    con.execute("UPDATE Issue SET Title='\"' || Title || '\"', Description_Text='\"\"\"' || Description_Text || '\"\"\"' WHERE Issue_Key='XD-101'")
    con.commit()
    con.close()
    service.invalidate()
    a = writer.update_field("XD-101", "title", "Clean title")
    b = writer.update_field("XD-101", "description", "Clean description")
    assert [o.result for o in writer.execute([a.id, b.id])] == ["applied", "applied"]
    assert service.get_issue("XD-101").title == "Clean title"
    assert service.get_issue("XD-101").description == "Clean description"
