"""Suggestion and feedback tracking.

Every suggestion the copilot makes is logged with its confidence. Feedback
(accepted / rejected / modified) is recorded against it, and acceptance rates
are reported per suggestion type, so the low-acceptance types can be found
and improved. Query latencies are logged too."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from .models import FeedbackRequest, FeedbackStatus, Suggestion, SuggestionType

# minutes a PM would otherwise spend producing each suggestion by hand (rough estimates, for the time-saved metric)
MANUAL_MINUTES = {"summary": 2.0, "components": 1.0, "priority": 1.5, "story_points": 5.0, "assignee": 2.0}


class Analytics:
    def __init__(self, path: Path | str = ":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.RLock()
        self.con.executescript("""
            CREATE TABLE IF NOT EXISTS suggestion (
                id TEXT PRIMARY KEY, type TEXT, issue_key TEXT, original TEXT, suggested TEXT,
                confidence REAL, ts TEXT, status TEXT DEFAULT 'pending', reason TEXT, payload TEXT);
            CREATE TABLE IF NOT EXISTS query_log (
                ts TEXT DEFAULT CURRENT_TIMESTAMP, endpoint TEXT, query TEXT, latency_ms REAL, intent TEXT);
        """)

    def log_suggestion(self, s: Suggestion) -> Suggestion:
        with self.lock:
            self.con.execute(
                "INSERT OR REPLACE INTO suggestion (id, type, issue_key, original, suggested, confidence, ts, status, payload)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (s.id, s.suggestion_type.value, s.issue_key, json.dumps(s.original_value, default=str),
                 json.dumps(s.suggested_value, default=str), s.confidence, s.timestamp.isoformat(),
                 s.feedback_status.value, s.model_dump_json()))
            self.con.commit()
        return s

    def get_suggestion(self, suggestion_id: str) -> Suggestion | None:
        with self.lock:
            row = self.con.execute("SELECT payload, status FROM suggestion WHERE id=?", (suggestion_id,)).fetchone()
        if not row:
            return None
        s = Suggestion.model_validate_json(row[0])
        s.feedback_status = FeedbackStatus(row[1])
        return s

    def list_suggestions(self, issue_key: str | None = None, limit: int = 100) -> list[Suggestion]:
        q, args = "SELECT id FROM suggestion", []
        if issue_key:
            q, args = q + " WHERE issue_key=?", [issue_key]
        with self.lock:
            rows = self.con.execute(q + " ORDER BY ts DESC LIMIT ?", [*args, limit]).fetchall()
        return [s for (i,) in rows if (s := self.get_suggestion(i))]

    def record_feedback(self, fb: FeedbackRequest) -> Suggestion:
        status = FeedbackStatus.modified if fb.accepted and fb.modified else \
            FeedbackStatus.accepted if fb.accepted else FeedbackStatus.rejected
        with self.lock:
            cur = self.con.execute("UPDATE suggestion SET status=?, reason=? WHERE id=?",
                                   (status.value, fb.reason, fb.suggestion_id))
            self.con.commit()
        if cur.rowcount == 0:
            raise KeyError(fb.suggestion_id)
        return self.get_suggestion(fb.suggestion_id)

    def acceptance_rates(self) -> dict[str, dict]:
        """Accepted (incl. accepted-with-modification) / reviewed, per type."""
        out = {}
        for t in SuggestionType:
            with self.lock:
                rows = dict(self.con.execute(
                    "SELECT status, COUNT(*) FROM suggestion WHERE type=? GROUP BY status", (t.value,)).fetchall())
            reviewed = sum(v for k, v in rows.items() if k != "pending")
            accepted = rows.get("accepted", 0) + rows.get("modified", 0)
            with self.lock:
                conf = self.con.execute("SELECT AVG(confidence) FROM suggestion WHERE type=?", (t.value,)).fetchone()[0]
            out[t.value] = {"total": sum(rows.values()), "reviewed": reviewed, "accepted": accepted,
                            "acceptance_rate": accepted / reviewed if reviewed else None,
                            "avg_confidence": conf}
        return out

    def confidence_calibration(self, bins: int = 4) -> list[dict]:
        """Acceptance rate per confidence bucket: are high-confidence suggestions accepted more often?"""
        with self.lock:
            rows = self.con.execute("SELECT confidence, status FROM suggestion WHERE status != 'pending'").fetchall()
        out = []
        for b in range(bins):
            lo, hi = b / bins, (b + 1) / bins
            sel = [s for c, s in rows if lo <= c < hi or (b == bins - 1 and c == 1.0)]
            out.append({"bucket": f"{lo:.2f}-{hi:.2f}", "n": len(sel),
                        "acceptance_rate": (sum(s in ("accepted", "modified") for s in sel) / len(sel)) if sel else None})
        return out

    def quality_metrics(self) -> dict:
        rates = self.acceptance_rates()
        minutes = sum(MANUAL_MINUTES[t] * r["accepted"] for t, r in rates.items())
        reviewed = sum(r["reviewed"] for r in rates.values())
        accepted = sum(r["accepted"] for r in rates.values())
        with self.lock:
            lat = self.con.execute("SELECT endpoint, COUNT(*), AVG(latency_ms), MAX(latency_ms) FROM query_log GROUP BY endpoint").fetchall()
        return {"suggestions_reviewed": reviewed, "overall_acceptance_rate": accepted / reviewed if reviewed else None,
                "estimated_minutes_saved": round(minutes, 1),
                "latency": {e: {"n": n, "avg_ms": round(a, 1), "max_ms": round(m, 1)} for e, n, a, m in lat}}

    def log_query(self, endpoint: str, query: str, latency_ms: float, intent: str | None = None) -> None:
        with self.lock:
            self.con.execute("INSERT INTO query_log (endpoint, query, latency_ms, intent) VALUES (?,?,?,?)",
                             (endpoint, query, latency_ms, intent))
            self.con.commit()
