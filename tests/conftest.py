"""Fixtures: a small synthetic database with the TAWOS schema (same tables and
column names as the real export), an offline hash embedder and a scripted fake
LLM, so the unit and integration tests need no network and no keys."""
from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from jira_copilot.analytics import Analytics
from jira_copilot.config import Settings
from jira_copilot.embeddings import HashEmbedder
from jira_copilot.issue_service import IssueService
from jira_copilot.llm import FakeLLM
from jira_copilot.vector_store import VectorStore
from jira_copilot.writer import IssueWriter

SCHEMA = """
CREATE TABLE Project (ID INTEGER, Project_Key TEXT, Name TEXT, URL TEXT, Description TEXT, Start_Date TEXT,
  Last_Update_Date TEXT, SP_Field_ID TEXT, Repository_ID INTEGER);
CREATE TABLE Issue (ID INTEGER, Jira_ID INTEGER, Issue_Key TEXT, URL TEXT, Title TEXT, Description TEXT,
  Description_Text TEXT, Description_Code TEXT, Type TEXT, Priority TEXT, Status TEXT, Resolution TEXT,
  Creation_Date TEXT, Estimation_Date TEXT, Resolution_Date TEXT, Last_Updated TEXT, Story_Point REAL,
  Timespent REAL, In_Progress_Minutes REAL, Total_Effort_Minutes REAL, Resolution_Time_Minutes REAL,
  Title_Changed_After_Estimation INTEGER, Description_Changed_After_Estimation INTEGER,
  Story_Point_Changed_After_Estimation INTEGER, Pull_Request_URL TEXT, Creator_ID INTEGER, Reporter_ID INTEGER,
  Assignee_ID INTEGER, Project_ID INTEGER, Sprint_ID INTEGER);
CREATE TABLE Component (ID INTEGER, Jira_ID INTEGER, Name TEXT, Description TEXT, Project_ID INTEGER);
CREATE TABLE Issue_Component (Issue_ID INTEGER, Component_ID INTEGER);
CREATE TABLE Version (ID INTEGER, Jira_ID INTEGER, Name TEXT, Description TEXT, Archived INTEGER, Released INTEGER,
  Release_Date TEXT, Project_ID INTEGER);
CREATE TABLE Fix_Version (Issue_ID INTEGER, Fix_Version_ID INTEGER);
CREATE TABLE Affected_Version (Issue_ID INTEGER, Affected_Version_ID INTEGER);
CREATE TABLE Sprint (ID INTEGER, JiraID INTEGER, Name TEXT, State TEXT, Start_Date TEXT,
  End_Date TEXT, Activated_Date TEXT, Complete_Date TEXT, Project_ID INTEGER);
CREATE TABLE Issue_Link (ID INTEGER, Issue_ID INTEGER, Name TEXT, Description TEXT, Direction TEXT,
  Target_Issue_ID INTEGER);
CREATE TABLE Comment (ID INTEGER, Comment TEXT, Comment_Text TEXT, Comment_Code TEXT, Creation_Date TEXT,
  Author_ID INTEGER, Issue_ID INTEGER);
CREATE TABLE Change_Log (ID INTEGER, Field TEXT, From_Value TEXT, To_Value TEXT, From_String TEXT, To_String TEXT,
  Change_Type TEXT, Creation_Date TEXT, Author_ID INTEGER, Issue_ID INTEGER);
CREATE TABLE User (ID INTEGER, Project_ID INTEGER);
"""

# (title, description, type, priority, status, component, points, assignee)
TOPICS = [
    ("JDBC sink leaks connections under load", "The jdbc sink does not return connections to the pool; "
     "after a few hours the pool is exhausted and the stream stalls.", "Bug", "Critical", "Done", "Sinks", 5, 11),
    ("Login fails with LDAP authentication enabled", "Users cannot authenticate against LDAP; the admin server "
     "returns 401 for valid credentials.", "Bug", "Major", "Done", "Security", 3, 12),
    ("Add Kafka source module", "Provide a source that consumes messages from a Kafka topic.", "Story", "Major",
     "Done", "Sources", 8, 13),
    ("Shell tab completion for stream definitions", "Tab completion in the shell should suggest module names "
     "and options.", "Improvement", "Minor", "Done", "Shell", 3, 14),
    ("Document the HTTP source options", "The reference guide is missing the http source port option.", "Task",
     "Trivial", "Done", "Documentation", 1, 15),
    ("Hadoop HDFS sink rolls files too early", "hdfs sink rollover ignores the configured file size.", "Bug",
     "Major", "Done", "Sinks", 3, 11),
]


def _ts(d: datetime) -> str:
    return d.strftime("%Y-%m-%d %H:%M:%S")


def build_db(path: Path) -> None:
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    con.execute("INSERT INTO Project (ID, Project_Key, Name) VALUES (1, 'XD', 'Spring XD')")
    comps = sorted({t[5] for t in TOPICS})
    for n, c in enumerate(comps, 1):
        con.execute("INSERT INTO Component VALUES (?,?,?,?,1)", (n, n, c, ""))
    comp_id = {c: n for n, c in enumerate(comps, 1)}
    con.execute("INSERT INTO Version VALUES (1, 1, '1.0 GA', '', 0, 1, '2014-06-30 00:00:00', 1)")
    start = datetime(2014, 1, 6)
    for s in range(8):   # 8 two-week sprints; the last is active
        st, en = start + timedelta(days=14 * s), start + timedelta(days=14 * s + 13)
        state = "ACTIVE" if s == 7 else "CLOSED"
        con.execute("INSERT INTO Sprint VALUES (?,?,?,?,?,?,?,?,1)",
                    (s + 1, s + 1, f"Sprint {s + 1}", state, _ts(st), _ts(en), _ts(st),
                     None if state == "ACTIVE" else _ts(en), ))
    iid = 0
    for rep in range(6):          # 6 variants of each topic -> 36 issues
        for t, (title, desc, typ, prio, status, comp, pts, asg) in enumerate(TOPICS):
            iid += 1
            created = start + timedelta(days=2 * iid)
            sprint = (iid % 8) + 1
            st_row = con.execute("SELECT Complete_Date, State FROM Sprint WHERE ID=?", (sprint,)).fetchone()
            active = st_row[1] == "ACTIVE"
            stat = "In Progress" if active else status
            resolved = None if active else st_row[0]
            variant = ["", " again", " in distributed mode", " on YARN", " with SSL", " after upgrade"][rep]
            con.execute("INSERT INTO Issue (ID, Issue_Key, Title, Description, Description_Text, Type, Priority, Status,"
                        " Resolution, Creation_Date, Resolution_Date, Last_Updated, Story_Point, Pull_Request_URL,"
                        " Reporter_ID, Assignee_ID, Project_ID, Sprint_ID) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,?)",
                        (iid, f"XD-{100 + iid}", title + variant, desc, desc, typ, prio, stat,
                         None if active else "Fixed", _ts(created), resolved, _ts(created), pts + (rep % 2),
                         f"https://github.com/spring-projects/spring-xd/pull/{iid}" if t == 0 else None,
                         20, asg, sprint))
            con.execute("INSERT INTO Issue_Component VALUES (?,?)", (iid, comp_id[comp]))
            if rep < 2:
                con.execute("INSERT INTO Fix_Version VALUES (?, 1)", (iid,))
            con.execute("INSERT INTO Comment VALUES (?,?,?,?,?,?,?)",
                        (iid, f"Looked into {title.lower()}", f"Looked into {title.lower()}", None, _ts(created), asg, iid))
            con.execute("INSERT INTO Change_Log VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (iid, "status", None, None, "To Do", stat, "STATUS", _ts(created + timedelta(days=1)), asg, iid))
    # an open issue in the release, blocked by another open issue
    for n, (key, title, status) in enumerate([("XD-500", "Stream deployment hangs when admin restarts", "Open"),
                                              ("XD-501", "ZooKeeper session expiry is not handled", "Open")]):
        iid += 1
        con.execute("INSERT INTO Issue (ID, Issue_Key, Title, Description_Text, Type, Priority, Status, Creation_Date,"
                    " Story_Point, Assignee_ID, Project_ID, Sprint_ID) VALUES (?,?,?,?,?,?,?,?,?,?,1,NULL)",
                    (iid, key, title, title + ".", "Bug", "Blocker" if n == 0 else "Critical", status,
                     _ts(start + timedelta(days=200)), 5, 11))
        con.execute("INSERT INTO Fix_Version VALUES (?, 1)", (iid,))
    con.execute("INSERT INTO Issue_Link VALUES (1, ?, 'Depend', 'depends on', 'OUTBOUND', ?)", (iid - 1, iid))
    con.execute("INSERT INTO Issue_Link VALUES (2, ?, 'Depend', 'is depended on by', 'INBOUND', ?)", (iid, iid - 1))
    con.execute("INSERT INTO Issue_Link VALUES (3, 1, 'Duplicate', 'is duplicated by', 'INBOUND', 7)")
    con.commit()
    con.close()


@pytest.fixture(scope="session")
def db_template(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("db") / "tawos.db"
    build_db(p)
    return p


@pytest.fixture
def work_db(db_template, tmp_path) -> Path:
    p = tmp_path / "tawos_work.db"
    shutil.copy(db_template, p)
    return p


@pytest.fixture
def service(work_db) -> IssueService:
    return IssueService(work_db, projects=["XD"])


@pytest.fixture
def store(service) -> VectorStore:
    s = VectorStore(HashEmbedder(), None, collection=f"t{id(service)}", alpha=0.7, candidate_k=30)
    s.index(service.all_issues())
    return s


@pytest.fixture
def writer(service, work_db) -> IssueWriter:
    return IssueWriter(service, work_db)


def fake_llm_responder(prompt: str) -> str:
    if "Classify a Jira copilot user query" in prompt:
        q = prompt.split("Query: ", 1)[1].lower()
        from jira_copilot.query_parser import QueryParser, Vocabulary
        intent = QueryParser(Vocabulary()).classify_rules(q).value
        return json.dumps({"reasoning": "test", "intent": intent, "topic": "", "confidence": 0.9})
    if "Improve the TITLE" in prompt:
        return json.dumps({"problems": "vague", "suggested_title": "JDBC sink: connection pool exhausted under load",
                           "improvement": 0.7})
    return "Release notes\n- placeholder (XD-101)"


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM(fake_llm_responder)


@pytest.fixture
def copilot(service, store, fake_llm, writer, tmp_path):
    from jira_copilot.copilot import Copilot
    settings = Settings(projects=["XD"], cache_dir=tmp_path / "cache", work_db=service.db_path,
                        source_db=service.db_path, chroma_dir=tmp_path / "chroma")
    c = Copilot(settings=settings, service=service, store=store, llm=fake_llm, analytics=Analytics(), writer=writer)
    c.planner.min_sprint_points = 1          # synthetic sprints are small
    return c
