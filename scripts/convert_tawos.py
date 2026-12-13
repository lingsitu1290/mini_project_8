"""Convert the TAWOS MySQL dump (TAWOS.sql.zip) into SQLite without needing MySQL.

Pass 1 (`full`): stream the dump straight out of the zip, translate each
`CREATE TABLE` into SQLite and bulk-load every `INSERT ... VALUES (...),(...)`.
Writes data/raw/tawos_full.db (all 39 projects; ~458K issues).

Pass 2 (`subset`): copy only the selected projects into data/tawos.db, the
database the copilot actually uses, plus helper indexes.

    python scripts/convert_tawos.py full
    python scripts/convert_tawos.py subset --projects XD
"""
from __future__ import annotations

import argparse
import io
import re
import sqlite3
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

TOKEN = re.compile(r"""'((?:[^'\\]|\\.|'')*)'|(NULL)|(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)|(\()|(\))|(,)|(;)|(0x[0-9A-Fa-f]+)""", re.S)
ESC = re.compile(r"\\(.)", re.S)
ESC_MAP = {"0": "\0", "n": "\n", "r": "\r", "t": "\t", "Z": "\x1a", "b": "\b"}
COL = re.compile(r"^\s*`([^`]+)`\s+([a-zA-Z]+)")
TYPE_MAP = {"int": "INTEGER", "bigint": "INTEGER", "tinyint": "INTEGER", "smallint": "INTEGER",
            "mediumint": "INTEGER", "double": "REAL", "float": "REAL", "decimal": "REAL"}


def unescape(s: str) -> str:
    if "\\" not in s and "''" not in s:
        return s
    s = ESC.sub(lambda m: ESC_MAP.get(m.group(1), m.group(1)), s)
    return s.replace("''", "'")


def parse_values(text: str):
    """Yield row tuples from the part of an INSERT statement after VALUES."""
    row: list | None = None
    for m in TOKEN.finditer(text):
        s, null, num, lp, rp, comma, semi, hexv = m.groups()
        if lp:
            row = []
        elif rp:
            if row is not None:
                yield tuple(row)
            row = None
        elif comma or semi:
            continue
        elif row is None:
            continue
        elif s is not None:
            row.append(unescape(s))
        elif null:
            row.append(None)
        elif num is not None:
            row.append(float(num) if any(c in num for c in ".eE") else int(num))
        elif hexv:
            row.append(hexv)


def full(zip_path: Path, out: Path) -> None:
    if out.exists():
        out.unlink()
    con = sqlite3.connect(out)
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    zf = zipfile.ZipFile(zip_path)
    name = next(n for n in zf.namelist() if n.endswith(".sql"))
    print(f"streaming {name} ({zf.getinfo(name).file_size / 1e9:.1f} GB uncompressed)")
    stream = io.TextIOWrapper(zf.open(name), encoding="utf-8", errors="replace", newline="\n")
    table, cols, counts, t0 = None, [], {}, time.time()
    for line in stream:
        if line.startswith("CREATE TABLE"):
            table, cols = re.search(r"`([^`]+)`", line).group(1), []
            continue
        if table and cols is not None and (m := COL.match(line)) and not line.lstrip().startswith(("PRIMARY", "KEY", "UNIQUE", "CONSTRAINT")):
            cols.append((m.group(1), TYPE_MAP.get(m.group(2).lower(), "TEXT")))
            continue
        if table and line.startswith(")") and cols:
            con.execute(f'DROP TABLE IF EXISTS "{table}"')
            con.execute(f'CREATE TABLE "{table}" ({", ".join(f"{c} {t}" for c, t in cols)})')
            counts[table] = 0
            cols = None
            continue
        if line.startswith("INSERT INTO"):
            tname = re.match(r"INSERT INTO `([^`]+)`", line).group(1)
            body = line[line.index(" VALUES ") + 8:]
            rows = list(parse_values(body))
            if rows:
                ph = ",".join("?" * len(rows[0]))
                con.executemany(f'INSERT INTO "{tname}" VALUES ({ph})', rows)
                counts[tname] = counts.get(tname, 0) + len(rows)
            if sum(counts.values()) % 200000 < len(rows):
                print(f"  {time.time() - t0:6.0f}s  {tname}: {counts[tname]:,}", flush=True)
    con.commit()
    for t, n in counts.items():
        print(f"{t:28s} {n:>10,}")
    con.close()


SUBSET_SQL = {
    # tables restricted to the chosen projects' issues
    "Issue": "SELECT * FROM src.Issue WHERE Project_ID IN ({pids})",
    "Comment": "SELECT * FROM src.Comment WHERE Issue_ID IN (SELECT ID FROM Issue)",
    "Change_Log": "SELECT * FROM src.Change_Log WHERE Issue_ID IN (SELECT ID FROM Issue)",
    "Issue_Link": "SELECT * FROM src.Issue_Link WHERE Issue_ID IN (SELECT ID FROM Issue)",
    "Issue_Component": "SELECT * FROM src.Issue_Component WHERE Issue_ID IN (SELECT ID FROM Issue)",
    "Fix_Version": "SELECT * FROM src.Fix_Version WHERE Issue_ID IN (SELECT ID FROM Issue)",
    "Affected_Version": "SELECT * FROM src.Affected_Version WHERE Issue_ID IN (SELECT ID FROM Issue)",
    "Project": "SELECT * FROM src.Project WHERE ID IN ({pids})",
    "Sprint": "SELECT * FROM src.Sprint WHERE Project_ID IN ({pids})",
    "Component": "SELECT * FROM src.Component WHERE Project_ID IN ({pids})",
    "Version": "SELECT * FROM src.Version WHERE Project_ID IN ({pids})",
    "Repository": "SELECT * FROM src.Repository",
    "User": "SELECT * FROM src.User WHERE Project_ID IN ({pids})",
}
INDEXES = [
    "CREATE UNIQUE INDEX ix_issue_key ON Issue(Issue_Key)", "CREATE INDEX ix_issue_sprint ON Issue(Sprint_ID)",
    "CREATE INDEX ix_issue_project ON Issue(Project_ID)", "CREATE INDEX ix_comment_issue ON Comment(Issue_ID)",
    "CREATE INDEX ix_cl_issue ON Change_Log(Issue_ID)", "CREATE INDEX ix_link_issue ON Issue_Link(Issue_ID)",
    "CREATE INDEX ix_ic_issue ON Issue_Component(Issue_ID)", "CREATE INDEX ix_fv_issue ON Fix_Version(Issue_ID)",
]


def subset(full_db: Path, out: Path, projects: list[str]) -> None:
    if out.exists():
        out.unlink()
    con = sqlite3.connect(out)
    con.execute(f"ATTACH DATABASE '{full_db}' AS src")
    have = {r[0] for r in con.execute("SELECT name FROM src.sqlite_master WHERE type='table'")}
    pids = [r[0] for r in con.execute(
        f"SELECT ID FROM src.Project WHERE Project_Key IN ({','.join('?' * len(projects))})", projects)]
    if len(pids) != len(projects):
        sys.exit(f"unknown project key in {projects}")
    for table, sql in SUBSET_SQL.items():
        if table not in have:
            print(f"  (no {table} table in dump)")
            continue
        con.execute(f'CREATE TABLE "{table}" AS ' + sql.format(pids=",".join(map(str, pids))))
        print(f"{table:24s} {con.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]:>8,}")
    for ix in INDEXES:
        try:
            con.execute(ix)
        except sqlite3.OperationalError as exc:
            print("  index skipped:", exc)
    con.commit()
    con.execute("DETACH DATABASE src")
    con.execute("VACUUM")
    con.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["full", "subset"])
    ap.add_argument("--zip", type=Path, default=RAW / "TAWOS.sql.zip")
    ap.add_argument("--projects", nargs="+", default=["XD"])
    a = ap.parse_args()
    if a.step == "full":
        full(a.zip, RAW / "tawos_full.db")
    else:
        subset(RAW / "tawos_full.db", ROOT / "data" / "tawos.db", a.projects)
