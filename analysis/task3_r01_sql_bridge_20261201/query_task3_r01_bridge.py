#!/usr/bin/env python3
"""Run a registered QTC query against the pinned Task3 R01 database read-only."""

import argparse
import csv
import json
import re
import sqlite3
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
DB_PATH = HERE / "task3_r01_evidence.sqlite"
QUERY_PATH = HERE / "queries.sql"


def load_queries():
    queries = {}
    active_id = None
    active_lines = []
    for line in QUERY_PATH.read_text().splitlines():
        match = re.match(r"^--\s*(QTC\d{2})\s*\|\s*(.*)$", line)
        if match:
            if active_id:
                queries[active_id] = ("\n".join(active_lines).strip(), title)
            active_id = match.group(1)
            title = match.group(2)
            active_lines = []
        elif active_id:
            active_lines.append(line)
    if active_id:
        queries[active_id] = ("\n".join(active_lines).strip(), title)
    return queries


def authorize_read_only(action, arg1, arg2, database_name, trigger_name):
    allowed = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        getattr(sqlite3, "SQLITE_RECURSIVE", -1),
    }
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-queries", action="store_true")
    parser.add_argument("--query-id", help="registered query ID, e.g. QTC01")
    parser.add_argument("--format", choices=("table", "csv", "json"), default="table")
    args = parser.parse_args()

    queries = load_queries()
    if args.list_queries:
        for query_id, (_, title) in queries.items():
            print("{}\t{}".format(query_id, title))
        return 0
    if args.query_id not in queries:
        parser.error("choose --query-id from: {}".format(", ".join(queries)))
    if not DB_PATH.is_file():
        parser.error("snapshot not found: {}".format(DB_PATH))

    connection = sqlite3.connect("file:{}?mode=ro".format(DB_PATH), uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    connection.set_authorizer(authorize_read_only)
    sql = queries[args.query_id][0]
    executable_sql = re.sub(r"(?m)^\s*--.*$", "", sql).lstrip()
    if not executable_sql.upper().startswith(("SELECT", "WITH")):
        raise ValueError("registered query is not a SELECT")
    cursor = connection.execute(sql)
    rows = cursor.fetchall()
    columns = [description[0] for description in cursor.description]
    connection.close()

    if args.format == "json":
        print(json.dumps([dict(row) for row in rows], indent=2, ensure_ascii=False))
    elif args.format == "csv":
        writer = csv.writer(sys.stdout)
        writer.writerow(columns)
        writer.writerows([[row[column] for column in columns] for row in rows])
    else:
        print("\t".join(columns))
        for row in rows:
            print("\t".join("" if row[column] is None else str(row[column]) for column in columns))
        print("rows={}".format(len(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
