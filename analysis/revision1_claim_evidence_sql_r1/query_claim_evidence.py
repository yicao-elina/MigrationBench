#!/usr/bin/env python3
"""Read-only query runner for the Revision 1 manuscript claim evidence snapshot."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sqlite3
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
DB = PACKAGE / "claim_evidence_r1.sqlite"


def load_queries() -> dict[str, str]:
    source = (PACKAGE / "queries.sql").read_text()
    queries: dict[str, str] = {}
    current = None
    buffer = []
    for line in source.splitlines():
        if line.startswith("-- @"):
            if current:
                queries[current] = "\n".join(buffer).strip()
            current = line[4:].strip()
            buffer = []
        elif current:
            buffer.append(line)
    if current:
        queries[current] = "\n".join(buffer).strip()
    return queries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query-id")
    parser.add_argument("--database", type=Path, default=DB)
    parser.add_argument("--format", choices=("csv", "json"), default="csv")
    args = parser.parse_args()
    queries = load_queries()
    if not args.query_id:
        print("\n".join(f"{qid}\t{sql.splitlines()[0].replace('-- ', '')}" for qid, sql in queries.items()))
        return
    if args.query_id not in queries:
        raise SystemExit(f"unknown query id {args.query_id}; choose from {', '.join(queries)}")
    if not args.database.is_file():
        raise SystemExit(f"snapshot not found: {args.database}")
    con = sqlite3.connect(f"file:{args.database.resolve()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        con.execute("PRAGMA query_only=ON")
        rows = con.execute(queries[args.query_id]).fetchall()
    finally:
        con.close()
    if args.format == "json":
        print(json.dumps([dict(r) for r in rows], ensure_ascii=False, indent=2))
    else:
        if not rows:
            return
        output = io.StringIO(newline="")
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(rows[0].keys())
        writer.writerows([tuple(r) for r in rows])
        sys.stdout.write(output.getvalue())


if __name__ == "__main__":
    main()
