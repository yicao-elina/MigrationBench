#!/usr/bin/env python3
"""Validate frozen claim-evidence SQLite, source pins, and declared query outputs."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
DB = PACKAGE / "claim_evidence_r1.sqlite"
MANIFEST = PACKAGE / "SNAPSHOT_MANIFEST.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_queries() -> dict[str, str]:
    source = (PACKAGE / "queries.sql").read_text()
    result = {}
    query_id = None
    body = []
    for line in source.splitlines():
        if line.startswith("-- @"):
            if query_id:
                result[query_id] = "\n".join(body).strip()
            query_id = line[4:].strip()
            body = []
        elif query_id:
            body.append(line)
    if query_id:
        result[query_id] = "\n".join(body).strip()
    return result


def main() -> None:
    m = json.loads(MANIFEST.read_text())
    for path, field in (
        (DB, "database_sha256"),
        (PACKAGE / "schema.sql", "schema_sha256"),
        (PACKAGE / "queries.sql", "queries_sha256"),
    ):
        if sha256(path) != m[field]:
            raise SystemExit(f"SHA mismatch: {path}")
    for source in m["source_files"]:
        path = ROOT / source["path"]
        if sha256(path) != source["sha256"]:
            raise SystemExit(f"source SHA mismatch: {path}")
    con = sqlite3.connect(f"file:{DB.resolve()}?mode=ro", uri=True)
    try:
        if con.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise SystemExit("quick_check failed")
        if con.execute("PRAGMA foreign_key_check").fetchall():
            raise SystemExit("foreign_key_check returned rows")
        user_version = con.execute("PRAGMA user_version").fetchone()[0]
        if user_version != m["sqlite_user_version"]:
            raise SystemExit(f"user_version mismatch: {user_version}")
        row_count = con.execute("SELECT COUNT(*) FROM claim_evidence").fetchone()[0]
        if row_count != m["row_count"]:
            raise SystemExit(f"row count mismatch: {row_count}")
        status_counts = [
            {"claim_type": str(t), "lineage_status": str(s), "rows": int(n)}
            for t, s, n in con.execute(
                "SELECT claim_type,lineage_status,COUNT(*) FROM claim_evidence GROUP BY 1,2 ORDER BY 1,2"
            ).fetchall()
        ]
        if status_counts != m["status_counts"]:
            raise SystemExit("status counts differ from manifest")
        figure_count = con.execute("SELECT COUNT(*) FROM figure5_observation").fetchone()[0]
        if figure_count != m["figure5_observation_count"]:
            raise SystemExit(f"Figure 5 row count mismatch: {figure_count}")
        figure_statuses = dict(
            con.execute("SELECT scientific_status,COUNT(*) FROM figure5_observation GROUP BY 1").fetchall()
        )
        if figure_statuses != m["figure5_scientific_status_counts"]:
            raise SystemExit(f"Figure 5 status counts mismatch: {figure_statuses}")
        correction_count = con.execute("SELECT COUNT(*) FROM figure5_correction").fetchone()[0]
        if correction_count != m["figure5_correction_count"] or correction_count != 2:
            raise SystemExit(f"Figure 5 correction count mismatch: {correction_count}")
        assets = con.execute(
            "SELECT asset_id,comparison_status FROM manuscript_asset_identity ORDER BY asset_id"
        ).fetchall()
        if assets != [
            ("fig5_auxiliary_script_page", "CONTENT_CHANGED"),
            ("fig5_included_manuscript_asset", "IDENTICAL"),
        ]:
            raise SystemExit(f"Figure 5 included/auxiliary identity mismatch: {assets}")
        queries = load_queries()
        if list(queries) != m["query_ids"]:
            raise SystemExit("query ID list differs from manifest")
        query_counts = {qid: len(con.execute(sql).fetchall()) for qid, sql in queries.items()}
        if query_counts != m["query_row_counts"]:
            raise SystemExit(f"query result counts differ from manifest: {query_counts}")
    finally:
        con.close()
    print(f"VALIDATED claims={row_count} figure5={figure_count} corrections={correction_count} queries={len(queries)} quick_check=ok foreign_key_violations=0 user_version={user_version}")


if __name__ == "__main__":
    main()
