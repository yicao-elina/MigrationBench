#!/usr/bin/env python3
"""Build the immutable metadata-only SQLite snapshot from the reviewed TSV."""
from __future__ import annotations

import argparse
import csv
import sqlite3
from pathlib import Path

SNAPSHOT_ID = "scratch16_root_20261201_r2"
CAPTURED_UTC = "2026-12-01T06:17:00.858847Z"
ROOT = "/scratch16/pclancy3/yi"
REQUIRED = {
    "basename", "bytes", "mtime_utc", "ext", "project_role",
    "evidence_basis", "mapping_status", "disposition", "notes",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tsv", type=Path, default=Path(__file__).with_name("SCRATCH16_ROOT_FILES_R2.tsv"))
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("schema.sql"))
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("scratch16_root_files_r2.sqlite"))
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite existing snapshot: {args.out}")
    with args.tsv.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if set(reader.fieldnames or ()) != REQUIRED:
            raise SystemExit(f"unexpected TSV columns: {reader.fieldnames}")
        rows = list(reader)
    if len(rows) != 106 or len({r["basename"] for r in rows}) != 106:
        raise SystemExit(f"expected 106 unique rows, found {len(rows)}")
    statuses = {"mapped", "partial", "unmapped", "possible_active_use"}
    if any(r["mapping_status"] not in statuses for r in rows):
        raise SystemExit("unsupported mapping_status value")

    db = sqlite3.connect(args.out)
    try:
        db.executescript(args.schema.read_text(encoding="utf-8"))
        total = sum(int(r["bytes"]) for r in rows)
        db.execute(
            "INSERT INTO inventory_snapshot VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (SNAPSHOT_ID, ROOT, CAPTURED_UTC, "direct-child os.scandir/stat; no recursion", len(rows), total, 0, "NONE"),
        )
        db.executemany(
            "INSERT INTO file_observation VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(
                SNAPSHOT_ID, r["basename"], int(r["bytes"]), r["mtime_utc"], r["ext"],
                r["project_role"], r["evidence_basis"], r["mapping_status"],
                r["disposition"], r["notes"],
            ) for r in rows],
        )
        db.commit()
        check = db.execute("PRAGMA quick_check").fetchone()[0]
        fk = db.execute("PRAGMA foreign_key_check").fetchall()
        count, bytes_sum = db.execute(
            "SELECT COUNT(*), SUM(logical_bytes) FROM file_observation WHERE snapshot_id=?", (SNAPSHOT_ID,)
        ).fetchone()
        if check != "ok" or fk or count != 106 or bytes_sum != total:
            raise SystemExit(f"snapshot validation failed: quick_check={check}, fk={len(fk)}, rows={count}, bytes={bytes_sum}")
        print(f"snapshot={args.out} rows={count} logical_bytes={bytes_sum} quick_check={check} fk_violations={len(fk)}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
