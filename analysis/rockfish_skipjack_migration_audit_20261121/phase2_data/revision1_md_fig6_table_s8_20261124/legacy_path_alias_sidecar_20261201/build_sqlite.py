#!/usr/bin/env python3
"""Build the query-ready SQLite snapshot for the one-row alias TSV."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sqlite3
from pathlib import Path


HERE = Path(__file__).resolve().parent
TSV = HERE / "LEGACY_PATH_ALIASES.tsv"
SCHEMA = HERE / "schema.sql"
DB = HERE / "legacy_path_alias.sqlite"
PACKAGE_MANIFEST = HERE / "SIDECAR_MANIFEST.json"
CHECKSUMS = HERE / "SHA256SUMS"
EXPECTED_MANIFEST_SHA256 = "69d857187e3e99f1ed6fc2ca5190b0bbc7032d6287734821e445a1db31a6cdc0"
EXPECTED_PAYLOAD_SHA256 = "e2f72e149940af7fd9016d2e1d58545cbe4734f935d91d9e4dc84c2e7645e454"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_checksums() -> None:
    paths = sorted(
        path for path in HERE.iterdir()
        if path.is_file() and path.name != CHECKSUMS.name
    )
    CHECKSUMS.write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in paths),
        encoding="utf-8",
    )


def main() -> None:
    if DB.exists():
        raise SystemExit(f"refusing to overwrite existing database: {DB}")
    manifest_path = HERE.parent / "ARCHIVE_MANIFEST.tsv"
    if sha256(manifest_path) != EXPECTED_MANIFEST_SHA256:
        raise SystemExit("pinned archive manifest SHA-256 mismatch")

    with TSV.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if len(rows) != 1:
        raise SystemExit(f"expected exactly one alias row, found {len(rows)}")
    row = rows[0]
    if row["sha256"] != EXPECTED_PAYLOAD_SHA256:
        raise SystemExit("alias payload SHA-256 does not match the pinned identity")
    if row["referenced_archive_manifest_sha256"] != EXPECTED_MANIFEST_SHA256:
        raise SystemExit("alias row references a different archive manifest")

    manifest = json.loads(PACKAGE_MANIFEST.read_text(encoding="utf-8"))
    if manifest["record_count"] != 1 or manifest["scientific_status_changed"]:
        raise SystemExit("alias package manifest violates the one-row/status boundary")
    if manifest["historical_source_path_rewritten"]:
        raise SystemExit("historical source path must remain preserved")

    connection = sqlite3.connect(DB)
    try:
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("PRAGMA foreign_keys=ON")
        connection.executescript(SCHEMA.read_text(encoding="utf-8"))
        columns = list(row)
        placeholders = ",".join("?" for _ in columns)
        connection.execute(
            "INSERT INTO legacy_path_alias (%s) VALUES (%s)"
            % (",".join(columns), placeholders),
            [row[column] for column in columns],
        )
        connection.execute("PRAGMA user_version=1")
        connection.commit()
        quick_check = connection.execute("PRAGMA quick_check").fetchone()[0]
        foreign_keys = list(connection.execute("PRAGMA foreign_key_check"))
        count = connection.execute("SELECT count(*) FROM legacy_path_alias").fetchone()[0]
        resolved = connection.execute(
            "SELECT archive_uri, byte_size, sha256 FROM legacy_path_alias WHERE alias_id=?",
            (row["alias_id"],),
        ).fetchone()
    finally:
        connection.close()

    if quick_check != "ok" or foreign_keys or count != 1:
        DB.unlink(missing_ok=True)
        raise SystemExit("SQLite integrity or row-count check failed")
    if resolved != (row["archive_uri"], 320656648, EXPECTED_PAYLOAD_SHA256):
        DB.unlink(missing_ok=True)
        raise SystemExit("SQLite recovery lookup does not match the TSV row")

    os.chmod(DB, 0o600)
    manifest = json.loads(PACKAGE_MANIFEST.read_text(encoding="utf-8"))
    manifest["files"] = sorted(set(manifest["files"] + ["build_sqlite.py", DB.name]))
    manifest["database"] = {
        "path": DB.name,
        "bytes": DB.stat().st_size,
        "sha256": sha256(DB),
        "mode": "0600",
        "user_version": 1,
        "quick_check": quick_check,
        "foreign_key_violations": len(foreign_keys),
        "row_count": count,
        "role": "query-ready historical path alias; no source-path rewrite or scientific status change",
    }
    PACKAGE_MANIFEST.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_checksums()
    print(f"PASS: {DB.name} bytes={DB.stat().st_size} sha256={sha256(DB)}")


if __name__ == "__main__":
    main()
