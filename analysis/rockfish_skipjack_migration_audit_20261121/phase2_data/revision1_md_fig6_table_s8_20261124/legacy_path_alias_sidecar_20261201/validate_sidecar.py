#!/usr/bin/env python3
"""Validate the additive one-row legacy-path alias package offline."""

import csv
import hashlib
import json
import stat
import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED_ALIAS = "MB-R1-MD-SHARED-INITIAL-STRUCTURE-20261201"
EXPECTED_SHA256 = "e2f72e149940af7fd9016d2e1d58545cbe4734f935d91d9e4dc84c2e7645e454"
EXPECTED_MANIFEST_SHA256 = "69d857187e3e99f1ed6fc2ca5190b0bbc7032d6287734821e445a1db31a6cdc0"


def main():
    with (HERE / "LEGACY_PATH_ALIASES.tsv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert len(rows) == 1, "sidecar must contain exactly one alias row"
    row = rows[0]
    assert row["alias_id"] == EXPECTED_ALIAS
    assert row["byte_size"] == "320656648"
    assert row["sha256"] == EXPECTED_SHA256
    assert row["referenced_archive_manifest_sha256"] == EXPECTED_MANIFEST_SHA256
    assert row["alias_relation"] == "HARDLINK_PEER_PLUS_VERIFIED_ARCHIVE_COPY"
    assert row["source_path_status"] == "HISTORICAL_PRESERVED"
    assert row["source_device"] == row["hardlink_peer_device"]
    assert row["source_inode"] == row["hardlink_peer_inode"]
    assert row["archive_device"] != row["source_device"]
    assert row["archive_uri"].startswith("file:///scratch16/")
    assert row["archive_uri"].endswith(row["archive_relative_path"])

    archive_manifest = HERE.parent / "ARCHIVE_MANIFEST.tsv"
    manifest_bytes = archive_manifest.read_bytes()
    assert hashlib.sha256(manifest_bytes).hexdigest() == EXPECTED_MANIFEST_SHA256
    with archive_manifest.open(newline="", encoding="utf-8") as stream:
        matches = [
            source_row
            for source_row in csv.DictReader(stream, delimiter="\t")
            if source_row["source_path"] == row["legacy_path_alias"]
            and source_row["archive_relative_path"] == row["archive_relative_path"]
        ]
    assert len(matches) == 1, "sidecar must resolve exactly one archive-manifest row"
    source_row = matches[0]
    assert source_row["byte_size"] == row["byte_size"]
    assert source_row["sha256"] == row["sha256"]
    assert source_row["role"] == row["artifact_role"]

    manifest = json.loads((HERE / "SIDECAR_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["record_count"] == 1
    assert manifest["scientific_status_changed"] is False
    assert manifest["historical_source_path_rewritten"] is False
    assert manifest["referenced_archive_manifest"]["sha256"] == EXPECTED_MANIFEST_SHA256
    assert manifest["referenced_archive_manifest"]["sha256_payload"] == EXPECTED_SHA256

    database_info = manifest.get("database")
    assert database_info, "query-ready SQLite snapshot is not registered"
    database = HERE / database_info["path"]
    assert database.is_file(), "query-ready SQLite snapshot is missing"
    assert database.stat().st_size == database_info["bytes"]
    assert hashlib.sha256(database.read_bytes()).hexdigest() == database_info["sha256"]
    assert database_info["mode"] == "0600"
    assert stat.S_IMODE(database.stat().st_mode) == 0o600
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
        assert connection.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute("SELECT count(*) FROM legacy_path_alias").fetchone()[0] == 1
        stored = connection.execute(
            "SELECT archive_uri, byte_size, sha256 FROM legacy_path_alias WHERE alias_id=?",
            (EXPECTED_ALIAS,),
        ).fetchone()
        assert stored == (row["archive_uri"], int(row["byte_size"]), EXPECTED_SHA256)

    with sqlite3.connect(":memory:") as connection:
        connection.executescript((HERE / "schema.sql").read_text(encoding="utf-8"))
        columns = list(row)
        placeholders = ",".join("?" for _ in columns)
        connection.execute(
            "INSERT INTO legacy_path_alias (%s) VALUES (%s)"
            % (",".join(columns), placeholders),
            [row[column] for column in columns],
        )
        connection.executescript((HERE / "queries.sql").read_text(encoding="utf-8"))
        resolved = connection.execute(
            "SELECT archive_uri, byte_size FROM legacy_path_alias WHERE sha256=?",
            (EXPECTED_SHA256,),
        ).fetchone()
        assert resolved == (row["archive_uri"], int(row["byte_size"]))
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    for line in (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        actual = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        assert actual == digest, "checksum mismatch: " + name

    print("PASS: TSV, query-ready SQLite, preserved source, hardlink identity, archive identity, and package checksums")


if __name__ == "__main__":
    main()
