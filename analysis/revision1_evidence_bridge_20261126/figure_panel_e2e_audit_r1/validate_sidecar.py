#!/usr/bin/env python3
"""Validate the built figure-panel audit package without modifying it."""

import hashlib
import json
import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    manifest = json.loads((HERE / "snapshot_manifest.json").read_text(encoding="utf-8"))
    db = HERE / manifest["database"]["path"]
    assert db.is_file()
    assert db.stat().st_size == manifest["database"]["bytes"]
    assert sha(db) == manifest["database"]["sha256"]
    assert manifest["database"]["mode"] == "0600"  # recorded at build time; Git does not preserve Unix mode

    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        assert con.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        assert con.execute("PRAGMA foreign_key_check").fetchall() == []
        assert con.execute("PRAGMA user_version").fetchone()[0] == 1
        assert con.execute("SELECT count(*) FROM figure_panel_claim").fetchone()[0] == 30
        assert con.execute("SELECT count(*) FROM strict_e2e_assessment WHERE strict_status='PARTIAL'").fetchone()[0] == 29
        assert con.execute("SELECT count(*) FROM strict_e2e_assessment WHERE strict_status='MISSING'").fetchone()[0] == 1
        assert con.execute("SELECT count(*) FROM strict_e2e_assessment WHERE strict_status='COMPLETE'").fetchone()[0] == 0
        assert con.execute("SELECT count(*) FROM strict_e2e_assessment WHERE explicit_attempt_link_present<>0").fetchone()[0] == 0
        assert con.execute("SELECT count(*) FROM strict_e2e_assessment WHERE scientific_acceptance<>'NOT_ASSESSED'").fetchone()[0] == 0
        assert con.execute("SELECT count(*) FROM related_audit_snapshot").fetchone()[0] == 2

    for line in (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        assert sha(HERE / name) == digest, f"checksum mismatch: {name}"
    print("PASS: 30 claim rows; strict 0/29/1; SQLite integrity/FKs; source snapshot pins; package checksums")


if __name__ == "__main__":
    main()
