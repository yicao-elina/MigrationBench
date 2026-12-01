#!/usr/bin/env python3
"""Validate the pinned table-cell inventory snapshot without changing it."""
import hashlib
import json
import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB = HERE / "revision1_table_cell_source_inventory_r1.sqlite"
MANIFEST = json.loads((HERE / "snapshot_manifest.json").read_text())

def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

assert DB.stat().st_size == MANIFEST["database"]["bytes"]
assert sha(DB) == MANIFEST["database"]["sha256"]
with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as con:
    assert con.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    assert con.execute("PRAGMA foreign_key_check").fetchall() == []
    assert con.execute("SELECT count(*) FROM publication_cell").fetchone()[0] == 202
    assert con.execute("SELECT count(*) FROM table_generator").fetchone()[0] == 12
    assert con.execute("SELECT count(*) FROM publication_cell WHERE claim_lineage_status<>'PARTIAL'").fetchone()[0] == 0
    assert con.execute("SELECT count(*) FROM publication_cell WHERE source_mapping_status='SOURCE_PRECISION_GAP'").fetchone()[0] == 1
    assert con.execute("SELECT count(*) FROM publication_cell WHERE source_mapping_status='LABEL_TOKEN_NOT_NUMERIC_RESULT'").fetchone()[0] == 2
    assert con.execute("SELECT count(*) FROM source_pin WHERE verification_status<>'PIN_MATCH'").fetchone()[0] == 15
for line in (HERE / "SHA256SUMS").read_text().splitlines():
    expected, filename = line.split("  ",1)
    assert sha(HERE / filename) == expected, filename
print("PASS: 202 PARTIAL cells, 12 generators, 15 source pin exceptions, SQLite integrity/FKs, package checksums")
