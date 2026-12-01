#!/usr/bin/env python3
"""Read-only validation for the R4 44x16 model-task status snapshot."""

import hashlib
import json
import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "snapshot_manifest.json").read_text(encoding="utf-8"))
PIN = json.loads((HERE / "XFORCE_MATRIX_SOURCE_PIN.json").read_text(encoding="utf-8"))
DB = HERE / MANIFEST["database"]["path"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


assert DB.is_file()
assert DB.stat().st_size == MANIFEST["database"]["bytes"]
assert sha256(DB) == MANIFEST["database"]["sha256"]
assert MANIFEST["database"]["build_mode"] == "0600"
assert PIN["matrix_database_sha256"] == MANIFEST["database"]["sha256"]
assert PIN["matrix_database_bytes"] == MANIFEST["database"]["bytes"]
assert PIN["source_r4_database_sha256"] == MANIFEST["source_r4"]["sha256"]
assert PIN["design_cell_count"] == 704

with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as con:
    assert con.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    assert con.execute("PRAGMA foreign_key_check").fetchall() == []
    assert con.execute("PRAGMA user_version").fetchone()[0] == 1
    counts = {
        table: con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        for table in ("model_registry", "task_registry", "design_cell", "coverage_metadata",
                      "coverage_resolution", "result_summary", "lineage_run", "result_run_link")
    }
    assert counts == {
        "model_registry": 44, "task_registry": 16, "design_cell": 704,
        "coverage_metadata": 110, "coverage_resolution": 8,
        "result_summary": 229, "lineage_run": 16, "result_run_link": 3,
    }
    assert con.execute("SELECT count(*) FROM coverage_metadata WHERE model_id IS NULL").fetchone()[0] == 16
    assert con.execute("SELECT count(*) FROM (SELECT DISTINCT model_id,task_id FROM coverage_metadata WHERE model_id IS NOT NULL)").fetchone()[0] == 52
    assert con.execute("SELECT count(*) FROM result_summary WHERE model_id IS NOT NULL AND task_id IS NOT NULL").fetchone()[0] == 3
    assert con.execute("SELECT count(*) FROM design_cell WHERE explicit_result_run_link_count>0").fetchone()[0] == 3
    assert con.execute("SELECT count(*) FROM model_registry WHERE checkpoint_sha256_status='VALID_SHA256'").fetchone()[0] == 10
    assert con.execute("SELECT count(*) FROM model_registry WHERE checkpoint_sha256_status='MISSING_OR_EMPTY'").fetchone()[0] == 33
    assert con.execute("SELECT count(*) FROM model_registry WHERE checkpoint_sha256_status='MALFORMED_NONEMPTY'").fetchone()[0] == 1
    assert con.execute("SELECT count(*) FROM source_snapshot WHERE scientific_acceptance='NOT_ASSESSED'").fetchone()[0] == 1
    assert con.execute("SELECT count(*) FROM design_cell WHERE design_status<>'REGISTERED_CROSS_PRODUCT_DESIGN_ONLY'").fetchone()[0] == 0
    assert con.execute("SELECT count(*) FROM design_cell WHERE result_summary_row_count>0 AND explicit_result_run_link_count=0").fetchone()[0] == 0

for line in (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
    expected, name = line.split("  ", 1)
    assert sha256(HERE / name) == expected, f"checksum mismatch: {name}"

print("PASS: R4 source pin; 44 models x 16 tasks; 110 coverage rows; 229 result summaries; 16 runs; 3 explicit result-run links; model hashes; SQLite and package checksums")
