#!/usr/bin/env python3
"""Validate row count, status boundaries, pins, and checksums without modifying the package."""
import hashlib,json,sqlite3
from pathlib import Path
HERE=Path(__file__).resolve().parent
DB=HERE/'revision1_table_cell_source_links_r1.sqlite'
M=json.loads((HERE/'snapshot_manifest.json').read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
assert DB.stat().st_size==M['database']['bytes']
assert sha(DB)==M['database']['sha256']
with sqlite3.connect(f'file:{DB}?mode=ro',uri=True) as c:
    assert c.execute('PRAGMA quick_check').fetchone()[0]=='ok'
    assert c.execute('PRAGMA foreign_key_check').fetchall()==[]
    assert c.execute('SELECT count(*) FROM publication_cell').fetchone()[0]==202
    assert c.execute("SELECT count(*) FROM publication_cell WHERE claim_evidence_status<>'PARTIAL' OR science_status<>'NOT_ASSESSED' OR run_attempt_status<>'NOT_LINKED'").fetchone()[0]==0
    assert c.execute("SELECT count(*) FROM publication_cell WHERE mapping_status IN ('RESOLVED_KEYED_SOURCE_ROWS','RESOLVED_AGGREGATE_SET','RESOLVED_STORED_CHECK')").fetchone()[0]==152
    assert c.execute("SELECT count(*) FROM publication_cell WHERE mapping_status IN ('BLOCKED_PIN_HASH_MISMATCH','BLOCKED_INPUT_MISSING','SOURCE_PRECISION_GAP')").fetchone()[0]==17
    assert c.execute("SELECT count(*) FROM publication_cell WHERE mapping_status='LABEL_TEXT'").fetchone()[0]==33
    assert c.execute("SELECT count(*) FROM publication_cell WHERE mapping_status='SOURCE_PRECISION_GAP'").fetchone()[0]==1
    assert c.execute("SELECT count(*) FROM publication_cell WHERE mapping_status='BLOCKED_PIN_HASH_MISMATCH'").fetchone()[0]==11
    assert c.execute("SELECT count(*) FROM publication_cell WHERE mapping_status='BLOCKED_INPUT_MISSING'").fetchone()[0]==5
    assert c.execute("SELECT count(*) FROM cell_source_ref WHERE verification_status='CROSSCHECK_HASH_MISMATCH'").fetchone()[0]==4
    assert c.execute("SELECT count(*) FROM cell_source_ref WHERE verification_status='STORED_CHECK_ONLY'").fetchone()[0]==9
    assert c.execute("SELECT count(*) FROM source_pin").fetchone()[0]==73
    assert c.execute("SELECT count(*) FROM source_pin WHERE pin_status='MISSING_PRESERVED'").fetchone()[0]==13
    assert c.execute("SELECT count(*) FROM source_pin WHERE pin_status='PIN_MISMATCH_PRESERVED'").fetchone()[0]==2
    assert c.execute("SELECT count(*) FROM table_generator").fetchone()[0]==12
    assert c.execute("SELECT count(*) FROM publication_cell c WHERE mapping_status IN ('RESOLVED_KEYED_SOURCE_ROWS','RESOLVED_AGGREGATE_SET','RESOLVED_STORED_CHECK') AND NOT EXISTS (SELECT 1 FROM cell_source_ref r WHERE r.matrix_id=c.matrix_id AND r.relation='PRIMARY_SOURCE')").fetchone()[0]==0
for line in (HERE/'SHA256SUMS').read_text().splitlines():
    expected,name=line.split('  ',1)
    assert sha(HERE/name)==expected,name
print('PASS: 152/17/33 cells, 73 pins, 12 generators, statuses, SQLite integrity/FKs, and package SHA256SUMS')
