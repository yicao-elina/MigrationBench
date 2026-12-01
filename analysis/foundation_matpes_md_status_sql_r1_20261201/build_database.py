#!/usr/bin/env python3
"""Build the additive, read-only status snapshot from pinned JSON evidence."""
import hashlib
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "source_snapshots"
OUT = ROOT / "matpes_md_status_r1.sqlite"

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

status_path = SRC / "MD_1NS_CURRENT_STATUS_R2.json"
audit_path = SRC / "MD_1NS_CHAIN_AUDIT_R1.json"
status = json.loads(status_path.read_text())
audit = json.loads(audit_path.read_text())
if OUT.exists():
    OUT.unlink()
db = sqlite3.connect(OUT)
db.executescript((ROOT / "schema.sql").read_text())
snapshot_id = "matpes_md_1ns_20261201_r1"
db.execute("""INSERT INTO audit_snapshot VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
    snapshot_id, status["captured_utc"], status["acceptance_status"],
    status["audit_r1"]["disposition"], status["project_root"], status["archive_root"],
    status["workflow_status"]["final_status"]["target_step"],
    status["workflow_status"]["final_status"]["last_step"],
    audit["logical_chain"]["expected_frame_count"], audit["logical_chain"]["frame_count"],
    audit["logical_chain"]["last_step"], audit["target_gate"],
    "Terminal target reached operationally; acceptance withheld because R1 omitted the final segment and treated absent forces as zero; continuation metrics are missing; energy/force arrays are absent from extxyz.",
))
for key, filename, role in (
    ("current_status_r2", status_path.name, "Fresh Rockfish scheduler, final-status, input/model and metrics metadata capture"),
    ("chain_audit_r1_invalidated", audit_path.name, "Preserved R1 audit output; invalid as acceptance evidence for documented omissions and force imputation"),
):
    p = SRC / filename
    db.execute("INSERT INTO source_snapshot VALUES (?,?,?,?)", (key, str(p.relative_to(ROOT)), sha(p), role))
for job_id, name in (("32461057", "matpes-ft-1ns-safe"), ("32499039", "foundation-1ns-safe")):
    job = status["workflow_status"][f"job_{job_id}"]
    db.execute("INSERT INTO scheduler_job VALUES (?,?,?,?,?,?,?)", (job_id, name, job["state"], job["exit_code"], job["started"], job["ended"], snapshot_id))

# Three segments audited by R1 plus the R2 final segment; R1 field values are
# retained as reported but marked invalid where absence was converted to zero.
for n, seg in enumerate(audit["segments"], 1):
    db.execute("INSERT INTO asset VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
        f"trajectory_{n}", "trajectory_segment", seg["path"], seg["bytes"], seg["sha256"], 1,
        seg["first_step"], seg["last_step"], seg["frames"], "positions,cell,momenta,temperature; no energy or force array",
        "RAW_HASH_PINNED_R1_SUMMARY_NOT_ACCEPTANCE_EVIDENCE", snapshot_id))
seg = status["final_segment"]
db.execute("INSERT INTO asset VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
    "trajectory_4", "trajectory_segment", seg["path"], seg["bytes"], seg["sha256"], 1,
    seg["first_step"], seg["last_step"], seg["frames"], "positions,cell,momenta,temperature; energy_fields=0; force_arrays=0",
    "RAW_HASH_PINNED_R2_FINAL_SEGMENT_FIELDS_CHECKED", snapshot_id))
db.execute("INSERT INTO asset VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
    "model_checkpoint", "model", status["declared_inputs"]["model"]["path"], status["declared_inputs"]["model"]["bytes"], status["declared_inputs"]["model"]["sha256"], 1,
    None, None, None, "checkpoint; lineage source hash also recorded in final status", "HASH_VERIFIED", snapshot_id))
db.execute("INSERT INTO asset VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
    "input_geometry", "input_geometry", status["declared_inputs"]["geometry"]["path"], status["declared_inputs"]["geometry"]["bytes"], status["declared_inputs"]["geometry"]["sha256"], 1,
    None, None, None, "2050 atoms; input hash matches final status", "HASH_VERIFIED", snapshot_id))

for i, item in enumerate(status["metrics_files"], 1):
    db.execute("INSERT INTO metric_segment VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
        f"metrics_{i}", item["path"], item.get("bytes"), item.get("sha256"), int(item["exists"]),
        item["rows"], item.get("unique_steps"), item.get("first_step"), item.get("last_step"),
        item.get("max_force_eV_A"),
        "MISSING_FILE" if not item["exists"] else "PRESENT_DIAGNOSTIC_METRICS_NOT_FULL_ACCEPTANCE", snapshot_id))

gates = [
    ("G01", "target reached", "OPERATIONAL_PASS", "Final status reason=target_steps; last_step=target_step=1000000."),
    ("G02", "scheduler termination", "OPERATIONAL_PASS", "Jobs 32461057 and 32499039 each COMPLETED with exit 0:0; current owner queue was empty at capture."),
    ("G03", "trajectory chain coverage", "NOT_ACCEPTED", "R1 covered only 3921 of 4001 expected frames through step 984000; R2 identifies the missing 984000-1000000 segment from its status record."),
    ("G04", "force and energy evidence", "NOT_ACCEPTED", "Extxyz lacks force arrays and energy; R1 incorrectly substitutes a zero force maximum. No scientific force/energy acceptance inferred."),
    ("G05", "metrics continuity", "NOT_ACCEPTED", "Continuation metrics file from step 220000 is missing; available metrics cover smoke and retry segments only."),
    ("G06", "geometry / finite gates", "PARTIAL", "R2 checks final 82 frames for finite positions/cell/momenta/temperature; this does not recover absent energy/force evidence or validate all frames."),
    ("G07", "diffusion promotion", "BLOCKED", "Target step reached does not satisfy target gate; Dxy remains unpromoted."),
]
for gate in gates:
    db.execute("INSERT INTO evidence_gate VALUES (?,?,?,?,?)", (*gate, snapshot_id))
db.commit()
db.execute("PRAGMA foreign_key_check").fetchall()
db.close()

# Freeze SQLite into deterministic read-only permissions after build.
OUT.chmod(0o444)
print(json.dumps({"database": str(OUT), "bytes": OUT.stat().st_size, "sha256": sha(OUT)}, sort_keys=True))
