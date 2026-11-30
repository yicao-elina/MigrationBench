#!/usr/bin/env python3
"""Preflight/import exact SQLite snapshot transfer cleanup and the observed missing path."""

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

AUDIT = Path(__file__).resolve().parent.parent
DB = AUDIT / "provenance_catalog.sqlite"
EVIDENCE = AUDIT / "phase2_data/catalog_snapshot_recovery_20261124"
INITIAL = EVIDENCE / "partial_files_predelete_20261124.json"
PREDELETE = EVIDENCE / "partial_files_postarchive_predelete_20261124.json"
INTERVENING = EVIDENCE / "partial_files_intervening_observation_20261124.json"
ARCHIVE = EVIDENCE / "catalog_snapshot_authoritative_archive_receipt_20261124.json"
EXTERNAL_MANIFEST = AUDIT / "phase2_data/provenance_catalog_snapshot_20261124/DB_SNAPSHOT_MANIFEST.json"
EXTERNAL_PURGE = AUDIT / "phase2_data/provenance_catalog_snapshot_20261124/ROCKFISH_PARTIAL_PURGE_RECEIPT.json"
SUPERSEDED_ARCHIVE = EVIDENCE / "catalog_snapshot_precleanup_archive_receipt_20261124.json"
RECEIPT = EVIDENCE / "partial_files_cleanup_receipt_20261124.json"
BATCH = "RF-SCRATCH16-SQLITE-PARTIAL-SNAPSHOT-CLEANUP-20261124"
ROOT_ID = "RF-SCRATCH16-YI"
PROJECT_ID = "ROCKFISH_STORAGE_AUDIT"
ALLOWED_PATHS = {
    "/scratch16/pclancy3/yi/MigrationBench_data_archive/provenance_catalog_snapshots/20261124/provenance_catalog_20261124.sqlite.partial",
    "/scratch16/pclancy3/yi/MigrationBench_data_archive/provenance_catalog_snapshots/20261124/provenance_catalog_20261124.sqlite.transfer2.partial",
}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_inputs():
    initial = json.loads(INITIAL.read_text(encoding="utf-8"))
    pre = json.loads(PREDELETE.read_text(encoding="utf-8"))
    arc = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    initial_files = {f["path"]: f for f in initial.get("files", [])}
    refreshed = {f["path"]: f for f in pre.get("files", [])}
    if initial.get("uid") != 3901 or pre.get("uid") != 3901:
        raise RuntimeError("snapshot captures are not from the expected UID")
    if set(initial_files) != ALLOWED_PATHS or set(refreshed) != ALLOWED_PATHS:
        raise RuntimeError("capture does not contain exactly the two allow-listed paths")
    if any(f.get("state") != "PRESENT" for f in initial_files.values()):
        raise RuntimeError("initial capture does not preserve both original file identities")
    if any(f.get("state") not in ("PRESENT", "ABSENT_AFTER_ARCHIVE_REPLACEMENT") for f in refreshed.values()):
        raise RuntimeError("refreshed capture contains an error or unsupported path state")
    for path, row in refreshed.items():
        if row["state"] == "ABSENT_AFTER_ARCHIVE_REPLACEMENT":
            row["historical_observation"] = initial_files[path]
    present = {p: f for p, f in refreshed.items() if f["state"] == "PRESENT"}
    absent = {p: f for p, f in refreshed.items() if f["state"] == "ABSENT_AFTER_ARCHIVE_REPLACEMENT"}
    if not present:
        raise RuntimeError("no remaining exact partial file is available for guarded removal")
    if receipt.get("candidate_paths") != 2 or receipt.get("files_deleted") != len(present):
        raise RuntimeError("cleanup receipt candidate/deletion counts do not reconcile")
    if {f["path"] for f in receipt.get("files", [])} != set(present):
        raise RuntimeError("cleanup receipt does not match refreshed present paths")
    if set(receipt.get("unattributed_absent_paths", [])) != set(absent):
        raise RuntimeError("cleanup receipt does not separately record the unattributed absent paths")
    if receipt.get("logical_bytes_freed") != sum(f["size_bytes"] for f in present.values()):
        raise RuntimeError("logical-byte total differs from pre-delete file list")
    allocated_rows = [f.get("allocated_bytes") for f in present.values()]
    allocated_observed = sum(allocated_rows) if all(x is not None for x in allocated_rows) else None
    if receipt.get("allocated_bytes_by_predelete_stat") != allocated_observed:
        raise RuntimeError("allocated-byte total differs from pre-delete stat observations")
    remote = arc.get("remote", {})
    verified = receipt.get("verified_replacement_snapshot", {})
    if remote.get("sha256") != verified.get("sha256") or remote.get("final_path") != verified.get("path"):
        raise RuntimeError("cleanup receipt replacement snapshot differs from archive receipt")
    if remote.get("quick_check") != "ok" or remote.get("foreign_key_violations") != 0:
        raise RuntimeError("replacement snapshot was not validated")
    qcheck = receipt.get("queue_check", {})
    if qcheck.get("exit_code") == 0 and qcheck.get("matching_workdirs"):
        raise RuntimeError("queue gate found an overlapping WorkDir")
    if qcheck.get("exit_code") is None and qcheck.get("status") != "NOT_RETAINED":
        raise RuntimeError("queue status is neither checked nor explicitly marked unavailable")
    return initial, pre, arc, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="import the verified cleanup and path-state evidence")
    args = parser.parse_args()
    initial, pre, arc, receipt = load_inputs()
    uri = "file:%s?mode=%s" % (DB, "rw" if args.apply else "ro")
    con = sqlite3.connect(uri, uri=True, timeout=180)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("PRAGMA busy_timeout=180000")
    try:
        if args.apply:
            con.execute("BEGIN IMMEDIATE")
        root = con.execute("SELECT scoped_path FROM storage_root WHERE root_id=?", (ROOT_ID,)).fetchone()
        if not root:
            raise RuntimeError("missing storage root " + ROOT_ID)
        scope = root[0].rstrip("/")
        batch = con.execute("SELECT status FROM cleanup_batch WHERE cleanup_batch_id=?", (BATCH,)).fetchone()
        if batch and batch[0] != "COMPLETED":
            raise RuntimeError("existing snapshot-partial cleanup batch is not completed")
        deliverable = con.execute(
            """SELECT artifact_id FROM artifact WHERE artifact_key LIKE ? AND sha256=? AND byte_size=?
               ORDER BY artifact_id DESC LIMIT 1""",
            ("AUDIT-DELIVERABLE:%phase2_data/catalog_snapshot_recovery_20261124/partial_files_cleanup_receipt_20261124.json:%",
             sha256(RECEIPT), RECEIPT.stat().st_size),
        ).fetchone()
        if not deliverable:
            raise RuntimeError("cleanup receipt must first be registered as an audit deliverable")

        plan = []
        for row in pre["files"]:
            path = row["path"]
            evidence = row if row["state"] == "PRESENT" else row["historical_observation"]
            if not path.startswith(scope + "/"):
                raise RuntimeError("candidate outside registered storage root: " + path)
            relative = path[len(scope) + 1:]
            artifact_key = "SQLITE-SNAPSHOT-PARTIAL:%s:%s" % (Path(path).name, evidence["sha256"][:16])
            existing = con.execute("SELECT path_id FROM storage_path WHERE root_id=? AND relative_path=?", (ROOT_ID, relative)).fetchone()
            if existing:
                links = con.execute("""SELECT a.artifact_key,a.sha256,a.byte_size,al.availability
                    FROM artifact_location al JOIN artifact a USING(artifact_id) WHERE al.path_id=?""", (existing[0],)).fetchall()
                expected_state = "MISSING" if row["state"] == "ABSENT_AFTER_ARCHIVE_REPLACEMENT" else "REMOVED"
                if links and not (len(links) == 1 and links[0]["artifact_key"] == artifact_key
                    and links[0]["sha256"] == evidence["sha256"] and links[0]["byte_size"] == evidence["size_bytes"]
                    and links[0]["availability"] == expected_state and batch and batch[0] == "COMPLETED"):
                    raise RuntimeError("unexpected existing artifact location for candidate: " + path)
            plan.append((path, relative, row, evidence, artifact_key))

        deleted = [x for x in plan if x[2]["state"] == "PRESENT"]
        absent = [x for x in plan if x[2]["state"] == "ABSENT_AFTER_ARCHIVE_REPLACEMENT"]
        logical = sum(x[3]["size_bytes"] for x in deleted)
        allocated_rows = [x[3].get("allocated_bytes") for x in deleted]
        allocated = sum(allocated_rows) if all(x is not None for x in allocated_rows) else None
        if not args.apply:
            print(json.dumps({"mode": "READ_ONLY_PREFLIGHT", "cleanup_batch_id": BATCH,
                "candidate_paths": len(plan), "files_to_delete": len(deleted), "paths_already_absent": len(absent),
                "logical_bytes": logical, "allocated_bytes_by_stat": allocated,
                "replacement_snapshot_sha256": arc["remote"]["sha256"],
                "cleanup_receipt_sha256": sha256(RECEIPT), "preflight": "PASS"}, indent=2, sort_keys=True))
            return

        source_specs = [
            ("initial", INITIAL, sha256(INITIAL), "SQLITE_SNAPSHOT_PARTIAL_INITIAL_CAPTURE", initial["captured_utc"],
             "Original hashes/stat recorded before an intervening path-state change; retained as historical evidence, not deletion proof."),
            ("intervening", INTERVENING, sha256(INTERVENING), "SQLITE_SNAPSHOT_PARTIAL_INTERVENING_STAT", json.loads(INTERVENING.read_text(encoding="utf-8"))["observed_utc"],
             "Intermediate stat for the sibling .partial path; content hash was not captured and no deletion attribution is made."),
            ("predelete", PREDELETE, sha256(PREDELETE), "SQLITE_SNAPSHOT_PARTIAL_PREDELETE_CAPTURE", pre["captured_utc"],
             "Refreshed record assembled from preserved initial stat, the external exact hash/size deletion receipt, and a postcleanup observation of the other path; no all-user queue output is claimed."),
            ("cleanup", RECEIPT, sha256(RECEIPT), "SQLITE_SNAPSHOT_PARTIAL_CLEANUP_RECEIPT", receipt["captured_utc"],
             "Guarded removal receipt for the remaining partial and separate observation of the already-absent candidate."),
            ("replacement", ARCHIVE, sha256(ARCHIVE), "SQLITE_CATALOG_SNAPSHOT_ARCHIVE_RECEIPT", arc["remote"]["verified_utc"],
             "Authoritative external manifest for the current consistent SQLite snapshot, verified by size, SHA, quick_check and foreign_key_check."),
            ("external_manifest", EXTERNAL_MANIFEST, sha256(EXTERNAL_MANIFEST), "SQLITE_CATALOG_SNAPSHOT_EXTERNAL_MANIFEST", arc["remote"]["verified_utc"],
             "Original Rockfish snapshot manifest retained byte-for-byte."),
            ("external_purge", EXTERNAL_PURGE, sha256(EXTERNAL_PURGE), "SQLITE_CATALOG_SNAPSHOT_EXTERNAL_PURGE_RECEIPT", receipt["captured_utc"],
             "Original Rockfish cleanup receipt retained byte-for-byte."),
            ("superseded_archive", SUPERSEDED_ARCHIVE, sha256(SUPERSEDED_ARCHIVE), "SQLITE_CATALOG_SNAPSHOT_SUPERSEDED_RECEIPT", json.loads(SUPERSEDED_ARCHIVE.read_text(encoding="utf-8"))["created_utc"],
             "Earlier verified snapshot receipt; the same destination was later replaced by a newer verified snapshot."),
        ]
        src_ids = {}
        for label, path, digest, kind, stamp, notes in source_specs:
            key = "sqlite_snapshot_partial_%s:%s:%s" % (label, BATCH, digest[:20])
            con.execute("""INSERT OR IGNORE INTO registry_source
                (source_key,source_path,registry_kind,sha256,captured_utc,as_of_utc,immutable_snapshot,authority_note,notes)
                VALUES(?,?,?,?,?,?,1,?,?)""",
                (key, str(path.resolve()), kind, digest, stamp, stamp,
                 "User-directed exact-path cleanup after preserving a verified consistent provenance-catalog snapshot.", notes))
            src = con.execute("SELECT source_id,source_path,sha256 FROM registry_source WHERE source_key=?", (key,)).fetchone()
            if src["source_path"] != str(path.resolve()) or src["sha256"] != digest:
                raise RuntimeError("registry source identity conflict: " + label)
            src_ids[label] = src["source_id"]

        created = pre["captured_utc"]
        completed = receipt["captured_utc"]
        con.execute("""INSERT OR IGNORE INTO cleanup_batch
            (cleanup_batch_id,created_utc,source_root_id,policy,rationale,status,authorization_note,
             expected_bytes,actual_bytes,completed_utc,evidence_artifact_id)
            VALUES(?,?,?,?,?,'COMPLETED',?,?,?,?,?)""",
            (BATCH, created, ROOT_ID, "USER_DIRECTED_EXACT_HASHED_TEMP_TRANSFER_CLEANUP",
             "Remove the remaining same-owner incomplete SQLite transfer partial after verifying a replacement snapshot; record the other candidate as already absent without attributing its removal.",
             "User-directed cleanup of temporary reproducible data after preserving SQL provenance.",
             logical, logical, completed, deliverable[0]))
        con.execute("UPDATE cleanup_batch SET status='COMPLETED',expected_bytes=?,actual_bytes=?,completed_utc=?,evidence_artifact_id=? WHERE cleanup_batch_id=?",
                    (logical, logical, completed, deliverable[0], BATCH))

        for path, relative, row, evidence, artifact_key in plan:
            missing = row["state"] == "ABSENT_AFTER_ARCHIVE_REPLACEMENT"
            notes = ("Historical hash/stat retained; path was absent after archive replacement and was not named in the external purge receipt. No deletion is attributed to that receipt."
                     if missing else
                     "Exact pre-delete content hash/size verified by the external receipt; historical owner/stat evidence and external active-writer check retained; removed after replacement archive validation.")
            con.execute("""INSERT OR IGNORE INTO artifact
                (project_id,artifact_key,artifact_kind,semantic_role,owner_status,sha256,byte_size,
                 scientific_status,retention_class,notes)
                VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (PROJECT_ID, artifact_key, "SQLITE_SNAPSHOT_TRANSFER_PARTIAL",
                 "Historical or current temporary transfer of the provenance catalog, superseded by a verified consistent snapshot.",
                 "USER_CONFIRMED", evidence["sha256"], evidence["size_bytes"], "UNKNOWN", "TEMPORARY", notes))
            artifact_id = con.execute("SELECT artifact_id FROM artifact WHERE artifact_key=?", (artifact_key,)).fetchone()[0]
            con.execute("INSERT OR IGNORE INTO storage_path(root_id,relative_path,first_seen_utc) VALUES(?,?,?)",
                        (ROOT_ID, relative, created))
            path_id = con.execute("SELECT path_id FROM storage_path WHERE root_id=? AND relative_path=?", (ROOT_ID, relative)).fetchone()[0]
            availability = "MISSING" if missing else "REMOVED"
            first_verified = initial["captured_utc"] if missing else row.get("stat_captured_utc", created)
            last_verified = row.get("observed_absent_utc", completed) if missing else completed
            con.execute("""INSERT OR IGNORE INTO artifact_location
                (artifact_id,path_id,availability,first_verified_utc,last_verified_utc) VALUES(?,?,?,?,?)""",
                (artifact_id, path_id, availability, first_verified, last_verified))
            con.execute("UPDATE artifact_location SET availability=?,last_verified_utc=? WHERE artifact_id=? AND path_id=?",
                        (availability, last_verified, artifact_id, path_id))
            if missing:
                observed = row.get("intervening_stat_observation", {})
                disposition, reason, deletion_state, deleted_utc, actual_bytes = (
                    "HOLD", "Path was already absent at refreshed capture; do not attribute a deletion.", "HELD", None, None)
                note = ("Path was ABSENT at postcleanup observation %s; it was omitted from the external purge receipt. Earlier capture hash=%s, "
                        "size=%s, inode=%s. Intervening stat at %s recorded size=%s, mtime_ns=%s, inode=%s, SHA-256=NOT_CAPTURED. "
                        "No current content hash is asserted. "
                        "Absence is not attributed to this cleanup. Replacement snapshot=%s SHA-256=%s quick_check=ok foreign_key_violations=0.") % (
                    row.get("observed_absent_utc", completed), evidence["sha256"], evidence["size_bytes"], evidence["inode"],
                    observed.get("observed_utc"), observed.get("size_bytes"), observed.get("mtime_ns"), observed.get("inode"),
                    arc["remote"]["final_path"], arc["remote"]["sha256"])
            else:
                disposition, reason, deletion_state, deleted_utc, actual_bytes = (
                    "DELETE", "User-directed removal of an exact hash-verified superseded SQLite transfer partial.", "VERIFIED", completed, evidence["size_bytes"])
                note = ("External receipt verified ABSENT after unlink at %s; matching pre-delete SHA/size=%s/%s; historical stat from %s: uid=%s gid=%s mode=%s device=%s inode=%s nlink=%s mtime_ns=%s; "
                        "SHA-256=%s logical_bytes=%s allocated_bytes_by_st_blocks=%s. Replacement snapshot=%s SHA-256=%s; "
                        "remote quick_check=ok, foreign_key_violations=0. Quota delta was not measured.") % (
                    completed, evidence["sha256"], evidence["size_bytes"], row.get("stat_captured_utc"),
                    evidence["uid"], evidence["gid"], evidence["mode"], evidence["device"], evidence["inode"],
                    evidence["nlink"], evidence["mtime_ns"], evidence["sha256"], evidence["size_bytes"], evidence.get("allocated_bytes"),
                    arc["remote"]["final_path"], arc["remote"]["sha256"])
            con.execute("""INSERT INTO cleanup_item
                (cleanup_batch_id,artifact_id,disposition,decision_reason,owner_clearance,
                 pre_delete_sha256,pre_delete_size_bytes,pre_delete_mtime_ns,deletion_state,deleted_utc,actual_bytes,
                 legacy_cleanup_source_id,legacy_cleanup_table,legacy_cleanup_row_key,notes)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(cleanup_batch_id,artifact_id) DO UPDATE SET
                 disposition=excluded.disposition,decision_reason=excluded.decision_reason,owner_clearance=excluded.owner_clearance,
                 pre_delete_sha256=excluded.pre_delete_sha256,pre_delete_size_bytes=excluded.pre_delete_size_bytes,
                 pre_delete_mtime_ns=excluded.pre_delete_mtime_ns,deletion_state=excluded.deletion_state,
                 deleted_utc=excluded.deleted_utc,actual_bytes=excluded.actual_bytes,
                 legacy_cleanup_source_id=excluded.legacy_cleanup_source_id,
                 legacy_cleanup_table=excluded.legacy_cleanup_table,legacy_cleanup_row_key=excluded.legacy_cleanup_row_key,
                 notes=excluded.notes""",
                (BATCH, artifact_id, disposition, reason, "CLEARED", evidence["sha256"], evidence["size_bytes"],
                 evidence.get("mtime_ns"), deletion_state, deleted_utc, actual_bytes, src_ids["cleanup"],
                 "sqlite_snapshot_partial_cleanup_receipt", path, note))

        receipt_values = (src_ids["cleanup"], completed, receipt["files_deleted"], logical, allocated, None,
            "External receipt verifies one exact temporary file absent post-delete. A sibling path was absent in a later observation and is held/missing, not counted as deleted. Logical bytes from external receipt; allocated bytes unavailable. External receipt records an active-writer check; no all-user Slurm queue snapshot is retained. Quota delta unmeasured.")
        prior_receipts = con.execute("SELECT cleanup_execution_receipt_id FROM cleanup_execution_receipt WHERE cleanup_batch_id=?", (BATCH,)).fetchall()
        if len(prior_receipts) > 1:
            raise RuntimeError("multiple execution receipts already exist for this batch; refusing to collapse them")
        if prior_receipts:
            con.execute("""UPDATE cleanup_execution_receipt SET receipt_source_id=?,observed_utc=?,execution_state='COMPLETED',
                deleted_file_count=?,actual_logical_bytes=?,actual_allocated_bytes=?,queue_snapshot_source_id=?,notes=?
                WHERE cleanup_execution_receipt_id=?""", receipt_values + (prior_receipts[0][0],))
        else:
            con.execute("""INSERT INTO cleanup_execution_receipt
                (cleanup_batch_id,receipt_source_id,observed_utc,execution_state,deleted_file_count,
                 actual_logical_bytes,actual_allocated_bytes,queue_snapshot_source_id,notes)
                VALUES(?,?,?,'COMPLETED',?,?,?,?,?)""",
                (BATCH,) + receipt_values)

        relationships = [
            ("initial", "HISTORICAL_CANDIDATE_CAPTURE", "Original candidate hashes retained as historical evidence; no deletion is attributed to this capture."),
            ("intervening", "PATH_STATE_CHANGE_OBSERVATION", "Intermediate metadata for the un-attributed missing sibling path; its content hash was not captured."),
            ("predelete", "PRECHECKS_CLEANUP", "Refreshed path state; prior exact stat/hash plus external re-verification for the deleted file; queue output not retained."),
            ("cleanup", "VERIFIES_CLEANUP", "Exact one-path deletion receipt and separate already-absent path observation."),
            ("replacement", "VERIFIES_REPLACEMENT_ARCHIVE", "Consistent replacement SQLite snapshot archived and remotely validated before removal."),
            ("external_manifest", "SUPPORTS_REPLACEMENT_ARCHIVE", "Original Rockfish snapshot manifest retained byte-for-byte."),
            ("external_purge", "SUPPORTS_CLEANUP_EXECUTION", "Original Rockfish cleanup receipt retained byte-for-byte."),
            ("superseded_archive", "SUPERSEDED_SNAPSHOT_ARCHIVE", "Earlier consistent snapshot receipt retained as an intermediate version."),
        ]
        for label, relationship, notes in relationships:
            con.execute("""INSERT OR IGNORE INTO registry_entity_ref
                (source_id,entity_type,entity_key,catalog_entity_type,catalog_entity_key,relationship,notes)
                VALUES(?,'CLEANUP_EVIDENCE',?,'CLEANUP_BATCH',?,?,?)""",
                (src_ids[label], BATCH + ":" + label, BATCH, relationship, notes))
        if con.execute("PRAGMA foreign_key_check").fetchall():
            raise RuntimeError("foreign key violation during snapshot-partial cleanup import")
        con.commit()
        print(json.dumps({"mode": "APPLY", "cleanup_batch_id": BATCH, "files_deleted": receipt["files_deleted"],
            "paths_held_missing": len(absent), "logical_bytes": logical, "allocated_bytes_by_stat": allocated,
            "sources": src_ids, "quick_check": con.execute("PRAGMA quick_check").fetchone()[0],
            "foreign_key_violations": len(con.execute("PRAGMA foreign_key_check").fetchall())}, indent=2, sort_keys=True))
    except Exception:
        if con.in_transaction:
            con.rollback()
        raise
    finally:
        con.close()


if __name__ == "__main__":
    main()
