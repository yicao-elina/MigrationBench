#!/usr/bin/env python3
"""Build a compact model-by-task status matrix from the pinned R4 SQLite source."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import stat
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB_OUT = HERE / "r4_model_task_matrix_r1.sqlite"
MANIFEST_OUT = HERE / "snapshot_manifest.json"
PIN_OUT = HERE / "XFORCE_MATRIX_SOURCE_PIN.json"
CHECKSUMS_OUT = HERE / "SHA256SUMS"
SOURCE_PATH = "/scratch16/pclancy3/yi/MigrationBench_data_archive/revision1_lineage_overlays/20261125_r4/migrationbench_r1_lineage_overlay_20261125_r4.sqlite"
SOURCE_SHA = "d033f47913eaf33d61a2ce7b0b0281b90b385d23190890a97f477e2f901896d7"
BASE_COMMIT = "7e540ccbe7c96b7e5dff6f9c89fd69bf4cd52b84"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_rows(connection: sqlite3.Connection, table: str) -> tuple[list[str], list[tuple]]:
    cursor = connection.execute(f"SELECT * FROM {table} ORDER BY 1")
    return [c[0] for c in cursor.description], cursor.fetchall()


def insert_rows(connection: sqlite3.Connection, table: str, columns: list[str], rows: list[tuple]) -> None:
    target_columns = columns
    if table == "model_registry":
        target_columns = columns + ["checkpoint_sha256_status"]
    elif table == "coverage_metadata":
        target_columns = columns + ["model_assignment_status"]
    placeholders = ",".join("?" for _ in target_columns)
    sql = f"INSERT INTO {table} ({','.join(target_columns)}) VALUES ({placeholders})"
    connection.executemany(sql, rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--r4-db", type=Path, required=True, help="read-only copy of the pinned R4 database")
    parser.add_argument("--output-db", type=Path, default=DB_OUT)
    parser.add_argument("--built-against-main-commit", default=BASE_COMMIT)
    args = parser.parse_args()

    source_db = args.r4_db.resolve()
    out_db = args.output_db.resolve()
    if out_db.exists() or MANIFEST_OUT.exists() or PIN_OUT.exists():
        raise SystemExit("refusing to overwrite database, manifest, or external pin")
    if not source_db.is_file() or sha256(source_db) != SOURCE_SHA:
        raise SystemExit("R4 source database is missing or SHA-256 differs from the pinned source")

    src = sqlite3.connect(f"file:{source_db}?mode=ro", uri=True)
    src.row_factory = None
    if src.execute("PRAGMA quick_check").fetchone()[0] != "ok":
        raise SystemExit("pinned source quick_check failed")
    if src.execute("PRAGMA foreign_key_check").fetchall():
        raise SystemExit("pinned source has foreign-key violations")

    source_tables = {
        "model_registry": "models",
        "task_registry": "tasks",
        "coverage_metadata": "coverage",
        "coverage_resolution": "coverage_resolution",
        "result_summary": "lineage_results",
        "lineage_run": "lineage_runs",
        "result_run_link": "result_run_links",
    }
    captured = {target: source_rows(src, source) for target, source in source_tables.items()}
    source_size = source_db.stat().st_size
    source_metadata = dict(src.execute("SELECT key,value FROM metadata"))
    src.close()

    out_db.parent.mkdir(parents=True, exist_ok=True)
    dst = sqlite3.connect(out_db)
    try:
        dst.execute("PRAGMA journal_mode=DELETE")
        dst.execute("PRAGMA synchronous=FULL")
        dst.execute("PRAGMA foreign_keys=ON")
        dst.executescript((HERE / "schema.sql").read_text(encoding="utf-8"))
        dst.execute(
            "INSERT INTO source_snapshot VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("MIGRATIONBENCH_R1_R4_LINEAGE", SOURCE_PATH, SOURCE_SHA, source_size,
             args.built_against_main_commit, source_metadata.get("registry_version", "UNKNOWN"),
             "ok", 0, "NOT_ASSESSED",
             "R4 source-native models, task definitions, coverage metadata, result summaries, runs, and explicit result-run links."),
        )

        for target in ("model_registry", "task_registry"):
            columns, rows = captured[target]
            if target == "model_registry":
                classified = []
                for row in rows:
                    record = dict(zip(columns, row))
                    sha = record["checkpoint_sha256"]
                    status = "MISSING_OR_EMPTY" if not sha else ("VALID_SHA256" if re.fullmatch(r"[0-9a-fA-F]{64}", sha) else "MALFORMED_NONEMPTY")
                    classified.append(tuple(row) + (status,))
                insert_rows(dst, target, columns, classified)
            else:
                insert_rows(dst, target, columns, rows)

        for target in ("coverage_metadata", "coverage_resolution", "result_summary", "lineage_run", "result_run_link"):
            columns, rows = captured[target]
            if target == "coverage_metadata":
                rows = [tuple(row) + ("EXACT_MODEL_ID" if row[1] is not None else "AGGREGATE_MODEL_UNRESOLVED",) for row in rows]
            insert_rows(dst, target, columns, rows)

        models = [row[0] for row in dst.execute("SELECT model_id FROM model_registry ORDER BY model_id")]
        tasks = [row[0] for row in dst.execute("SELECT task_id FROM task_registry ORDER BY task_id")]
        coverage_count = {(m, t): n for m, t, n in dst.execute(
            "SELECT model_id,task_id,count(*) FROM coverage_metadata WHERE model_id IS NOT NULL GROUP BY model_id,task_id")}
        result_count = {(m, t): n for m, t, n in dst.execute(
            "SELECT model_id,task_id,count(*) FROM result_summary WHERE model_id IS NOT NULL AND task_id IS NOT NULL GROUP BY model_id,task_id")}
        linked_count = {(m, t): n for m, t, n in dst.execute(
            "SELECT r.model_id,r.task_id,count(*) FROM result_run_link l JOIN result_summary r USING(result_id) "
            "WHERE r.model_id IS NOT NULL AND r.task_id IS NOT NULL GROUP BY r.model_id,r.task_id")}
        cells = []
        for model_id in models:
            for task_id in tasks:
                nc = coverage_count.get((model_id, task_id), 0)
                nr = result_count.get((model_id, task_id), 0)
                nl = linked_count.get((model_id, task_id), 0)
                status = (
                    "RESULT_SUMMARY_WITH_EXPLICIT_RUN_LINK" if nr and nl else
                    "RESULT_SUMMARY_WITHOUT_EXPLICIT_RUN_LINK" if nr else
                    "COVERAGE_METADATA_ONLY_NO_RESULT_SUMMARY" if nc else
                    "NO_COVERAGE_OR_RESULT_SUMMARY_IN_R4"
                )
                cells.append((f"MBR4::{model_id}::{task_id}", model_id, task_id,
                              "REGISTERED_CROSS_PRODUCT_DESIGN_ONLY", nc, nr, nl, status))
        dst.executemany("INSERT INTO design_cell VALUES (?,?,?,?,?,?,?,?)", cells)
        dst.commit()
        quick = dst.execute("PRAGMA quick_check").fetchone()[0]
        fk = dst.execute("PRAGMA foreign_key_check").fetchall()
        row_counts = {table: dst.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                      for table in ("model_registry", "task_registry", "design_cell", "coverage_metadata",
                                    "coverage_resolution", "result_summary", "lineage_run", "result_run_link")}
        hash_counts = dict(dst.execute("SELECT checkpoint_sha256_status,count(*) FROM model_registry GROUP BY 1"))
        observation_counts = dict(dst.execute("SELECT source_observation_status,count(*) FROM design_cell GROUP BY 1"))
        design_pairs_with_coverage = dst.execute("SELECT count(*) FROM design_cell WHERE coverage_metadata_row_count>0").fetchone()[0]
        design_pairs_with_summaries = dst.execute("SELECT count(*) FROM design_cell WHERE result_summary_row_count>0").fetchone()[0]
        design_pairs_with_links = dst.execute("SELECT count(*) FROM design_cell WHERE explicit_result_run_link_count>0").fetchone()[0]
        coverage_null_model_id = dst.execute("SELECT count(*) FROM coverage_metadata WHERE model_id IS NULL").fetchone()[0]
    finally:
        dst.close()
    src.close() if src else None

    if quick != "ok" or fk or row_counts["model_registry"] != 44 or row_counts["task_registry"] != 16 or row_counts["design_cell"] != 704:
        out_db.unlink(missing_ok=True)
        raise SystemExit("matrix row counts or SQLite checks failed")
    if row_counts["coverage_metadata"] != 110 or row_counts["result_summary"] != 229 or row_counts["lineage_run"] != 16 or row_counts["result_run_link"] != 3:
        out_db.unlink(missing_ok=True)
        raise SystemExit("pinned R4 source counts changed")

    out_db.chmod(0o600)
    matrix_sha = sha256(out_db)
    manifest = {
        "snapshot_id": "r4_model_task_matrix_r1",
        "schema_version": 1,
        "built_against_mb_main_commit": args.built_against_main_commit,
        "source_r4": {
            "path": SOURCE_PATH, "sha256": SOURCE_SHA, "bytes": source_size,
            "source_registry_version": source_metadata.get("registry_version", "UNKNOWN"),
            "source_scientific_acceptance": "NOT_ASSESSED"
        },
        "database": {"path": out_db.name, "bytes": out_db.stat().st_size,
                     "sha256": matrix_sha, "build_mode": "0600", "quick_check": quick,
                     "foreign_key_violations": len(fk), "sqlite_user_version": 1},
        "row_counts": row_counts,
        "model_checkpoint_sha256_status_counts": hash_counts,
        "design_pair_coverage": {
            "cross_product_design_pairs": 704,
            "pairs_with_model_specific_coverage_metadata": design_pairs_with_coverage,
            "pairs_with_model_task_result_summaries": design_pairs_with_summaries,
            "pairs_with_explicit_result_run_links": design_pairs_with_links,
            "coverage_rows_with_null_model_id": coverage_null_model_id,
            "distinct_model_specific_coverage_pairs": 52,
            "pairs_without_model_specific_coverage_metadata": 704 - design_pairs_with_coverage
        },
        "design_cell_source_observation_status_counts": observation_counts,
        "interpretation_boundary": "44x16 is a registered cross-product design, not 704 measured results. Coverage is metadata, result summaries retain R4 status, and only direct result_run_links count as attempt links. Missing combinations are not imputed."
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pin = {
        "pin_id": "MIGRATIONBENCH_R4_MODEL_TASK_STATUS_MATRIX_R1",
        "source_repository": "https://github.com/yicao-elina/MigrationBench.git",
        "source_main_commit_at_build": args.built_against_main_commit,
        "matrix_database_path_after_merge": "/scratch16/pclancy3/yi/MigrationBench/analysis/revision1_evidence_bridge_20261126/r4_model_task_matrix_r1/r4_model_task_matrix_r1.sqlite",
        "matrix_database_bytes": out_db.stat().st_size,
        "matrix_database_sha256": matrix_sha,
        "matrix_snapshot_manifest": "analysis/revision1_evidence_bridge_20261126/r4_model_task_matrix_r1/snapshot_manifest.json",
        "source_r4_database_path": SOURCE_PATH,
        "source_r4_database_sha256": SOURCE_SHA,
        "design_cell_count": 704,
        "model_count": 44,
        "task_count": 16,
        "model_checkpoint_join_rule": "Exact 64-character checkpoint SHA-256 only. Do not join by display name, model_id alias, family, seed, metric value, or task label.",
        "reuse_boundary": "This package reports MB source inventory/status. It does not make MB result rows into DUAL-X attempts or acceptance. Use the exact model hash plus task/operator/system/protocol scope; retain missing hashes and nonmatching protocol as NOT_LINKED.",
        "query_package": "analysis/revision1_evidence_bridge_20261126/r4_model_task_matrix_r1/queries.sql",
        "science_status": "NOT_ASSESSED"
    }
    PIN_OUT.write_text(json.dumps(pin, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    files = sorted(p for p in HERE.iterdir() if p.is_file() and p.name != CHECKSUMS_OUT.name)
    CHECKSUMS_OUT.write_text("".join(f"{sha256(p)}  {p.name}\n" for p in files), encoding="utf-8")
    print(f"PASS: {row_counts['model_registry']} models x {row_counts['task_registry']} tasks = {row_counts['design_cell']} design rows")
    print(f"DB bytes={out_db.stat().st_size} sha256={matrix_sha}; coverage_pairs={design_pairs_with_coverage}; result_pairs={design_pairs_with_summaries}; linked_pairs={design_pairs_with_links}")


if __name__ == "__main__":
    main()
