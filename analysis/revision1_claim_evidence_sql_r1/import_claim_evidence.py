#!/usr/bin/env python3
"""Build a frozen SQLite query snapshot of the submitted Revision 1 claim matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parent
MATRIX_DIR = ROOT / "analysis/manuscript_claim_evidence_matrix_revision1_20261125"
MATRIX_PATH = MATRIX_DIR / "MIGRATIONBENCH_R1_CLAIM_EVIDENCE_MATRIX_20261125.tsv"
MATRIX_MANIFEST = MATRIX_DIR / "manifest.json"
OVERLEAF_DIR = ROOT / "analysis/revision1_evidence_bridge_20261126/claim_matrix_r4_overleaf_live"
OVERLEAF_MANIFEST = OVERLEAF_DIR / "CAPTURE_MANIFEST.json"
OVERLEAF_DB = OVERLEAF_DIR / "overleaf_revision1_comparison.sqlite"
FIG5_INPUT = ROOT / "paper/revision1/data_processed/current_release/fig5_corrected_input.tsv"
FIG5_CORRECTION = ROOT / "paper/revision1/data_processed/current_release/fig5_correction_audit.json"
FIG5_RENDER_AUDIT = ROOT / "paper/revision1/data_processed/current_release/fig5_render_audit.json"
FIG5_PLOTTED = ROOT / "paper/revision1/data_processed/current_release/fig5_plotted_values.tsv"
FIG5_ASSET = ROOT / "paper/revision1/figures/main/fig5_NEB_main_figure_new.pdf"
FIG5_EVIDENCE = ROOT / "release/revision1_submitted_20261110/items/main/Fig5_task_matrix/evidence/Fig5_a-e.json"
FIG5_RENDER_SCRIPT = ROOT / "release/revision1_camera_ready/reproducibility/render_fig5_corrected.py"
SNAPSHOT_ID = "migrationbench_revision1_claim_evidence_20261201_r1"

SOURCE_ROLES = {
    "paper/revision1/sn-article-final.tex": "SUBMITTED_MAIN_MANUSCRIPT",
    "paper/revision1/sn-article-SI.tex": "SUBMITTED_SUPPLEMENTARY_INFORMATION",
    "paper/revision1/response_to_reviewers.tex": "SUBMITTED_REVIEWER_RESPONSE",
    "paper/revision1/evidence_index/claim_evidence_matrix.tsv": "REVIEWER_QUESTION_AND_EVIDENCE_LEDGER",
    "analysis/migrationbench_asset_registry_20261025/migrationbench_asset_registry.sqlite": "PAPER_RESULT_ASSET_REGISTRY",
    "paper/revision1/data_processed/current_release/fig5_corrected_input.tsv": "FIGURE5_120_ROW_CORRECTED_INPUT",
    "paper/revision1/data_processed/current_release/fig5_correction_audit.json": "FIGURE5_ROW_CORRECTION_AUDIT",
    "paper/revision1/data_processed/current_release/fig5_render_audit.json": "FIGURE5_RENDER_AUDIT",
    "paper/revision1/data_processed/current_release/fig5_plotted_values.tsv": "FIGURE5_PLOTTED_VALUE_EXPORT",
    "paper/revision1/figures/main/fig5_NEB_main_figure_new.pdf": "INCLUDED_MANUSCRIPT_FIGURE5_ASSET",
    "release/revision1_submitted_20261110/items/main/Fig5_task_matrix/evidence/Fig5_a-e.json": "FIGURE5_RELEASE_EVIDENCE_REPORT",
    "release/revision1_camera_ready/reproducibility/render_fig5_corrected.py": "FIGURE5_RENDERER_SOURCE",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_value(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def load_queries() -> dict[str, str]:
    source = (PACKAGE / "queries.sql").read_text()
    result: dict[str, str] = {}
    query_id = None
    body: list[str] = []
    for line in source.splitlines():
        if line.startswith("-- @"):
            if query_id:
                result[query_id] = "\n".join(body).strip()
            query_id = line[4:].strip()
            body = []
        elif query_id:
            body.append(line)
    if query_id:
        result[query_id] = "\n".join(body).strip()
    return result


def verify_inputs() -> tuple[dict, dict, list[dict], list[dict], dict[str, tuple], list[dict], dict[str, int], list[dict]]:
    matrix_manifest = json.loads(MATRIX_MANIFEST.read_text())
    overleaf_manifest = json.loads(OVERLEAF_MANIFEST.read_text())
    matrix_sha = sha256(MATRIX_PATH)
    if matrix_sha != matrix_manifest["output_sha256"]:
        raise SystemExit(f"claim matrix SHA mismatch: {matrix_sha}")
    for source_path, expected in matrix_manifest["pinned_inputs_sha256"].items():
        path = ROOT / source_path
        actual = sha256(path)
        if actual != expected:
            raise SystemExit(f"pinned source SHA mismatch for {source_path}: {actual}")
    declared = overleaf_manifest["sha256"]
    for filename, expected in declared.items():
        path = OVERLEAF_DIR / filename
        actual = sha256(path)
        if actual != expected:
            raise SystemExit(f"Overleaf capture SHA mismatch for {filename}: {actual}")
    with sqlite3.connect(f"file:{OVERLEAF_DB}?mode=ro", uri=True) as con:
        if con.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise SystemExit("Overleaf comparison SQLite quick_check failed")
        if con.execute("PRAGMA foreign_key_check").fetchall():
            raise SystemExit("Overleaf comparison SQLite has FK violations")
        rows = con.execute("SELECT comparison_status, COUNT(*) FROM file_comparison GROUP BY comparison_status").fetchall()
        observed = {str(status): int(n) for status, n in rows}
        asset_comparisons = {}
        for relpath in (
            "figures/main/fig5_NEB_main_figure_new.pdf",
            "figures/main/fig5_NEB_main_figure (2).pdf",
        ):
            row = con.execute(
                """SELECT comparison_status, submitted_blob_oid, submitted_size_bytes,
                          overleaf_blob_oid, overleaf_size_bytes
                   FROM file_comparison WHERE relative_path=?""",
                (relpath,),
            ).fetchone()
            if row is None:
                raise SystemExit(f"required Figure 5 comparison path missing: {relpath}")
            asset_comparisons[relpath] = tuple(row)
    expected_counts = {
        "IDENTICAL": overleaf_manifest["comparison_summary"]["IDENTICAL"]["paths"],
        "CONTENT_CHANGED": overleaf_manifest["comparison_summary"]["CONTENT_CHANGED"]["paths"],
        "SUBMITTED_ONLY": overleaf_manifest["comparison_summary"]["SUBMITTED_ONLY"]["paths"],
    }
    if observed != expected_counts:
        raise SystemExit(f"Overleaf comparison row counts mismatch: {observed}")
    included = asset_comparisons["figures/main/fig5_NEB_main_figure_new.pdf"]
    auxiliary = asset_comparisons["figures/main/fig5_NEB_main_figure (2).pdf"]
    if included != (
        "IDENTICAL", "f961557a1265d54f41b3d6321f5e9a627ad5f9db", 2235048,
        "f961557a1265d54f41b3d6321f5e9a627ad5f9db", 2235048,
    ):
        raise SystemExit(f"included Figure 5 asset identity changed: {included}")
    if auxiliary != (
        "CONTENT_CHANGED", "63d9c8c3e0b412e5724498f7a20c1eff557d63d6", 73505,
        "095bb5daec7ef11c2846c150842cf39ae552d0be", 72269,
    ):
        raise SystemExit(f"auxiliary Figure 5 page identity changed: {auxiliary}")
    main_tex = (ROOT / "paper/revision1/sn-article-final.tex").read_text()
    if r"\includegraphics[width=0.78\textwidth]{revision1/figures/main/fig5_NEB_main_figure_new.pdf}" not in main_tex:
        raise SystemExit("submitted main TeX no longer includes the captured Figure 5 final asset")
    fig5_evidence = json.loads(FIG5_EVIDENCE.read_text())
    figure_inputs = fig5_evidence["inputs"]
    source_file_by_expected = {
        FIG5_INPUT: "paper/revision1/data_processed/current_release/fig5_corrected_input.tsv",
        FIG5_CORRECTION: "paper/revision1/data_processed/current_release/fig5_correction_audit.json",
        FIG5_RENDER_AUDIT: "paper/revision1/data_processed/current_release/fig5_render_audit.json",
        FIG5_PLOTTED: "paper/revision1/data_processed/current_release/fig5_plotted_values.tsv",
        FIG5_ASSET: "paper/revision1/figures/main/fig5_NEB_main_figure_new.pdf",
        FIG5_RENDER_SCRIPT: "release/revision1_camera_ready/reproducibility/render_fig5_corrected.py",
    }
    for path, relpath in source_file_by_expected.items():
        expected = figure_inputs.get(relpath)
        actual = sha256(path)
        if expected != actual:
            raise SystemExit(f"Figure 5 evidence SHA mismatch for {relpath}: {actual}")
    with FIG5_INPUT.open("r", encoding="utf-8", newline="") as f:
        figure_rows = list(csv.DictReader(f, delimiter="\t"))
    if len(figure_rows) != 120:
        raise SystemExit(f"Figure 5 corrected input row count mismatch: {len(figure_rows)}")
    if len({(r["row_id"], r["column_id"]) for r in figure_rows}) != 120:
        raise SystemExit("Figure 5 corrected input has duplicate row_id/column_id keys")
    figure_status_counts = {}
    for row in figure_rows:
        figure_status_counts[row["scientific_status"]] = figure_status_counts.get(row["scientific_status"], 0) + 1
    if figure_status_counts != {"FINITE_DIAGNOSTIC": 75, "CONVERGED": 40, "NONCONVERGED": 5}:
        raise SystemExit(f"Figure 5 source status counts mismatch: {figure_status_counts}")
    correction_document = json.loads(FIG5_CORRECTION.read_text())
    correction_rows = correction_document["changes"]
    if len(correction_rows) != 2:
        raise SystemExit(f"expected two source-record corrections, observed {len(correction_rows)}")
    figure_by_key = {(r["row_id"], r["column_id"]): r for r in figure_rows}
    for correction in correction_rows:
        key = (correction["row_id"], correction["column_id"])
        current = figure_by_key.get(key)
        if current is None:
            raise SystemExit(f"correction does not bind a Figure 5 row: {key}")
        if (
            abs(float(current["predicted_value_eV"]) - float(correction["new_value"])) > 1e-12
            or current["scientific_status"] != correction["new_status"]
            or current["model_sha256"] != correction["model_sha256"]
            or current["correction_record_id"] != correction["raw_record_id"]
        ):
            raise SystemExit(f"Figure 5 row does not match correction audit: {key}")
    with MATRIX_PATH.open("r", encoding="utf-8", newline="") as f:
        matrix_rows = list(csv.DictReader(f, delimiter="\t"))
    if len(matrix_rows) != matrix_manifest["row_count"]:
        raise SystemExit(f"matrix row count mismatch: {len(matrix_rows)}")
    if len({r["matrix_id"] for r in matrix_rows}) != len(matrix_rows):
        raise SystemExit("duplicate matrix_id in source TSV")
    source_rows = []
    for path, role in SOURCE_ROLES.items():
        expected = matrix_manifest["pinned_inputs_sha256"].get(path)
        local = ROOT / path
        if expected is not None and sha256(local) != expected:
            raise SystemExit(f"pinned source SHA mismatch for {path}")
        source_rows.append({"path": path, "role": role, "sha256": sha256(local)})
    return matrix_manifest, overleaf_manifest, matrix_rows, source_rows, asset_comparisons, figure_rows, figure_status_counts, correction_rows


def build(output: Path) -> None:
    manifest_path = (
        PACKAGE / "SNAPSHOT_MANIFEST.json"
        if output.resolve() == (PACKAGE / "claim_evidence_r1.sqlite").resolve()
        else output.with_suffix(output.suffix + ".manifest.json")
    )
    if output.exists() or manifest_path.exists():
        raise SystemExit(f"refusing to overwrite existing output: {output}")
    matrix_manifest, overleaf_manifest, matrix_rows, source_rows, asset_comparisons, figure_rows, figure_status_counts, correction_rows = verify_inputs()
    current_commit = git_value("rev-parse", "HEAD")
    output.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(output)
    try:
        con.execute("PRAGMA foreign_keys=ON")
        con.executescript((PACKAGE / "schema.sql").read_text())
        con.execute(
            """INSERT INTO package_snapshot VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (
                SNAPSHOT_ID,
                "R1",
                current_commit,
                matrix_manifest["source_commit"],
                matrix_manifest["submitted_source_baseline"],
                datetime.now(timezone.utc).isoformat(),
                str(MATRIX_PATH.relative_to(ROOT)),
                matrix_manifest["output_sha256"],
                len(matrix_rows),
                "Submitted Revision 1 source matrix only; artifact lineage is not scientific validation.",
            ),
        )
        con.executemany(
            "INSERT INTO manuscript_asset_identity VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    "fig5_included_manuscript_asset",
                    "FIGURE_5_INCLUDED_BY_SUBMITTED_MAIN_TEX",
                    "paper/revision1/sn-article-final.tex:118",
                    "figures/main/fig5_NEB_main_figure_new.pdf",
                    "figures/main/fig5_NEB_main_figure_new.pdf",
                    asset_comparisons["figures/main/fig5_NEB_main_figure_new.pdf"][1],
                    asset_comparisons["figures/main/fig5_NEB_main_figure_new.pdf"][3],
                    asset_comparisons["figures/main/fig5_NEB_main_figure_new.pdf"][0],
                    asset_comparisons["figures/main/fig5_NEB_main_figure_new.pdf"][2],
                    str((OVERLEAF_DIR / "OVERLEAF_REVISION1_FILE_COMPARISON.tsv").relative_to(ROOT)),
                    "The included Figure 5 PDF is identical across captured trees; this comparison is Git blob identity, not scientific acceptance or final Canva pixel verification.",
                ),
                (
                    "fig5_auxiliary_script_page",
                    "AUXILIARY_RENDERER_SCRIPT_PAGE_NOT_INCLUDED_BY_MAIN_TEX",
                    "not included by paper/revision1/sn-article-final.tex",
                    "figures/main/fig5_NEB_main_figure (2).pdf",
                    "figures/main/fig5_NEB_main_figure (2).pdf",
                    asset_comparisons["figures/main/fig5_NEB_main_figure (2).pdf"][1],
                    asset_comparisons["figures/main/fig5_NEB_main_figure (2).pdf"][3],
                    asset_comparisons["figures/main/fig5_NEB_main_figure (2).pdf"][0],
                    asset_comparisons["figures/main/fig5_NEB_main_figure (2).pdf"][2],
                    str((OVERLEAF_DIR / "OVERLEAF_REVISION1_FILE_COMPARISON.tsv").relative_to(ROOT)),
                    "This auxiliary copy has the Forward peak versus Barrier wording and SCF-warning-footer difference; it is not the included manuscript asset.",
                ),
            ],
        )
        con.executemany(
            "INSERT INTO source_file VALUES(?,?,?,?)",
            [(SNAPSHOT_ID, r["path"], r["role"], r["sha256"]) for r in source_rows],
        )
        submitted, live = overleaf_manifest["sources"]
        con.executemany(
            "INSERT INTO manuscript_version VALUES(?,?,?,?,?,?,?,?)",
            [
                (
                    submitted["source_id"], "SUBMITTED_RELEASE", submitted["commit_oid"],
                    submitted["tree_prefix"], submitted["file_count"],
                    overleaf_manifest["captured_at_utc"], "SUBMITTED_HISTORICAL_RELEASE",
                    str((OVERLEAF_DIR / "README.md").relative_to(ROOT)),
                ),
                (
                    live["source_id"], "LIVE_OVERLEAF", live["commit_oid"],
                    live["tree_prefix"], live["file_count"],
                    overleaf_manifest["captured_at_utc"], "LIVE_TREE_METADATA_CAPTURE",
                    str((OVERLEAF_DIR / "README.md").relative_to(ROOT)),
                ),
            ],
        )
        con.execute(
            """INSERT INTO manuscript_version_relation VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (
                "submitted_to_overleaf_20261201",
                submitted["source_id"], live["source_id"],
                "GIT_TREE_PATH_AND_BLOB_COMPARISON",
                overleaf_manifest["comparison_summary"]["IDENTICAL"]["paths"],
                overleaf_manifest["comparison_summary"]["CONTENT_CHANGED"]["paths"],
                overleaf_manifest["comparison_summary"]["SUBMITTED_ONLY"]["paths"],
                overleaf_manifest["comparison_summary"].get("OVERLEAF_ONLY", {}).get("paths", 0),
                "figures/main/fig5_NEB_main_figure (2).pdf",
                str((OVERLEAF_DIR / "OVERLEAF_REVISION1_FILE_COMPARISON.tsv").relative_to(ROOT)),
            ),
        )
        columns = [
            "matrix_id","claim_type","source_document","source_location","source_object_id",
            "assertion_or_panel","exact_source_quote_or_value","numeric_tokens","referenced_labels",
            "sql_item_id","sql_panel","registry_content","artifact_pointer","artifact_sha256",
            "generator_or_query","registry_status","reproduction_status","lineage_status","gap_reason","source_sha256",
        ]
        placeholders = ",".join("?" for _ in range(len(columns) + 1))
        insert = f"INSERT INTO claim_evidence(snapshot_id,{','.join(columns)}) VALUES({placeholders})"
        con.executemany(insert, [(SNAPSHOT_ID, *(r[c] for c in columns)) for r in matrix_rows])
        figure_columns = [
            "row_id","row_label","model_kind","training_seed","column_id","column_label",
            "task_block","metric_type","raw_value_eV","predicted_value_eV","error_eV",
            "absolute_error_eV","n_available","n_expected","coverage_fraction","aggregation",
            "status_summary","source_artifact","model_sha256","scientific_status","publication_status",
            "reference_value_eV","error_definition","color_value_eV","color_vmin_eV","color_vmax_eV",
            "color_transform","color_scale","family","strategy","dft_reference_eV","source_status",
            "matrix_status","dft_reference_display_eV","correction_record_id",
        ]
        integer_fields = {"training_seed","n_available","n_expected"}
        float_fields = {
            "raw_value_eV","predicted_value_eV","error_eV","absolute_error_eV","coverage_fraction",
            "reference_value_eV","color_value_eV","color_vmin_eV","color_vmax_eV",
            "dft_reference_eV","dft_reference_display_eV",
        }
        normalized_figure_rows = []
        for row in figure_rows:
            values = []
            for column in figure_columns:
                value = row.get(column, "")
                if value == "" and column in integer_fields | float_fields:
                    value = None
                elif column in integer_fields:
                    numeric = float(value)
                    if not numeric.is_integer():
                        raise SystemExit(f"nonintegral integer field {column}: {value}")
                    value = int(numeric)
                elif column in float_fields:
                    value = float(value)
                values.append(value)
            normalized_figure_rows.append((SNAPSHOT_ID, *values))
        figure_placeholders = ",".join("?" for _ in range(len(figure_columns) + 1))
        figure_insert = f"INSERT INTO figure5_observation(snapshot_id,{','.join(figure_columns)}) VALUES({figure_placeholders})"
        con.executemany(figure_insert, normalized_figure_rows)
        con.executemany(
            "INSERT INTO figure5_correction VALUES(?,?,?,?,?,?,?,?,?)",
            [
                (
                    r["row_id"], r["column_id"], float(r["old_value"]), float(r["new_value"]),
                    r["old_status"], r["new_status"], r["model_sha256"], r["raw_record_id"],
                    str(FIG5_CORRECTION.relative_to(ROOT)),
                )
                for r in correction_rows
            ],
        )
        actual_figure_statuses = dict(
            con.execute("SELECT scientific_status,COUNT(*) FROM figure5_observation GROUP BY 1").fetchall()
        )
        if actual_figure_statuses != figure_status_counts:
            raise SystemExit(f"stored Figure 5 status counts mismatch: {actual_figure_statuses}")
        query_row_counts = {
            query_id: len(con.execute(sql).fetchall())
            for query_id, sql in load_queries().items()
        }
        con.commit()
        con.execute("PRAGMA optimize")
        con.commit()
        if con.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise SystemExit("new SQLite quick_check failed")
        if con.execute("PRAGMA foreign_key_check").fetchall():
            raise SystemExit("new SQLite foreign_key_check failed")
        actual = con.execute("SELECT COUNT(*) FROM claim_evidence").fetchone()[0]
        if actual != len(matrix_rows):
            raise SystemExit(f"database row count mismatch: {actual}")
        status_counts = [
            {"claim_type": str(t), "lineage_status": str(s), "rows": int(n)}
            for t, s, n in con.execute(
                "SELECT claim_type,lineage_status,COUNT(*) FROM claim_evidence GROUP BY 1,2 ORDER BY 1,2"
            ).fetchall()
        ]
        version_relation = dict(
            zip(
                (d[1] for d in con.execute("PRAGMA table_info(manuscript_version_relation)")),
                con.execute("SELECT * FROM manuscript_version_relation").fetchone(),
            )
        )
        asset_rows = [
            dict(zip((d[1] for d in con.execute("PRAGMA table_info(manuscript_asset_identity)")), r))
            for r in con.execute("SELECT * FROM manuscript_asset_identity ORDER BY asset_id").fetchall()
        ]
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        con.close()
    output.chmod(0o644)
    report = {
        "package": "MigrationBench Revision 1 claim evidence SQL snapshot",
        "package_version": "R1",
        "snapshot_id": SNAPSHOT_ID,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "verified_repo_commit": current_commit,
        "matrix_source_commit": matrix_manifest["source_commit"],
        "submitted_source_baseline": matrix_manifest["submitted_source_baseline"],
        "matrix_path": str(MATRIX_PATH.relative_to(ROOT)),
        "matrix_sha256": matrix_manifest["output_sha256"],
        "row_count": len(matrix_rows),
        "figure5_observation_count": len(figure_rows),
        "figure5_scientific_status_counts": figure_status_counts,
        "figure5_correction_count": len(correction_rows),
        "query_ids": list(load_queries()),
        "query_row_counts": query_row_counts,
        "source_files": source_rows,
        "status_counts": status_counts,
        "manuscript_versions": overleaf_manifest["sources"],
        "manuscript_version_relation": version_relation,
        "manuscript_asset_identity": asset_rows,
        "overleaf_capture_manifest_path": str(OVERLEAF_MANIFEST.relative_to(ROOT)),
        "overleaf_capture_manifest_sha256": sha256(OVERLEAF_MANIFEST),
        "overleaf_comparison_sqlite_sha256": sha256(OVERLEAF_DB),
        "database_path": str(output.name),
        "database_bytes": output.stat().st_size,
        "database_sha256": sha256(output),
        "schema_path": str((PACKAGE / "schema.sql").relative_to(ROOT)),
        "schema_sha256": sha256(PACKAGE / "schema.sql"),
        "queries_path": str((PACKAGE / "queries.sql").relative_to(ROOT)),
        "queries_sha256": sha256(PACKAGE / "queries.sql"),
        "sqlite_user_version": 1,
        "sqlite_quick_check": "ok",
        "sqlite_foreign_key_violations": 0,
        "file_mode_octal": "0644",
        "scope_boundary": "Submitted Revision 1 artifact-lineage matrix and source-tree relation only; not full result matrix, attempt-level E2E evidence, or scientific validation.",
    }
    manifest_path.write_text(json.dumps(report, indent=2) + "\n")
    manifest_path.chmod(0o644)
    print(f"built {output} rows={len(matrix_rows)} sha256={sha256(output)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=PACKAGE / "claim_evidence_r1.sqlite")
    args = parser.parse_args()
    build(args.output.resolve())


if __name__ == "__main__":
    main()
