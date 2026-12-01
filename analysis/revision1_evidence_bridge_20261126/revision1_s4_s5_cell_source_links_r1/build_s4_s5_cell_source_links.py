#!/usr/bin/env python3
"""Build additive, source-pinned containment links for R1 Tables S4 and S5."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pathlib
import re
import sqlite3
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
PACKAGE = pathlib.Path(__file__).resolve().parent
BASE_COMMIT = "0ed803c3c6e5e12e88befb2d881e12e6f81a25e5"
R4_PATH = "/scratch16/pclancy3/yi/MigrationBench_data_archive/revision1_lineage_overlays/20261125_r4/migrationbench_r1_lineage_overlay_20261125_r4.sqlite"
SI_PATH = "paper/revision1/sn-article-SI.tex"
CLAIM_PATH = "analysis/manuscript_claim_evidence_matrix_revision1_20261125/MIGRATIONBENCH_R1_CLAIM_EVIDENCE_MATRIX_20261125.tsv"
OVERLEAF_CAPTURE_MANIFEST_PATH = "analysis/revision1_evidence_bridge_20261126/claim_matrix_r4_overleaf_live/CAPTURE_MANIFEST.json"
OVERLEAF_CAPTURE_SQLITE_PATH = "analysis/revision1_evidence_bridge_20261126/claim_matrix_r4_overleaf_live/overleaf_revision1_comparison.sqlite"
OVERLEAF_CAPTURE_COMMIT = "de5adab0f53f0161878d12eb87a7b58b9196a8d4"
OVERLEAF_SI_BLOB_OID = "7804a5868c1d94aec973235b0fe63158befe0adb"

TABLES = {
    "Table S4": {
        "panel": "tab:current_neb_errors",
        "claim_id": "MBR1-REG-TableS4-tab_current_neb_errors",
        "table_path": "paper/revision1/tables/current_neb_errors.tex",
        "sha256": "2faaab944be402b919b2c05e5225acf1e603ea3add4bdcbd451523ff6f13dd84",
        "rows": ["MP-0B3", "OMAT-0", "MPA0", "FT-600K", "FT-MultiT", "Scratch-600K", "Scratch-MultiT"],
        "columns": ["In gap", "Within QL", "Pristine sliding", "Cr sliding"],
        "source_row_suffix": {
            "In gap": "migration_in_gap_fixed",
            "Within QL": "migration_within_ql_fixed",
            "Pristine sliding": "sliding_pristine_fixed",
            "Cr sliding": "sliding_cr_in_gap_fixed",
        },
        "si_label_line": "L151",
        "si_input_line": "L153",
    },
    "Table S5": {
        "panel": "tab:dft_neb_barriers_revised",
        "claim_id": "MBR1-REG-TableS5-tab_dft_neb_barriers_revised",
        "table_path": "paper/revision1/tables/dft_neb_barriers.tex",
        "sha256": "0820631f15ed2aebf54224e996b4d743a97b8d20b0144bab7617802d10ad08fc",
        "rows": ["G1", "G2", "Q1", "Q2", "Q3", "M1", "L1", "C1", "C2", "C3", "C4", "C5"],
        "columns": ["forward", "reverse"],
        "source_row_suffix": {"forward": "forward", "reverse": "reverse"},
        "si_label_line": "L157",
        "si_input_line": "L159",
        "physical_column_ordinals": {"forward": 4, "reverse": 5},
    },
}

PINS = {
    "MB_R1_CLAIM_TSV": {
        "path": CLAIM_PATH,
        "sha256": "8373598837d3525a0702c2be85954ad2335dadd29cb2878b3aff6bc0389072e0",
        "role": "639-row manuscript claim inventory",
        "grain": "mixed-grain manuscript claims; S4/S5 have one TABLE_OBJECT row each and no TABLE_CELL rows",
        "boundary": "only the unique parent TABLE_OBJECT row is linked; no synthetic TABLE_CELL claim IDs",
    },
    "MB_R4_LINEAGE_SQLITE": {
        "path": R4_PATH,
        "sha256": "d033f47913eaf33d61a2ce7b0b0281b90b385d23190890a97f477e2f901896d7",
        "role": "R4 source-native lineage snapshot",
        "grain": "52 table cell objects with exact R4 result and source_row_key records",
        "boundary": "all R4 object/result status values are copied verbatim; no scientific or run/attempt status promotion",
    },
    "MB_SUBMITTED_SI": {
        "path": SI_PATH,
        "sha256": "2e65eb40ca03c0b90332ae64998447f453e33acdfeabfe51be8dcc66b8226ab5",
        "role": "submitted Revision 1 SI source",
        "grain": "table labels, include paths, captions, and manuscript version",
        "boundary": "the archived Overleaf capture at 2026-12-01T07:03:51.531562Z recorded the SI blob as identical; this package pins the submitted SI SHA",
    },
    "MB_TABLE_S4_TEX": {
        "path": TABLES["Table S4"]["table_path"],
        "sha256": TABLES["Table S4"]["sha256"],
        "role": "submitted Table S4 source table",
        "grain": "7 model rows by 4 fixed-path discrepancy columns",
        "boundary": "table coordinates are keyed by pinned row/column labels; numeric values are not join keys",
    },
    "MB_TABLE_S5_TEX": {
        "path": TABLES["Table S5"]["table_path"],
        "sha256": TABLES["Table S5"]["sha256"],
        "role": "submitted Table S5 source table",
        "grain": "12 pathway rows by forward/reverse barrier columns; N_img is outside the R4 24-cell scope",
        "boundary": "table coordinates are keyed by pinned row/direction labels; numeric values are not join keys",
    },
    "MB_OVERLEAF_CAPTURE_MANIFEST": {
        "path": OVERLEAF_CAPTURE_MANIFEST_PATH,
        "sha256": "1b5f7b70dfd064612aa000af5a85156a76c201828e922a6d1b59f6dbb265c968",
        "role": "archived Overleaf metadata capture manifest",
        "grain": "capture timestamp, Overleaf commit and file comparison summary",
        "boundary": "archived capture at 2026-12-01T07:03:51.531562Z; not a live/current Overleaf-tip check",
    },
    "MB_OVERLEAF_CAPTURE_SQLITE": {
        "path": OVERLEAF_CAPTURE_SQLITE_PATH,
        "sha256": "2b2aeb01e182b4dee6d8552f593a4bfec9a823eb4bda87c4afa56a58942c3b92",
        "role": "archived Overleaf file comparison snapshot",
        "grain": "submitted and archived Overleaf file path/blob identities",
        "boundary": "used only to verify the SI blob identity at the archived capture; not current Overleaf state",
    },
}


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pin_file(source_id: str, path: pathlib.Path) -> dict:
    expected = PINS[source_id]
    actual = sha256(path)
    if actual != expected["sha256"]:
        raise SystemExit(f"SHA-256 mismatch for {source_id}: expected {expected['sha256']}, got {actual}")
    return {"source_id": source_id, **expected, "byte_size": path.stat().st_size}


def load_tsv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def table_rows(path: pathlib.Path) -> tuple[list[str], list[list[str]]]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    try:
        midrule = next(i for i, line in enumerate(lines) if "\\midrule" in line)
        start = midrule + 1
        stop = next(i for i, line in enumerate(lines[start:], start=start) if "\\bottomrule" in line)
    except StopIteration as exc:
        raise SystemExit(f"could not identify table body in {path}") from exc
    header_line = lines[midrule - 1].strip()
    body = [line.strip() for line in lines[start:stop] if "&" in line and "\\\\" in line]
    if not body:
        raise SystemExit(f"table body is empty: {path}")
    split_header = [cell.strip().replace("\\\\", "").strip() for cell in header_line.split("&")]
    header = [re.sub(r"^\$|\$$", "", cell).strip() for cell in split_header]
    split = [[cell.strip().replace("\\\\", "").strip() for cell in line.split("&")] for line in body]
    data = [[re.sub(r"\s+", " ", cell).strip() for cell in row] for row in split]
    return header, data


def validate_si(si: pathlib.Path, si_sha: str) -> None:
    text = si.read_text(encoding="utf-8")
    for table, meta in TABLES.items():
        label = rf"\\label\{{{re.escape(meta['panel'])}\}}"
        include = rf"\\input\{{revision1/tables/{re.escape(pathlib.Path(meta['table_path']).name)}\}}"
        if not re.search(label, text) or not re.search(include, text):
            raise SystemExit(f"SI does not contain expected label/include for {table}")
    if si_sha != PINS["MB_SUBMITTED_SI"]["sha256"]:
        raise SystemExit("submitted SI source pin mismatch")


def validate_archived_overleaf_capture(manifest_path: pathlib.Path, comparison_path: pathlib.Path, si_sha: str) -> dict:
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("captured_at_utc") != "2026-12-01T07:03:51.531562+00:00":
        raise SystemExit("unexpected archived Overleaf capture timestamp")
    versions={row["source_id"]:row for row in manifest.get("sources",[])}
    overleaf=versions.get("overleaf_main",{})
    if overleaf.get("commit_oid") != OVERLEAF_CAPTURE_COMMIT:
        raise SystemExit("archived Overleaf commit pin mismatch")
    if manifest.get("sha256",{}).get("overleaf_revision1_comparison.sqlite") != PINS["MB_OVERLEAF_CAPTURE_SQLITE"]["sha256"]:
        raise SystemExit("archived Overleaf manifest/database hash mismatch")
    uri="file:"+comparison_path.resolve().as_posix()+"?mode=ro"
    con=sqlite3.connect(uri,uri=True)
    try:
        if con.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise SystemExit("archived Overleaf comparison SQLite quick_check failed")
        if con.execute("PRAGMA foreign_key_check").fetchall():
            raise SystemExit("archived Overleaf comparison SQLite foreign_key_check failed")
        rows=con.execute(
            "SELECT comparison_status,submitted_blob_oid,overleaf_blob_oid,submitted_size_bytes,overleaf_size_bytes FROM file_comparison WHERE relative_path='sn-article-SI.tex'"
        ).fetchall()
        if len(rows)!=1 or rows[0][0]!="IDENTICAL" or rows[0][1]!=OVERLEAF_SI_BLOB_OID or rows[0][2]!=OVERLEAF_SI_BLOB_OID:
            raise SystemExit("archived Overleaf SI blob does not match the pinned submitted SI blob")
        if rows[0][3]!=33697 or rows[0][4]!=33697:
            raise SystemExit("archived Overleaf SI byte-size check failed")
    finally:
        con.close()
    return {"captured_at_utc":manifest["captured_at_utc"],"overleaf_commit":OVERLEAF_CAPTURE_COMMIT,
            "si_relative_path":"sn-article-SI.tex","si_comparison_status":"IDENTICAL",
            "si_git_blob_oid":OVERLEAF_SI_BLOB_OID,"si_sha256":si_sha,
            "capture_manifest_sha256":PINS["MB_OVERLEAF_CAPTURE_MANIFEST"]["sha256"],
            "comparison_sqlite_sha256":PINS["MB_OVERLEAF_CAPTURE_SQLITE"]["sha256"],
            "current_tip_status":"NOT_CHECKED_ARCHIVED_CAPTURE_ONLY"}


def validate_claim_anchors(rows: list[dict[str, str]], si_sha: str) -> dict[str, dict]:
    anchors = {}
    for table, meta in TABLES.items():
        selected = [r for r in rows if r["matrix_id"] == meta["claim_id"]]
        if len(selected) != 1:
            raise SystemExit(f"expected one claim TABLE_OBJECT anchor for {table}; found {len(selected)}")
        row = selected[0]
        expected = {
            "claim_type": "TABLE_OBJECT",
            "source_document": SI_PATH,
            "sql_item_id": table,
            "sql_panel": meta["panel"],
            "source_sha256": si_sha,
        }
        for key, value in expected.items():
            if row.get(key) != value:
                raise SystemExit(f"claim anchor mismatch for {table}: {key}={row.get(key)!r}, expected {value!r}")
        if row.get("source_object_id") != f"{table}:{meta['panel']}":
            raise SystemExit(f"unexpected source_object_id for {table}: {row.get('source_object_id')}")
        anchors[table] = row
    table_cell_rows = [r for r in rows if r["claim_type"] == "TABLE_CELL" and r.get("sql_item_id") in TABLES]
    if table_cell_rows:
        raise SystemExit(f"expected no S4/S5 TABLE_CELL claim IDs; found {len(table_cell_rows)}")
    return anchors


def validate_table_sources(table_paths: dict[str, pathlib.Path]) -> dict[str, tuple[list[str], list[list[str]]]]:
    parsed = {}
    for table, meta in TABLES.items():
        header, rows = table_rows(table_paths[table])
        if table == "Table S4":
            if header != ["Model", *meta["columns"]]:
                raise SystemExit(f"unexpected S4 column labels: {header}")
            row_labels = [row[0] for row in rows]
        else:
            # The TeX header is pinned by SHA; validate its five-column layout and the literal row/direction vocabulary.
            if len(header) != 5 or header[:2] != ["Name", "Class"]:
                raise SystemExit(f"unexpected S5 columns: {header}")
            row_labels = [row[0] for row in rows]
        if row_labels != meta["rows"]:
            raise SystemExit(f"row labels/order mismatch for {table}: {row_labels}")
        expected_columns = 5 if table == "Table S5" else 5
        if any(len(row) != expected_columns for row in rows):
            raise SystemExit(f"unexpected physical column count for {table}")
        parsed[table] = (header, rows)
    return parsed


def r4_cells(r4_path: pathlib.Path) -> tuple[list[dict], list[dict]]:
    uri = "file:" + r4_path.resolve().as_posix() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    try:
        if con.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise SystemExit("R4 quick_check failed")
        if con.execute("PRAGMA foreign_key_check").fetchall():
            raise SystemExit("R4 foreign_key_check failed")
        cells = con.execute(
            """SELECT m.manuscript_object_id,m.object_key,m.registry_item_id,m.registry_panel_id,
                      m.cell_key,m.source_path,m.source_sha256,m.evidence_status AS object_evidence_status,
                      m.scientific_status AS object_scientific_status,
                      x.result_id,x.result_key,x.source_row_key,x.evidence_status AS result_evidence_status,
                      x.scientific_status AS result_scientific_status,
                      count(DISTINCT rrl.result_id) AS run_link_count
                 FROM manuscript_objects m
                 JOIN object_result_links orl ON orl.manuscript_object_id=m.manuscript_object_id
                 JOIN lineage_results x ON x.result_id=orl.result_id
                 LEFT JOIN result_run_links rrl ON rrl.result_id=x.result_id
                WHERE m.object_kind='CELL' AND m.registry_item_id IN ('Table S4','Table S5')
                GROUP BY m.manuscript_object_id,x.result_id
                ORDER BY m.registry_item_id,m.cell_key"""
        ).fetchall()
        if len(cells) != 52 or len({r["manuscript_object_id"] for r in cells}) != 52:
            raise SystemExit(f"expected 52 unique S4/S5 R4 cells, found {len(cells)}")
        artifacts = con.execute(
            """SELECT m.manuscript_object_id,a.artifact_id,a.artifact_key,a.source_path,a.sha256,
                      a.byte_size,a.availability_status,a.scientific_status,ral.evidence_status
                 FROM manuscript_objects m
                 JOIN object_result_links orl ON orl.manuscript_object_id=m.manuscript_object_id
                 JOIN result_artifact_links ral ON ral.result_id=orl.result_id
                 JOIN lineage_artifacts a ON a.artifact_id=ral.artifact_id AND a.artifact_role='OUTPUT'
                WHERE m.object_kind='CELL' AND m.registry_item_id IN ('Table S4','Table S5')
                ORDER BY m.registry_item_id,m.cell_key,a.artifact_id"""
        ).fetchall()
        return [dict(r) for r in cells], [dict(r) for r in artifacts]
    finally:
        con.close()


def classify_cells(cells: list[dict], anchors: dict[str, dict], table_paths: dict[str, pathlib.Path]) -> list[dict]:
    parsed = validate_table_sources(table_paths)
    lookup = {}
    for row in cells:
        table = row["registry_item_id"]
        if table not in TABLES:
            raise SystemExit(f"unexpected R4 table id: {table}")
        meta = TABLES[table]
        if row["registry_panel_id"] != meta["panel"]:
            raise SystemExit(f"R4 panel mismatch for {row['object_key']}")
        if row["source_path"] != meta["table_path"] or row["source_sha256"] != meta["sha256"]:
            raise SystemExit(f"R4 manuscript table source pin mismatch for {row['object_key']}")
        if row["object_key"] != f"{table}::{row['cell_key']}":
            raise SystemExit(f"R4 object/cell key mismatch: {row['object_key']} vs {row['cell_key']}")
        match = re.fullmatch(r"table:(.+) / (.+)", row["cell_key"])
        if not match:
            raise SystemExit(f"unrecognized R4 cell key: {row['cell_key']}")
        row_key, col_key = match.groups()
        if row_key not in meta["rows"] or col_key not in meta["columns"]:
            raise SystemExit(f"row/column is absent from pinned manuscript table: {row['cell_key']}")
        h, body = parsed[table]
        row_ord = meta["rows"].index(row_key) + 1
        if table == "Table S4":
            col_ord = meta["columns"].index(col_key) + 2  # Model is physical column 1.
            suffix = meta["source_row_suffix"][col_key]
        else:
            col_ord = meta["physical_column_ordinals"][col_key]
            suffix = meta["source_row_suffix"][col_key]
        expected_source_row_key = f"{row_key} / {suffix}"
        if row["source_row_key"] != expected_source_row_key:
            raise SystemExit(f"R4 source_row_key mismatch for {row['object_key']}: {row['source_row_key']}")
        if row["result_key"] != f"R1X:{table}:{row['cell_key']}":
            raise SystemExit(f"R4 result key mismatch for {row['object_key']}")
        if row["run_link_count"] != 0:
            raise SystemExit(f"unexpected R4 run link for {row['result_key']}")
        cell = {
            **row,
            "parent_matrix_id": anchors[table]["matrix_id"],
            "table_id": table,
            "table_row_ordinal": row_ord,
            "table_row_key": row_key,
            "table_column_ordinal": col_ord,
            "table_column_key": col_key,
            "relation": "CONTAINED_BY_TABLE_OBJECT",
            "claim_cell_matrix_id": None,
            "science_assessment": "NOT_ASSESSED",
            "attempt_linkage": "NOT_LINKED",
        }
        key = (table,row_key,col_key)
        if key in lookup:
            raise SystemExit(f"duplicate exact table row/column key: {key}")
        lookup[key] = cell
    expected = set()
    for table, meta in TABLES.items():
        expected.update((table, row, col) for row in meta["rows"] for col in meta["columns"])
    if set(lookup) != expected or len(lookup) != 52:
        missing = sorted(expected - set(lookup))
        extra = sorted(set(lookup) - expected)
        raise SystemExit(f"R4/table key coverage mismatch; missing={missing}, extra={extra}")
    return sorted(lookup.values(), key=lambda r: (r["table_id"],r["table_row_ordinal"],r["table_column_ordinal"]))


def build(args: argparse.Namespace) -> dict:
    repo_root=pathlib.Path(args.repo_root) if args.repo_root else ROOT
    claim_path = pathlib.Path(args.claim_tsv)
    r4_path = pathlib.Path(args.r4_db)
    si_path = pathlib.Path(args.si_source)
    table_paths = {table: pathlib.Path(meta["table_path"]) if args.repo_root is None else pathlib.Path(args.repo_root)/meta["table_path"] for table,meta in TABLES.items()}
    if args.repo_root is None:
        table_paths = {table: ROOT/meta["table_path"] for table,meta in TABLES.items()}
    si_path = pathlib.Path(args.repo_root)/SI_PATH if args.repo_root else si_path
    claim_path = pathlib.Path(args.repo_root)/CLAIM_PATH if args.repo_root else claim_path
    output = pathlib.Path(args.output_db).resolve()
    manifest_path = pathlib.Path(args.manifest).resolve()
    if output.exists() or manifest_path.exists():
        raise SystemExit("refusing to overwrite database or manifest")
    pins = {
        "MB_R1_CLAIM_TSV": pin_file("MB_R1_CLAIM_TSV", claim_path),
        "MB_R4_LINEAGE_SQLITE": pin_file("MB_R4_LINEAGE_SQLITE", r4_path),
        "MB_SUBMITTED_SI": pin_file("MB_SUBMITTED_SI", si_path),
        "MB_TABLE_S4_TEX": pin_file("MB_TABLE_S4_TEX", table_paths["Table S4"]),
        "MB_TABLE_S5_TEX": pin_file("MB_TABLE_S5_TEX", table_paths["Table S5"]),
        "MB_OVERLEAF_CAPTURE_MANIFEST": pin_file("MB_OVERLEAF_CAPTURE_MANIFEST", repo_root/OVERLEAF_CAPTURE_MANIFEST_PATH),
        "MB_OVERLEAF_CAPTURE_SQLITE": pin_file("MB_OVERLEAF_CAPTURE_SQLITE", repo_root/OVERLEAF_CAPTURE_SQLITE_PATH),
    }
    validate_si(si_path, pins["MB_SUBMITTED_SI"]["sha256"])
    overleaf_capture=validate_archived_overleaf_capture(repo_root/OVERLEAF_CAPTURE_MANIFEST_PATH,
                                                       repo_root/OVERLEAF_CAPTURE_SQLITE_PATH,
                                                       pins["MB_SUBMITTED_SI"]["sha256"])
    claim_rows = load_tsv(claim_path)
    if len(claim_rows) != 639:
        raise SystemExit(f"expected 639 claim inventory rows; found {len(claim_rows)}")
    anchors = validate_claim_anchors(claim_rows, pins["MB_SUBMITTED_SI"]["sha256"])
    r4_rows, output_rows = r4_cells(r4_path)
    cells = classify_cells(r4_rows, anchors, table_paths)
    output_by_object = {}
    artifact_map = {}
    for a in output_rows:
        oid = a["manuscript_object_id"]
        artifact_map[a["artifact_id"]] = a
        output_by_object.setdefault(oid, []).append(a)
    s5_with_output = sum(bool(output_by_object.get(c["manuscript_object_id"])) for c in cells if c["table_id"] == "Table S5")
    s5_output_ids = {a["artifact_id"] for a in output_rows if next(c for c in cells if c["manuscript_object_id"] == a["manuscript_object_id"])["table_id"] == "Table S5"}
    if (len(output_rows),len(s5_output_ids),s5_with_output)!=(12,6,12):
        raise SystemExit(f"expected 12 S5 output links across 6 files and 12 cells; got {len(output_rows)}, {len(s5_output_ids)}, {s5_with_output}")
    if any(output_by_object.get(c["manuscript_object_id"]) for c in cells if c["table_id"] == "Table S4"):
        raise SystemExit("unexpected OUTPUT-role artifact linked to Table S4")

    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".s4s5links-", suffix=".sqlite.tmp", dir=str(output.parent))
    os.fchmod(fd, 0o600)
    os.close(fd)
    tmp_db = pathlib.Path(tmp_name)
    try:
        con = sqlite3.connect(str(tmp_db))
        con.execute("PRAGMA foreign_keys=ON")
        con.execute("PRAGMA journal_mode=DELETE")
        con.executescript((PACKAGE/"schema.sql").read_text(encoding="utf-8"))
        con.executemany("INSERT INTO source_pin VALUES(?,?,?,?,?,?,?)", [
            (k,v["role"],v["path"],v["byte_size"],v["sha256"],v["grain"],v["boundary"]) for k,v in pins.items()
        ])
        con.executemany("INSERT INTO table_object_anchor VALUES(?,?,?,?,?,?,?,?,?,?)", [
            (anchors[table]["matrix_id"],table,meta["panel"],anchors[table]["source_document"],anchors[table]["source_location"],
             anchors[table]["source_object_id"],pins["MB_SUBMITTED_SI"]["sha256"],
             anchors[table]["lineage_status"],"TABLE_OBJECT",None)
            for table,meta in TABLES.items()
        ])
        con.executemany(
            """INSERT INTO cell_source_link(
              r4_manuscript_object_id,r4_object_key,r4_result_id,r4_result_key,r4_source_row_key,
              parent_matrix_id,table_id,registry_panel_id,table_row_ordinal,table_row_key,
              table_column_ordinal,table_column_key,r4_cell_key,manuscript_source_path,
              manuscript_table_sha256,r4_object_evidence_status,r4_object_scientific_status,
              r4_result_evidence_status,r4_result_scientific_status,r4_result_run_link_count,
              relation,claim_cell_matrix_id,science_assessment,attempt_linkage)
              VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [(c["manuscript_object_id"],c["object_key"],c["result_id"],c["result_key"],c["source_row_key"],
              c["parent_matrix_id"],c["table_id"],c["registry_panel_id"],c["table_row_ordinal"],c["table_row_key"],
              c["table_column_ordinal"],c["table_column_key"],c["cell_key"],c["source_path"],c["source_sha256"],
              c["object_evidence_status"],c["object_scientific_status"],c["result_evidence_status"],
              c["result_scientific_status"],c["run_link_count"],c["relation"],c["claim_cell_matrix_id"],
              c["science_assessment"],c["attempt_linkage"]) for c in cells],
        )
        con.executemany("INSERT INTO output_artifact VALUES(?,?,?,?,?,?,?)", [
            (a["artifact_id"],a["artifact_key"],a["source_path"],a["sha256"],a["byte_size"],a["availability_status"],a["scientific_status"])
            for a in artifact_map.values()
        ])
        con.executemany("INSERT INTO cell_output_artifact_link VALUES(?,?,?,?)", [
            (a["manuscript_object_id"],a["artifact_id"],"DERIVED_FROM",a["evidence_status"]) for a in output_rows
        ])
        metadata = {
            "snapshot_id":"revision1_s4_s5_cell_source_links_r1",
            "built_from_mb_main":BASE_COMMIT,
            "scope":"52 R4 source cell objects; only containment links to the two exact TABLE_OBJECT claim rows",
            "relation":"CONTAINED_BY_TABLE_OBJECT",
            "claim_cell_ids":"0; inventory has no S4/S5 TABLE_CELL rows",
            "scientific_acceptance":"NOT_ASSESSED",
            "attempt_linkage":"NOT_LINKED; zero R4 result_run_links for the 52 result IDs",
            "archived_overleaf_capture":json.dumps(overleaf_capture,sort_keys=True),
            "status_policy":"copy R4 object and result evidence/scientific status fields verbatim",
            "join_policy":"exact table id, registry panel, version-pinned SI/table source hashes, explicit row and column labels, R4 object/result/source_row keys; values are not join keys",
        }
        con.executemany("INSERT INTO snapshot_metadata VALUES(?,?)",sorted(metadata.items()))
        con.commit()
        quick=con.execute("PRAGMA quick_check").fetchone()[0]
        fk=con.execute("PRAGMA foreign_key_check").fetchall()
        counts={
            "claim_inventory_rows":len(claim_rows),
            "table_object_anchors":con.execute("SELECT count(*) FROM table_object_anchor").fetchone()[0],
            "s4_cells":con.execute("SELECT count(*) FROM cell_source_link WHERE table_id='Table S4'").fetchone()[0],
            "s5_cells":con.execute("SELECT count(*) FROM cell_source_link WHERE table_id='Table S5'").fetchone()[0],
            "total_cells":con.execute("SELECT count(*) FROM cell_source_link").fetchone()[0],
            "unique_r4_object_keys":con.execute("SELECT count(DISTINCT r4_object_key) FROM cell_source_link").fetchone()[0],
            "unique_r4_source_row_keys":con.execute("SELECT count(DISTINCT r4_source_row_key) FROM cell_source_link").fetchone()[0],
            "claim_cell_ids":con.execute("SELECT count(claim_cell_matrix_id) FROM cell_source_link").fetchone()[0],
            "duplicate_exact_cell_keys":con.execute("SELECT count(*) FROM (SELECT table_id,table_row_key,table_column_key FROM cell_source_link GROUP BY 1,2,3 HAVING count(*)>1)").fetchone()[0],
            "s4_provisional_cells":con.execute("SELECT count(*) FROM cell_source_link WHERE table_id='Table S4' AND r4_result_scientific_status='PROVISIONAL'").fetchone()[0],
            "s5_provisional_cells":con.execute("SELECT count(*) FROM cell_source_link WHERE table_id='Table S5' AND r4_result_scientific_status='PROVISIONAL'").fetchone()[0],
            "s5_provenance_partial_cells":con.execute("SELECT count(*) FROM cell_source_link WHERE table_id='Table S5' AND r4_result_scientific_status='PROVENANCE_PARTIAL'").fetchone()[0],
            "s5_output_linked_cells":con.execute("SELECT count(DISTINCT c.r4_manuscript_object_id) FROM cell_source_link c JOIN cell_output_artifact_link l USING(r4_manuscript_object_id) WHERE c.table_id='Table S5'").fetchone()[0],
            "s5_output_artifacts":con.execute("SELECT count(DISTINCT l.artifact_id) FROM cell_source_link c JOIN cell_output_artifact_link l USING(r4_manuscript_object_id) WHERE c.table_id='Table S5'").fetchone()[0],
            "s5_cells_without_output":con.execute("SELECT count(*) FROM cell_source_link c WHERE c.table_id='Table S5' AND NOT EXISTS (SELECT 1 FROM cell_output_artifact_link l WHERE l.r4_manuscript_object_id=c.r4_manuscript_object_id)").fetchone()[0],
            "result_cells_with_run_link":con.execute("SELECT count(*) FROM cell_source_link WHERE r4_result_run_link_count>0").fetchone()[0],
            "non_not_assessed_science_rows":con.execute("SELECT count(*) FROM cell_source_link WHERE science_assessment<>'NOT_ASSESSED'").fetchone()[0],
            "non_unlinked_attempt_rows":con.execute("SELECT count(*) FROM cell_source_link WHERE attempt_linkage<>'NOT_LINKED'").fetchone()[0],
        }
        con.close()
        expected={"claim_inventory_rows":639,"table_object_anchors":2,"s4_cells":28,"s5_cells":24,"total_cells":52,
                  "unique_r4_object_keys":52,"unique_r4_source_row_keys":52,"claim_cell_ids":0,"duplicate_exact_cell_keys":0,
                  "s4_provisional_cells":28,"s5_provisional_cells":12,"s5_provenance_partial_cells":12,
                  "s5_output_linked_cells":12,"s5_output_artifacts":6,"s5_cells_without_output":12,
                  "result_cells_with_run_link":0,"non_not_assessed_science_rows":0,"non_unlinked_attempt_rows":0}
        if quick!="ok" or fk or counts!=expected:
            raise SystemExit(f"acceptance checks failed: quick_check={quick}; fk={len(fk)}; counts={counts}")
        os.chmod(tmp_db,0o600)
        os.link(tmp_db,output)
        tmp_db.unlink()
    except Exception:
        try:
            tmp_db.unlink()
        except OSError:
            pass
        raise

    manifest={
        "snapshot_id":"revision1_s4_s5_cell_source_links_r1","built_from_mb_main":BASE_COMMIT,
        "database":output.name,"database_bytes":output.stat().st_size,
        "database_mode":format(output.stat().st_mode&0o777,"04o"),"database_sha256":sha256(output),
        "sqlite_user_version":1,"quick_check":"ok","foreign_key_violations":0,"source_pins":pins,
        "archived_overleaf_capture":overleaf_capture,
        "counts":counts,"cell_scientific_status_counts":{"S4_PROVISIONAL":28,"S5_PROVISIONAL":12,"S5_PROVENANCE_PARTIAL":12},
        "output_boundary":{"S4_cells_with_OUTPUT":0,"S5_cells_with_OUTPUT":12,"S5_distinct_OUTPUT_files":6,"S5_cells_without_OUTPUT":12},
        "link_semantics":{"relation":"CONTAINED_BY_TABLE_OBJECT","TABLE_OBJECT_anchors":2,"TABLE_CELL_claim_ids":0,
                          "science_assessment":"NOT_ASSESSED","attempt_linkage":"NOT_LINKED"},
        "join_keys":["table_id","registry_panel_id","pinned manuscript/table SHA-256","table_row_key","table_column_key","r4_object_key","r4_result_key","r4_source_row_key"],
        "join_boundary":"No result value is used as a join key. R4 statuses are preserved verbatim.",
        "build_artifacts":{name:{"path":f"analysis/revision1_evidence_bridge_20261126/revision1_s4_s5_cell_source_links_r1/{name}","sha256":sha256(PACKAGE/name)} for name in ("schema.sql","queries.sql","build_s4_s5_cell_source_links.py","README.md")},
    }
    manifest_path.parent.mkdir(parents=True,exist_ok=True)
    tmp=manifest_path.with_name("."+manifest_path.name+".tmp")
    tmp.write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    os.chmod(tmp,0o600)
    os.link(tmp,manifest_path)
    tmp.unlink()
    return {"database":str(output),"manifest":str(manifest_path),"counts":counts,"database_sha256":manifest["database_sha256"]}


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument("--repo-root",default=str(ROOT))
    parser.add_argument("--claim-tsv",default=None)
    parser.add_argument("--r4-db",default=R4_PATH)
    parser.add_argument("--si-source",default=None)
    parser.add_argument("--output-db",required=True)
    parser.add_argument("--manifest",default=str(PACKAGE/"snapshot_manifest.json"))
    args=parser.parse_args()
    root=pathlib.Path(args.repo_root) if args.repo_root else ROOT
    args.claim_tsv=args.claim_tsv or str(root/CLAIM_PATH)
    args.si_source=args.si_source or str(root/SI_PATH)
    args.r02_tsv=None
    args.repo_root=str(root)
    print(json.dumps(build(args),indent=2,sort_keys=True))


if __name__=="__main__":
    main()
