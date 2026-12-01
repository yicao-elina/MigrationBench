#!/usr/bin/env python3
"""Build a deterministic, additive source-row bridge for Revision 1 Table S3."""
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
BASE_COMMIT = "db71e1ac7a4e21a1b63bd8469c107e8b08fa018b"

PINS = {
    "MB_R1_CLAIM_TSV": {
        "path": "analysis/manuscript_claim_evidence_matrix_revision1_20261125/MIGRATIONBENCH_R1_CLAIM_EVIDENCE_MATRIX_20261125.tsv",
        "sha256": "8373598837d3525a0702c2be85954ad2335dadd29cb2878b3aff6bc0389072e0",
        "role": "claim-cell inventory",
        "grain": "one row per mixed-grain manuscript claim/cell; Table S3 has 24 count cells plus one text header cell",
        "boundary": "all 24 claim rows remain PARTIAL; this package does not change claim status",
    },
    "MB_R4_LINEAGE_SQLITE": {
        "path": "/scratch16/pclancy3/yi/MigrationBench_data_archive/revision1_lineage_overlays/20261125_r4/migrationbench_r1_lineage_overlay_20261125_r4.sqlite",
        "sha256": "d033f47913eaf33d61a2ce7b0b0281b90b385d23190890a97f477e2f901896d7",
        "role": "R4 source-native lineage snapshot",
        "grain": "R4 Table S3 inventory-count result keys; no run/attempt observations are asserted",
        "boundary": "source result and scientific statuses are copied verbatim; no status promotion",
    },
    "MB_SI_MANUSCRIPT": {
        "path": "paper/revision1/sn-article-SI.tex",
        "sha256": "2e65eb40ca03c0b90332ae64998447f453e33acdfeabfe51be8dcc66b8226ab5",
        "role": "submitted SI manuscript source",
        "grain": "Table S3 row/column layout and labels",
        "boundary": "used only to validate the table identity and vocabulary",
    },
    "MB_R02_COVERAGE_TSV": {
        "path": "paper/revision1/data_processed/current_release/cr_three_path_coverage_audit_R02.tsv",
        "sha256": "16413c0831c45205752384945a80d105647ec7e0043672baa819a95f2de0e3c2",
        "role": "Table S3 source count rows",
        "grain": "observable × path_class × group; inventory counts and source status",
        "boundary": "counts are inventory metadata, not model-level performance results",
    },
    "MB_R05_COVERAGE_TSV": {
        "path": "paper/revision1/data_processed/current_release/cr_three_path_coverage_audit_R05.tsv",
        "sha256": "753de574b2e73912500385f3edfbbdd088fae95623975a10c3d8ecab93db3cc3",
        "role": "comparison-only R05 coverage rows",
        "grain": "observable × path_class × group; used only to classify same-key matches or group reclassification conflicts",
        "boundary": "scratch_legacy is not equated with scratch_600k or scratch_multit by count",
    },
}

ROW_KEYS = {
    2: ("Fixed", "in-gap diffusion"),
    3: ("Fixed", "gap→QL"),
    4: ("Fixed", "within-QL"),
    5: ("Self", "in-gap diffusion"),
    6: ("Self", "gap→QL"),
    7: ("Self", "within-QL"),
}
COLUMN_GROUPS = {2: "foundation", 3: "scratch_legacy", 4: "ft_600k", 5: "ft_multit"}
OBSERVABLES = {
    "Fixed": "FIXED_PATH_SINGLE_POINT",
    "Self": "SELF_RELAXED_ENDPOINT_ONLY_NEB",
}
PATH_SOURCE_LABELS = {
    "in-gap diffusion": "in gap",
    "gap→QL": "gap to QL",
    "within-QL": "within QL",
}


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_pin(source_id: str, supplied_path: pathlib.Path) -> dict:
    expected = PINS[source_id]
    actual = sha256(supplied_path)
    if actual != expected["sha256"]:
        raise SystemExit(f"input SHA-256 mismatch for {source_id}: {actual}")
    return {
        "source_id": source_id,
        "source_role": expected["role"],
        "source_path": expected["path"],
        "byte_size": supplied_path.stat().st_size,
        "sha256": actual,
        "grain": expected["grain"],
        "status_boundary": expected["boundary"],
    }


def read_tsv(path: pathlib.Path) -> list[tuple[int, dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        return [(line_no, row) for line_no, row in enumerate(reader, start=2)]


def parse_count(text: str, matrix_id: str) -> int:
    value = text.strip()
    if not re.fullmatch(r"\d+", value):
        raise SystemExit(f"expected integer count in {matrix_id}, found {value!r}")
    return int(value)


def extract_claim_cells(path: pathlib.Path, si_sha: str) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    s3_rows = [r for r in rows if r["claim_type"] == "TABLE_CELL" and r["sql_item_id"] == "Table S3"]
    if len(s3_rows) != 25:
        raise SystemExit(f"expected 25 Table S3 claim rows including one label cell; found {len(s3_rows)}")
    cells = []
    for row in s3_rows:
        match = re.fullmatch(r"tab:profile_coverage-row(\d+)-col(\d+)", row["source_object_id"])
        if not match:
            raise SystemExit(f"unexpected Table S3 source_object_id: {row['source_object_id']}")
        table_row, table_col = map(int, match.groups())
        # The header label contains the numeral in FT-600K but is not a count cell.
        if (table_row, table_col) == (1, 4):
            if row["exact_source_quote_or_value"] != "FT-600K":
                raise SystemExit("Table S3 header cell no longer matches the pinned SI vocabulary")
            continue
        if table_row not in ROW_KEYS or table_col not in COLUMN_GROUPS:
            raise SystemExit(f"unexpected Table S3 numeric cell coordinates: {table_row},{table_col}")
        if row["source_document"] != PINS["MB_SI_MANUSCRIPT"]["path"]:
            raise SystemExit(f"unexpected source document on {row['matrix_id']}")
        if row["source_sha256"] != si_sha:
            raise SystemExit(f"manuscript SHA mismatch in claim row {row['matrix_id']}")
        if row["lineage_status"] != "PARTIAL":
            raise SystemExit(f"refusing unexpected claim status for {row['matrix_id']}: {row['lineage_status']}")
        operator, path_class = ROW_KEYS[table_row]
        expected_label = f"tab:profile_coverage: row {table_row} col {table_col} ({operator} / {PATH_SOURCE_LABELS[path_class]})"
        if row["assertion_or_panel"] != expected_label:
            raise SystemExit(f"claim row/column label mismatch for {row['matrix_id']}")
        cells.append({
            "matrix_id": row["matrix_id"],
            "source_object_id": row["source_object_id"],
            "source_document": row["source_document"],
            "source_location": row["source_location"],
            "table_row": table_row,
            "table_col": table_col,
            "operator_label": operator,
            "observable": OBSERVABLES[operator],
            "path_class": path_class,
            "group_name": COLUMN_GROUPS[table_col],
            "submitted_value": parse_count(row["exact_source_quote_or_value"], row["matrix_id"]),
            "claim_lineage_status": row["lineage_status"],
        })
    cells.sort(key=lambda row: (row["table_row"], row["table_col"]))
    if len(cells) != 24 or len({(c["table_row"], c["table_col"]) for c in cells}) != 24:
        raise SystemExit(f"expected 24 unique numeric Table S3 cells; found {len(cells)}")
    return cells


def parse_r4_key(source_row_key: str) -> tuple[str, str, str]:
    parts = [part.strip() for part in source_row_key.split("/")]
    if len(parts) != 3:
        raise SystemExit(f"unexpected R4 composite source_row_key: {source_row_key}")
    operator_label, r4_path_label, group_name = parts
    if operator_label not in ROW_KEYS[2][0:1] + ROW_KEYS[5][0:1]:
        raise SystemExit(f"unexpected R4 operator label: {operator_label}")
    path_map = {value: key for key, value in PATH_SOURCE_LABELS.items()}
    if r4_path_label not in path_map:
        raise SystemExit(f"unexpected R4 path label: {r4_path_label}")
    path_class = path_map[r4_path_label]
    if group_name not in COLUMN_GROUPS.values():
        raise SystemExit(f"unexpected R4 group label: {group_name}")
    return OBSERVABLES[operator_label], path_class, group_name


def get_r4_rows(r4_path: pathlib.Path, expected_r02_sha: str) -> list[dict]:
    uri = "file:" + r4_path.resolve().as_posix() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    try:
        if con.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise SystemExit("R4 quick_check failed")
        if con.execute("PRAGMA foreign_key_check").fetchall():
            raise SystemExit("R4 foreign_key_check failed")
        rows = con.execute(
            """SELECT x.result_id,x.result_key,x.source_row_key,x.evidence_status,
                      x.scientific_status,x.value_json,o.evidence_status AS object_link_status,
                      a.sha256 AS r02_sha256,a.source_path AS r02_path,
                      ra.evidence_status AS r02_link_status
                 FROM lineage_results x
                 JOIN manuscript_objects m ON m.object_key='Table S3::table:'||x.source_row_key
                 JOIN object_result_links o ON o.manuscript_object_id=m.manuscript_object_id AND o.result_id=x.result_id
                 JOIN result_artifact_links ra ON ra.result_id=x.result_id AND ra.artifact_role='SOURCE_ROW'
                 JOIN lineage_artifacts a ON a.artifact_id=ra.artifact_id
                WHERE x.result_key LIKE 'R1X:Table S3:table:%'
                  AND a.source_path=? AND a.sha256=?
                ORDER BY x.source_row_key""",
            (PINS["MB_R02_COVERAGE_TSV"]["path"], expected_r02_sha),
        ).fetchall()
        if len(rows) != 24:
            raise SystemExit(f"expected 24 R4 Table S3 exact source-row links; found {len(rows)}")
        output = []
        seen = set()
        for row in rows:
            key = parse_r4_key(row["source_row_key"])
            if key in seen:
                raise SystemExit(f"duplicate R4 composite key: {key}")
            seen.add(key)
            value = json.loads(row["value_json"])
            if value.get("source_scientific_status") != "INVENTORY_COUNT":
                raise SystemExit(f"unexpected R4 value grain for {row['result_key']}")
            if row["r02_sha256"] != expected_r02_sha or row["r02_link_status"] != "TRACEABLE":
                raise SystemExit(f"R4 source-row pin/link mismatch for {row['result_key']}")
            if row["object_link_status"] != "CONFLICT":
                raise SystemExit(f"unexpected preserved R4 object-link status for {row['result_key']}")
            if row["evidence_status"] != "CONFLICT":
                raise SystemExit(f"unexpected preserved R4 result evidence status for {row['result_key']}")
            output.append({
                "result_id": row["result_id"],
                "result_key": row["result_key"],
                "source_row_key": row["source_row_key"],
                "r4_evidence_status": row["evidence_status"],
                "object_link_status": row["object_link_status"],
                "r4_scientific_status": row["scientific_status"],
                "r4_source_publication_status": value.get("source_publication_status"),
                "r4_source_scientific_status": value.get("source_scientific_status"),
                "r4_submitted_value": int(value["submitted_or_source_value"]),
                "key": key,
            })
        return output
    finally:
        con.close()


def keyed_rows(path: pathlib.Path, source_id: str, fields: tuple[str, str, str]) -> dict:
    result = {}
    for line, row in read_tsv(path):
        key = tuple(row[field] for field in fields)
        if key in result:
            raise SystemExit(f"duplicate source key in {source_id} at line {line}: {key}")
        row["_source_line"] = line
        result[key] = row
    return result


def add_source_rows(db: sqlite3.Connection, cells: list[dict], r4_rows: list[dict], r02_path: pathlib.Path, r05_path: pathlib.Path, pins: dict) -> dict:
    r02 = keyed_rows(r02_path, "R02", ("observable", "path_class", "group"))
    r05 = keyed_rows(r05_path, "R05", ("observable", "path_class", "group"))
    if len(r02) != 24:
        raise SystemExit(f"expected 24 unique R02 rows; found {len(r02)}")
    if len(r05) != 30:
        raise SystemExit(f"expected 30 unique R05 rows; found {len(r05)}")
    r4_by_key = {r["key"]: r for r in r4_rows}
    if len(r4_by_key) != 24:
        raise SystemExit("R4 Table S3 composite keys are not unique")
    if set(r4_by_key) != set(r02):
        raise SystemExit("R4 and R02 explicit composite key sets differ")
    counts = {"R05_MATCH": 0, "GROUP_RECLASSIFICATION_CONFLICT": 0}
    link_rows = []
    for cell in cells:
        key = (cell["observable"], cell["path_class"], cell["group_name"])
        if key not in r4_by_key or key not in r02:
            raise SystemExit(f"no exact R4/R02 key for {cell['matrix_id']}: {key}")
        result = r4_by_key[key]
        r02_row = r02[key]
        r02_count = int(r02_row["n_models"])
        if r02_count != cell["submitted_value"] or r02_count != result["r4_submitted_value"]:
            raise SystemExit(f"count mismatch at explicit key {cell['matrix_id']}: {key}")
        if r02_row["status"] not in ("PLOTTED", "MISSING_OR_EXCLUDED"):
            raise SystemExit(f"unexpected R02 status for {cell['matrix_id']}: {r02_row['status']}")
        comparison = r05.get(key)
        r4_status = result["r4_source_publication_status"]
        if comparison is None:
            expected_status = "GROUP_RECLASSIFICATION_CONFLICT"
            if cell["group_name"] != "scratch_legacy":
                raise SystemExit(f"unexpected missing R05 key for {cell['matrix_id']}: {key}")
            if r4_status != expected_status:
                raise SystemExit(f"R4 conflict label mismatch for {cell['matrix_id']}: {r4_status}")
            r05_tuple = (None, None, None, None)
        else:
            expected_status = "R05_MATCH"
            if r4_status != expected_status:
                raise SystemExit(f"R4 match label mismatch for {cell['matrix_id']}: {r4_status}")
            if int(comparison["n_models"]) != r02_count or comparison["status"] != r02_row["status"]:
                raise SystemExit(f"R05 key comparison values/status differ for {cell['matrix_id']}: {key}")
            r05_tuple = (
                f"R05:{comparison['_source_line']}:{'|'.join(key)}",
                int(comparison["_source_line"]),
                int(comparison["n_models"]),
                comparison["status"],
            )
        counts[expected_status] += 1
        link_rows.append((
            cell["matrix_id"], result["result_key"], result["source_row_key"],
            f"R02:{r02_row['_source_line']}:{'|'.join(key)}", int(r02_row["_source_line"]),
            r02_count, r02_row["status"], expected_status, *r05_tuple,
            "INVENTORY_COUNT_SOURCE_ROW", "NOT_ASSESSED", "NOT_LINKED",
        ))
    if counts != {"R05_MATCH": 18, "GROUP_RECLASSIFICATION_CONFLICT": 6}:
        raise SystemExit(f"unexpected comparison counts: {counts}")
    db.executemany(
        """INSERT INTO publication_cell_source_link(
             matrix_id,result_key,result_source_row_key,r02_source_row_id,r02_line,
             r02_n_models,r02_status,r05_comparison_status,r05_source_row_id,r05_line,
             r05_n_models,r05_status,link_grain,scientific_acceptance,run_attempt_linkage)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        link_rows,
    )
    return counts


def build(args: argparse.Namespace) -> dict:
    claim_path = pathlib.Path(args.claim_tsv)
    r4_path = pathlib.Path(args.r4_db)
    si_path = pathlib.Path(args.si_source)
    r02_path = pathlib.Path(args.r02_tsv)
    r05_path = pathlib.Path(args.r05_tsv)
    output = pathlib.Path(args.output_db).resolve()
    manifest = pathlib.Path(args.manifest).resolve()
    if output.exists() or manifest.exists():
        raise SystemExit("refusing to overwrite database or manifest")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    pin_paths = {
        "MB_R1_CLAIM_TSV": claim_path,
        "MB_R4_LINEAGE_SQLITE": r4_path,
        "MB_SI_MANUSCRIPT": si_path,
        "MB_R02_COVERAGE_TSV": r02_path,
        "MB_R05_COVERAGE_TSV": r05_path,
    }
    pins = {key: file_pin(key, value) for key, value in pin_paths.items()}
    cells = extract_claim_cells(claim_path, pins["MB_SI_MANUSCRIPT"]["sha256"])
    r4_rows = get_r4_rows(r4_path, pins["MB_R02_COVERAGE_TSV"]["sha256"])

    fd, temp_name = tempfile.mkstemp(prefix=".s3links-", suffix=".sqlite.tmp", dir=str(output.parent))
    os.fchmod(fd, 0o600)
    os.close(fd)
    temp_db = pathlib.Path(temp_name)
    try:
        con = sqlite3.connect(str(temp_db))
        con.execute("PRAGMA foreign_keys=ON")
        con.execute("PRAGMA journal_mode=DELETE")
        con.executescript((PACKAGE / "schema.sql").read_text(encoding="utf-8"))
        con.executemany(
            "INSERT INTO source_pin VALUES(?,?,?,?,?,?,?)",
            [(k, v["role"], v["path"], pin_paths[k].stat().st_size, v["sha256"], v["grain"], v["boundary"])
             for k, v in PINS.items()],
        )
        con.executemany(
            """INSERT INTO publication_cell(
               matrix_id,source_object_id,source_document,source_location,table_id,table_row,
               table_col,operator_label,observable,path_class,group_name,submitted_value,claim_lineage_status)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [(c["matrix_id"], c["source_object_id"], c["source_document"], c["source_location"],
              "Table S3", c["table_row"], c["table_col"], c["operator_label"], c["observable"],
              c["path_class"], c["group_name"], c["submitted_value"], c["claim_lineage_status"])
             for c in cells],
        )
        con.executemany(
               """INSERT INTO r4_result_pointer(
               result_key,result_id,source_row_key,r4_evidence_status,r4_object_link_status,r4_scientific_status,
               r4_source_publication_status,r4_source_scientific_status,r4_submitted_value)
               VALUES(?,?,?,?,?,?,?,?,?)""",
            [(r["result_key"], r["result_id"], r["source_row_key"], r["r4_evidence_status"],
              r["object_link_status"], r["r4_scientific_status"], r["r4_source_publication_status"],
              r["r4_source_scientific_status"], r["r4_submitted_value"]) for r in r4_rows],
        )
        r02_items = read_tsv(r02_path)
        for line, row in r02_items:
            key = (row["observable"], row["path_class"], row["group"])
            con.execute("INSERT INTO r02_coverage_source_row VALUES(?,?,?,?,?,?,?)",
                        (f"R02:{line}:{'|'.join(key)}", line, *key, int(row["n_models"]), row["status"]))
        r05_items = read_tsv(r05_path)
        for line, row in r05_items:
            key = (row["observable"], row["path_class"], row["group"])
            con.execute("INSERT INTO r05_comparison_row VALUES(?,?,?,?,?,?,?,?)",
                        (f"R05:{line}:{'|'.join(key)}", line, *key, int(row["n_models"]),
                         int(row["n_profile_rows"]), row["status"]))
        counts = add_source_rows(con, cells, r4_rows, r02_path, r05_path, pins)
        metadata = {
            "snapshot_id": "revision1_s3_cell_source_links_r1",
            "built_from_mb_main": BASE_COMMIT,
            "scope": "24 numeric Table S3 cells only; the FT-600K header text cell is excluded",
            "source_link_status": "SOURCE_ROW_LINKED_WITH_PRESERVED_SOURCE_STATUS",
            "claim_status_policy": "all 24 source claim rows remain PARTIAL; this sidecar does not update the 639-row claim matrix",
            "status_counts": json.dumps(counts, sort_keys=True),
            "science_boundary": "inventory counts only; scientific acceptance NOT_ASSESSED; run/attempt linkage NOT_LINKED",
            "r02_r05_join_policy": "exact observable,path_class,group key; count/status are validation fields, never join keys",
            "r05_comparison_policy": "18 exact same-key R05_MATCH rows; 6 scratch_legacy keys remain GROUP_RECLASSIFICATION_CONFLICT",
        }
        con.executemany("INSERT INTO snapshot_metadata VALUES(?,?)", sorted(metadata.items()))
        con.commit()
        quick = con.execute("PRAGMA quick_check").fetchone()[0]
        fk = con.execute("PRAGMA foreign_key_check").fetchall()
        validations = {
            "publication_cells": con.execute("SELECT count(*) FROM publication_cell").fetchone()[0],
            "linked_cells": con.execute("SELECT count(DISTINCT matrix_id) FROM publication_cell_source_link").fetchone()[0],
            "r05_match": con.execute("SELECT count(*) FROM publication_cell_source_link WHERE r05_comparison_status='R05_MATCH'").fetchone()[0],
            "group_reclassification_conflict": con.execute("SELECT count(*) FROM publication_cell_source_link WHERE r05_comparison_status='GROUP_RECLASSIFICATION_CONFLICT'").fetchone()[0],
            "r4_source_rows": con.execute("SELECT count(*) FROM r4_result_pointer").fetchone()[0],
            "r02_rows": con.execute("SELECT count(*) FROM r02_coverage_source_row").fetchone()[0],
            "r05_rows": con.execute("SELECT count(*) FROM r05_comparison_row").fetchone()[0],
            "claim_statuses_not_partial": con.execute("SELECT count(*) FROM publication_cell WHERE claim_lineage_status<>'PARTIAL'").fetchone()[0],
            "run_attempt_links_not_unlinked": con.execute("SELECT count(*) FROM publication_cell_source_link WHERE run_attempt_linkage<>'NOT_LINKED'").fetchone()[0],
            "science_statuses_not_not_assessed": con.execute("SELECT count(*) FROM publication_cell_source_link WHERE scientific_acceptance<>'NOT_ASSESSED'").fetchone()[0],
        }
        con.close()
        if quick != "ok" or fk or validations != {
            "publication_cells":24,"linked_cells":24,"r05_match":18,
            "group_reclassification_conflict":6,"r4_source_rows":24,"r02_rows":24,"r05_rows":30,
            "claim_statuses_not_partial":0,"run_attempt_links_not_unlinked":0,
            "science_statuses_not_not_assessed":0,
        }:
            raise SystemExit(f"database acceptance check failed: quick_check={quick}, fk={len(fk)}, counts={validations}")
        os.chmod(temp_db, 0o600)
        # Atomic publication with a hard link; an existing target is never replaced.
        os.link(temp_db, output)
        temp_db.unlink()
    except Exception:
        try:
            temp_db.unlink()
        except OSError:
            pass
        raise

    manifest_data = {
        "snapshot_id": "revision1_s3_cell_source_links_r1",
        "built_from_mb_main": BASE_COMMIT,
        "database": output.name,
        "database_bytes": output.stat().st_size,
        "database_mode": format(output.stat().st_mode & 0o777, "04o"),
        "database_sha256": sha256(output),
        "sqlite_user_version": 1,
        "quick_check": "ok",
        "foreign_key_violations": 0,
        "source_pins": pins,
        "counts": validations,
        "status_counts": counts,
        "join_key": ["observable", "path_class", "group"],
        "explicit_boundaries": [
            "24 numeric Table S3 cells only; one header-label cell excluded",
            "all source claim rows remain PARTIAL",
            "18 R05 same-key matches and 6 scratch_legacy group-reclassification conflicts",
            "inventory counts only; no measured model-by-task outcome is asserted",
            "scientific acceptance NOT_ASSESSED; run/attempt linkage NOT_LINKED",
        ],
        "build_artifacts": {
            name: {"sha256": sha256(PACKAGE / name), "path": f"analysis/revision1_evidence_bridge_20261126/revision1_s3_cell_source_links_r1/{name}"}
            for name in ("schema.sql", "queries.sql", "build_s3_cell_source_links.py", "README.md")
        },
    }
    manifest_tmp = manifest.with_name("." + manifest.name + ".tmp")
    manifest_tmp.write_text(json.dumps(manifest_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(manifest_tmp, 0o600)
    os.link(manifest_tmp, manifest)
    manifest_tmp.unlink()
    return {"database": str(output), "manifest": str(manifest), "validation": validations,
            "database_sha256": manifest_data["database_sha256"], "status_counts": counts}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--claim-tsv", default=str(ROOT / PINS["MB_R1_CLAIM_TSV"]["path"]))
    parser.add_argument("--r4-db", default=PINS["MB_R4_LINEAGE_SQLITE"]["path"])
    parser.add_argument("--si-source", default=str(ROOT / PINS["MB_SI_MANUSCRIPT"]["path"]))
    parser.add_argument("--r02-tsv", default=str(ROOT / PINS["MB_R02_COVERAGE_TSV"]["path"]))
    parser.add_argument("--r05-tsv", default=str(ROOT / PINS["MB_R05_COVERAGE_TSV"]["path"]))
    parser.add_argument("--output-db", required=True)
    parser.add_argument("--manifest", default=str(PACKAGE / "snapshot_manifest.json"))
    args = parser.parse_args()
    print(json.dumps(build(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
