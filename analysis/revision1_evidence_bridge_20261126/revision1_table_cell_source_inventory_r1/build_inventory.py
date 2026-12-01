#!/usr/bin/env python3
"""Build a pinned, queryable inventory for the 202 non-S3 R1 table-cell claims.

This package indexes generator input sets and reviewed key rules. It deliberately
does not claim exact cell-to-source-row links where a per-cell key was not
resolved from the generator. All manuscript evidence statuses remain PARTIAL.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parent
CLAIMS = Path("analysis/manuscript_claim_evidence_matrix_revision1_20261125/MIGRATIONBENCH_R1_CLAIM_EVIDENCE_MATRIX_20261125.tsv")
CLAIMS_SHA = "8373598837d3525a0702c2be85954ad2335dadd29cb2878b3aff6bc0389072e0"
SOURCE_COMMIT = "30e99406086aaec85a35ae9867f692e889986dce"
DB = PACKAGE / "revision1_table_cell_source_inventory_r1.sqlite"
MANIFEST = PACKAGE / "snapshot_manifest.json"

# The row labels come from the explicit table coordinates and the submitted
# TeX cell inventory. Query rules are the archived generator's documented keys;
# RULE_ONLY is retained until a deterministic per-cell source-row key is stored.
PANEL_CONFIG = {
    "tab:a2_grouped_audit_summary": (
        "Table S2", "si/TableS02_a2_grouped_audit_summary", {
            1:"Header",2:"FT-600K",3:"Scratch",4:"Scratch-5%",5:"MPA0"},
        "route row + column field; G1 discrepancy uses grouped_neb_barrier_summary(pathway=1-4, model_id prefix); frame counts use zero_force_training_summary.dataset; seed count and RMSE use grouped_seed_comparison.family/seed; MPA0 G1 uses the family row.",
        "S2: 12 numeric cells have generator/input pins; no exact per-cell source-row IDs are exported by the generator.",
    ),
    "tab:resp-a1-reference-sets": (
        "Table R1", "response/TableR01_resp-a1-reference-sets", {
            1:"Header",2:"Legacy G1",3:"Canonical in-gap",4:"Discarded record"},
        "table row label selects record: A1 audit CSV record=DFT_reference or Foundation_historical_selfNEB; G1 cross-check uses dft_neb_barriers.path=1-4; canonical values use cr81 contract/qe summary path_id=2L-Cu__neb-gap-diffuse; Fig5 cross-check uses column_id=migration_in_gap_fixed.",
        "R1: exact source-key rules and five input pins are captured; generator has no per-cell mapping artifact and attempt links are absent.",
    ),
    "tab:resp-controlled-arms": (
        "Table R2", "response/TableR02_resp-controlled-arms", {
            1:"Header",2:"FT-600K",3:"Scratch-600K",4:"Scratch-5%",5:"FT-MultiT",6:"Scratch-MultiT",7:"MPA0 (zero-shot)",8:"Overlap header",9:"Full grouped 600K",10:"Scratch-5% subset"},
        "route row + column field; parity_summary key=(model,split,seed); grouped_seed_comparison key=(family,seed); zero_force_training_summary key=dataset; overlap source key=summaries.train. Scratch-5% test force RMSE is not derivable at submitted precision.",
        "R2 row 4 col 6 is SOURCE_PRECISION_GAP; output evidence explicitly reports source values round below submitted 342±15. Other cells have table/generator keys but not persisted per-cell source-row IDs.",
    ),
    "tab:resp-a3-path-errors": (
        "Table R3", "response/TableR03_resp-a3-path-errors", {
            1:"Header",2:"Q1 Scratch",3:"Q1 FT-600K",4:"Q2 Scratch",5:"Q2 FT-600K",6:"Q3 Scratch",7:"Q3 FT-600K",8:"G1 Scratch",9:"G1 FT-600K",10:"G1 Scratch-5%",11:"G2 Scratch",12:"G2 FT-600K",13:"Within-QL Scratch-600K"},
        "path row maps path_registry.name→audit_id; grouped NEB key=(pathway=audit_id, model_id prefix), aggregated across the exact three seed rows; canonical row key=(family=Scratch-600K,column_id=migration_within_ql_fixed).",
        "R3: generator defines path/family/model-prefix keys; no stored per-cell seed membership table or run/attempt link.",
    ),
    "tab:resp-a4-scope": (
        "Table R4", "response/TableR04_resp-a4-scope", {
            1:"Header",2:"Cr-doped Sb2Te3",3:"Cu/Li/Na in Sb2Te3",4:"Six dopant-host systems"},
        "qualitative scope cells map to the fixed-path profile set and endpoint summary; the 846 count is endpoint_level_summary.csv row count. Chemical formula digits are label text, not numeric result cells.",
        "R4 cells are qualitative except row 4 col 2; formula digits in row 2/3 col 1 are labels. Endpoint row count is an aggregate, not a model run claim.",
    ),
    "tab:resp-a6-shap-fidelity": (
        "Table R5", "response/TableR05_resp-a6-shap-fidelity", {
            1:"Header",2:"FT-600K",3:"FT-MultiT",4:"Scratch-600K",5:"Scratch-MultiT"},
        "row label→model_family in shap_seed_metrics.csv; per-seed cells use seed; R2 summary aggregates r2_5fold_cv over sorted seeds with sample SD.",
        "R5: source rows are keyable by model_family and seed, but aggregate provenance is not yet materialized per cell.",
    ),
    "tab:resp-c8-force-audit": (
        "Table R6", "response/TableR06_resp-c8-force-audit", {
            1:"Header",2:"Total records inspected",3:"Records with identically zero forces",4:"Zero-force isolated-atom energy references",5:"Unclassified zero-force records",6:"NEB-derived zero-force records"},
        "zero_force_training_manifest.csv aggregate filters: all rows; all_zero_force; zero_force_class=isolated_atom_reference/unclassified_zero_force; source_exporter=neb_exporter_lineage_present; summary JSON is cross-check.",
        "R6 values are aggregate counts; no individual source rows are linked to the manuscript cells.",
    ),
    "tab:resp-c9-md-endpoints": (
        "Table R7", "response/TableR07_resp-c9-md-endpoints", {
            1:"Header",2:"Foundation MPA-0",3:"Foundation MP-0b3",4:"Foundation OMAT-0",5:"FT-600K seed 123",6:"FT-600K seed 234",7:"FT-600K seed 345",8:"FT-MultiT seed 123",9:"FT-MultiT seed 234",10:"FT-MultiT seed 345",11:"Scratch-600K seed 123",12:"Scratch-600K seed 234",13:"Scratch-600K seed 345",14:"Scratch-MultiT seed 123",15:"Scratch-MultiT seed 234",16:"Scratch-MultiT seed 345"},
        "MD15_STATUS_AUDIT_R02.tsv key=model_id (with family/training_seed_or_variant); compare MD15_FIGURE_DATA_R06G.tsv on model_id; continuation column derives from md_protocol_manifest start_step×timestep_fs; outcome text maps audit status code.",
        "R7: table row→model identity rule is explicit; exact model_id per row and output file hash are not yet stored in a cell bridge.",
    ),
    "tab:resp-c10-grouped-split": (
        "Table R8", "response/TableR08_resp-c10-grouped-split", {
            1:"Header",2:"Train",3:"Validation",4:"Test"},
        "zero_force_training_summary.json files key by dataset=grouped_FT600K, grouped_FT600K_valid, grouped_FT600K_test; frame count and SHA256 prefix are fields of that exact file entry.",
        "R8: exact dataset keys are available; values are summary metadata, not a validation-performance result.",
    ),
    "tab:resp-c11-silhouette": (
        "Table R9", "response/TableR09_resp-c11-silhouette", {
            1:"Header",2:"Original output features Euclidean",3:"Original output features cosine",4:"Z-scored output features",5:"Common neighbour histogram",6:"Z-scored neighbour histogram",7:"t-SNE perplexity 5",8:"t-SNE perplexity 30",9:"t-SNE perplexity 50"},
        "original metrics key=space; t-SNE metrics key=perplexity, with seed rows collapsed only after the generator's equality check.",
        "R9: exact space/perplexity key rule; no per-cell database link or attempt-level embedding record.",
    ),
    "tab:resp-c12-feature-audit": (
        "Table R10", "response/TableR10_resp-c12-feature-audit", {
            1:"Header",2:"Frames",3:"Input feature columns",4:"Zero-valued placeholder",5:"Placeholder values equal to zero",6:"Columns retained after removal"},
        "fig6_current_input.npz archive key=features; shape and direct zero-column calculation; cross-check current_analysis_audit.json fields.",
        "R10: input NPZ SHA differs from the full-campaign SHA in audit JSON; shapes and removed-column result agree. Preserve discrepancy.",
    ),
    "tab:resp-c13-shap-reproduction": (
        "Table R11", "response/TableR11_resp-c13-shap-reproduction", {
            1:"Header",2:"Per-seed metrics",3:"Family-feature aggregate",4:"Seed-feature importance",5:"Frame-aligned attributions"},
        "row label→exact archived output filename from OUTPUTS; shapes are counted from archived CSV; maximum numeric difference is read from shap_reproduction_check.json.",
        "R11: max_abs_numeric_difference is a stored check result; rerun CSVs are not stored, so this package does not represent a fresh recomputation.",
    ),
}

def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def source_id(panel: str, path: str) -> str:
    return hashlib.sha256((panel + "\0" + path).encode()).hexdigest()[:24]

def main() -> None:
    if DB.exists() or MANIFEST.exists():
        raise SystemExit("refusing to overwrite the SQLite snapshot or manifest")
    claim_path = ROOT / CLAIMS
    if sha(claim_path) != CLAIMS_SHA:
        raise SystemExit("pinned claim TSV SHA-256 mismatch")
    claim_rows = list(csv.DictReader(claim_path.open(newline="", encoding="utf-8"), delimiter="\t"))
    selected = [r for r in claim_rows if r["claim_type"] == "TABLE_CELL" and r["sql_item_id"] != "Table S3"]
    if len(selected) != 202 or any(r["lineage_status"] != "PARTIAL" for r in selected):
        raise SystemExit(f"expected 202 PARTIAL non-S3 TABLE_CELL rows; found {len(selected)}")

    generators = []
    pins = []
    cell_pin_map: dict[str, set[str]] = {}
    rows = []
    numeric_label_ids = {
        "tab:resp-a4-scope-row2-col1", "tab:resp-a4-scope-row3-col1"
    }
    for panel, panel_rows in sorted({p: [r for r in selected if r["sql_panel"] == p] for p in PANEL_CONFIG}.items()):
        if not panel_rows:
            raise SystemExit(f"no claim rows found for {panel}")
        item, dirname, row_labels, key_rule, boundary = PANEL_CONFIG[panel]
        item_dir = Path("release/revision1_submitted_20261110/items") / dirname
        evidence_paths = list((ROOT / item_dir / "evidence").glob("*.json"))
        if len(evidence_paths) != 1:
            raise SystemExit(f"expected one evidence JSON for {panel}, found {len(evidence_paths)}")
        evidence_path = evidence_paths[0]
        evidence = json.loads(evidence_path.read_text())
        generator_path = ROOT / item_dir / "source" / Path(evidence["command"]).name
        if not generator_path.is_file() or sha(generator_path) != evidence["script_sha256"]:
            raise SystemExit(f"generator pin mismatch for {panel}")
        input_pins = evidence.get("inputs", {})
        output_pins = evidence.get("outputs", {})
        panel_source_records = []
        def register(role: str, rel: str, expected_sha: str, grain: str, boundary_text: str) -> str:
            path = ROOT / rel
            actual = sha(path) if path.is_file() else "0" * 64
            sid = source_id(panel, rel)
            record = {"source_id":sid,"table_panel":panel,"source_role":role,"source_path":rel,
                      "byte_size":path.stat().st_size if path.is_file() else 0,"sha256":actual,"expected_sha256":expected_sha,
                      "verification_status":("MISSING_PRESERVED" if not path.is_file() else
                          "PIN_MATCH" if actual == expected_sha else "PIN_MISMATCH_PRESERVED"),
                      "source_grain":grain,"status_boundary":boundary_text}
            pins.append(record); panel_source_records.append(sid)
            return sid
        evidence_rel = evidence_path.relative_to(ROOT).as_posix()
        register("GENERATOR_EVIDENCE_MANIFEST", evidence_rel, sha(evidence_path), "generator input/output pins and recorded checks", boundary)
        generator_rel = generator_path.relative_to(ROOT).as_posix()
        generator_sid = register("TABLE_GENERATOR", generator_rel, evidence["script_sha256"], "table-level computation; per-cell key export absent", boundary)
        for rel, expected in sorted(input_pins.items()):
            register("GENERATOR_INPUT", rel, expected, "input file as declared by archived evidence JSON", boundary)
        for rel, expected in sorted(output_pins.items()):
            register("GENERATOR_OUTPUT", rel, expected, "generated TeX table output as declared by archived evidence JSON", boundary)
        generators.append({"table_panel":panel,"item_id":item,"generator_path":generator_rel,
            "generator_sha256":evidence["script_sha256"],"evidence_manifest_path":evidence_rel,
            "evidence_manifest_sha256":sha(evidence_path),"generator_command":evidence.get("command",""),
            "environment":f"Python {evidence.get('python','unspecified')}",
            "table_level_validation":json.dumps(evidence.get("checks",[]),ensure_ascii=False,separators=(",",":")),
            "cell_linkage_boundary":boundary})
        for claim in panel_rows:
            match = re.fullmatch(re.escape(panel) + r"-row(\d+)-col(\d+)", claim["source_object_id"])
            if not match:
                raise SystemExit(f"unexpected source_object_id {claim['source_object_id']}")
            tr, tc = map(int, match.groups())
            if tr not in row_labels:
                raise SystemExit(f"row label not registered for {panel} row {tr}")
            map_status = "GENERATOR_INPUT_SET_RULE_ONLY"
            gap = "Exact source-row membership/key was not exported or resolved for this manuscript cell; input/generator pins are table-level."
            if claim["source_object_id"] == "tab:resp-controlled-arms-row4-col6":
                map_status = "SOURCE_PRECISION_GAP"
                gap = "Submitted 342±15 is not reproducible from archived 0.1 meV/A per-seed source values; evidence JSON records generated 341 and no higher-precision source in the repository."
            elif claim["source_object_id"] in numeric_label_ids:
                map_status = "LABEL_TOKEN_NOT_NUMERIC_RESULT"
                gap = "Digits are chemical formula subscripts in row-label text, not numeric result cells."
            elif panel == "tab:resp-c12-feature-audit":
                map_status = "INPUT_HASH_DISCREPANCY_RULE_ONLY"
                gap = boundary
            elif panel == "tab:resp-c13-shap-reproduction" and tr > 1 and tc == 4:
                map_status = "STORED_CHECK_NOT_FRESH_RERUN"
                gap = boundary
            elif not claim["numeric_tokens"]:
                map_status = "LABEL_OR_TEXT_RULE_ONLY"
                gap = "Manuscript label/header cell; retained to preserve the full 202-row TABLE_CELL inventory."
            row_label = row_labels[tr]
            rows.append({"matrix_id":claim["matrix_id"],"table_panel":panel,"source_object_id":claim["source_object_id"],
                "source_document":claim["source_document"],"source_document_sha256":claim["source_sha256"],
                "source_location":claim["source_location"],"table_row":tr,"table_col":tc,"row_label":row_label,
                "submitted_cell_text":claim["exact_source_quote_or_value"],"claim_lineage_status":claim["lineage_status"],
                "numeric_token_present":int(bool(claim["numeric_tokens"])),"source_mapping_status":map_status,
                "source_key_rule":key_rule,"known_gap":gap})
            cell_pin_map[claim["matrix_id"]]=set(panel_source_records)

    if len(rows) != 202 or len({r["matrix_id"] for r in rows}) != 202:
        raise SystemExit(f"cell inventory must contain 202 unique rows, found {len(rows)}")
    if sum(r["source_mapping_status"] == "SOURCE_PRECISION_GAP" for r in rows) != 1:
        raise SystemExit("expected exactly the documented R2 source-precision gap")

    con = sqlite3.connect(DB)
    try:
        con.execute("PRAGMA journal_mode=DELETE")
        con.execute("PRAGMA synchronous=FULL")
        con.executescript((PACKAGE / "schema.sql").read_text())
        con.executemany("INSERT INTO source_pin VALUES (:source_id,:table_panel,:source_role,:source_path,:byte_size,:sha256,:expected_sha256,:verification_status,:source_grain,:status_boundary)",pins)
        con.executemany("INSERT INTO publication_cell VALUES (:matrix_id,:table_panel,:source_object_id,:source_document,:source_document_sha256,:source_location,:table_row,:table_col,:row_label,:submitted_cell_text,:claim_lineage_status,:numeric_token_present,:source_mapping_status,:source_key_rule,:known_gap)",rows)
        con.executemany("INSERT INTO table_generator VALUES (:table_panel,:item_id,:generator_path,:generator_sha256,:evidence_manifest_path,:evidence_manifest_sha256,:generator_command,:environment,:table_level_validation,:cell_linkage_boundary)",generators)
        links=[(mid,sid,"GENERATOR_INPUT_OR_OUTPUT_PIN") for mid,sids in cell_pin_map.items() for sid in sorted(sids)]
        con.executemany("INSERT INTO cell_source_pin VALUES (?,?,?)",links)
        metadata={"source_commit":SOURCE_COMMIT,"claim_inventory_path":CLAIMS.as_posix(),"claim_inventory_sha256":CLAIMS_SHA,
          "included_rows":"202 non-S3 TABLE_CELL claims; S3 has separate 24-cell source-link package and one label record",
          "source_mapping_boundary":"Generator inputs are pinned; source_key_rule is a table-level recipe. Per-cell source-row keys are not claimed where unresolved.",
          "run_attempt_linkage":"NOT_LINKED","scientific_acceptance":"NOT_ASSESSED","claim_status_change":"NONE"}
        con.executemany("INSERT INTO snapshot_metadata VALUES (?,?)",metadata.items())
        con.commit()
        quick=con.execute("PRAGMA quick_check").fetchone()[0]
        fk=con.execute("PRAGMA foreign_key_check").fetchall()
        counts={"publication_cell":con.execute("SELECT count(*) FROM publication_cell").fetchone()[0],
                "source_pin":con.execute("SELECT count(*) FROM source_pin").fetchone()[0],
                "table_generator":con.execute("SELECT count(*) FROM table_generator").fetchone()[0],
                "cell_source_pin":con.execute("SELECT count(*) FROM cell_source_pin").fetchone()[0],
                "source_mapping_status":dict(con.execute("SELECT source_mapping_status,count(*) FROM publication_cell GROUP BY 1"))}
    finally:
        con.close()
    if quick != "ok" or fk or counts["publication_cell"] != 202:
        DB.unlink(missing_ok=True)
        raise SystemExit("SQLite integrity, FK, or row count validation failed")
    os.chmod(DB,0o600)
    manifest={"snapshot_id":"revision1_table_cell_source_inventory_r1","schema_version":1,
      "source_repo_commit":SOURCE_COMMIT,"claim_inventory":{"path":CLAIMS.as_posix(),"sha256":CLAIMS_SHA},
      "database":{"path":DB.name,"bytes":DB.stat().st_size,"sha256":sha(DB),"mode":"0600","quick_check":quick,"foreign_key_violations":len(fk)},
      "counts":counts,"pins":pins,"status_boundary":{"claim_status_changed":False,"run_attempt_linkage":"NOT_LINKED","scientific_acceptance":"NOT_ASSESSED"},
      "mapping_boundary":"This is a claim-cell inventory with pinned generator input sets and table-level key rules. It is not a complete cell-to-source-row crosswalk. The database labels unresolved per-cell source row membership explicitly.",
      "source_key_exceptions":{"R2_row4_col6":"SOURCE_PRECISION_GAP","R4_formula_label_rows":["tab:resp-a4-scope-row2-col1","tab:resp-a4-scope-row3-col1"],"R10":"input hash discrepancy preserved","R11":"stored check result; no fresh rerun"},
      "source_pin_exceptions":[p for p in pins if p["verification_status"]!="PIN_MATCH"]}
    MANIFEST.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n")
    sums=[]
    for f in sorted(PACKAGE.iterdir()):
        if f.is_file() and f.name != "SHA256SUMS": sums.append(f"{sha(f)}  {f.name}\n")
    (PACKAGE/"SHA256SUMS").write_text("".join(sums))
    print(f"PASS: {counts['publication_cell']} cells, {counts['source_pin']} pins, {counts['table_generator']} generators; quick_check={quick}; FK={len(fk)}")

if __name__ == "__main__":
    main()
