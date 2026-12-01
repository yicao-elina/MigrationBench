#!/usr/bin/env python3
"""Build an additive, source-pinned strict E2E figure-panel audit."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CLAIMS = ROOT / "analysis/manuscript_claim_evidence_matrix_revision1_20261125/MIGRATIONBENCH_R1_CLAIM_EVIDENCE_MATRIX_20261125.tsv"
OVERLAY_VALIDATION = ROOT / "analysis/revision1_evidence_bridge_20261126/claim_source_link_overlay_r2/ROCKFISH_QUERY_VALIDATION.json"
OVERLAY_MANIFEST = ROOT / "analysis/revision1_evidence_bridge_20261126/claim_source_link_overlay_r2/snapshot_manifest.json"
FIG5_MANIFEST = ROOT / "analysis/revision1_evidence_bridge_20261126/fig5_checkpoint_identity_audit_r1/snapshot_manifest.json"
DB = HERE / "figure_panel_e2e_audit_r1.sqlite"
MANIFEST = HERE / "snapshot_manifest.json"
CHECKSUMS = HERE / "SHA256SUMS"

EXPECTED_CLAIMS_SHA = "8373598837d3525a0702c2be85954ad2335dadd29cb2878b3aff6bc0389072e0"
EXPECTED_FINAL_TEX_SHA = "a2252edcf786a4ce575eb6afaa018b1b8aad5b8266874934b3da5fd95566416f"
EXPECTED_SI_TEX_SHA = "2e65eb40ca03c0b90332ae64998447f453e33acdfeabfe51be8dcc66b8226ab5"
EXPECTED_OVERLAY_DB_SHA = "9d88d61477e20c3685d8dead8e54f549ef3fa1fc703956c2994f06bd6f626792"
EXPECTED_FIG5_DB_SHA = "7e7a50989225ff8e2f9786b92d48bae9661f8531269642d0f8249e6cd14bd4c8"
STRICT_RULE = (
    "strict_e2e_v1 requires panel claim -> exact input/model identity -> run/attempt -> "
    "processing code and environment -> output hash -> caption/visual validation, with "
    "scientific acceptance assessed. A registry pointer, output export, or legacy TRACEABLE "
    "label alone is insufficient. The pinned panel-claim inventory has no explicit attempt-link field."
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def table_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def package_checksums() -> None:
    rows = []
    for path in sorted(HERE.iterdir()):
        if path.is_file() and path.name != CHECKSUMS.name:
            rows.append(f"{sha256(path)}  {path.name}\n")
    CHECKSUMS.write_text("".join(rows), encoding="utf-8")


def main() -> None:
    if DB.exists() or MANIFEST.exists():
        raise SystemExit("refusing to overwrite an existing audit database or manifest")
    if sha256(CLAIMS) != EXPECTED_CLAIMS_SHA:
        raise SystemExit("claim inventory SHA-256 mismatch")
    if sha256(OVERLAY_MANIFEST) != "28871d173a380b88dabe3968dc60a4d621af4940b9322d80b1ec85f875453f4c":
        raise SystemExit("R2 overlay manifest SHA-256 mismatch")
    if sha256(FIG5_MANIFEST) != "5132884893a99cca8032713d64c1ceec55b77a6ec1d903d19241feb67c3328bf":
        raise SystemExit("Figure 5 identity audit manifest SHA-256 mismatch")

    rows = [r for r in table_rows(CLAIMS) if r["claim_type"] == "FIGURE_PANEL"]
    if len(rows) != 30:
        raise SystemExit(f"expected 30 FIGURE_PANEL rows, found {len(rows)}")
    if {r["source_sha256"] for r in rows} != {EXPECTED_FINAL_TEX_SHA, EXPECTED_SI_TEX_SHA}:
        raise SystemExit("unexpected submitted manuscript source SHA values")
    missing = [r for r in rows if r["lineage_status"] == "MISSING"]
    if len(missing) != 1 or missing[0]["registry_status"] != "MISSING_SOURCE":
        raise SystemExit("expected exactly one MISSING_SOURCE panel registry row")
    if sum(r["lineage_status"] == "TRACEABLE" for r in rows) != 13:
        raise SystemExit("legacy TRACEABLE denominator changed")
    if sum(r["lineage_status"] == "PARTIAL" for r in rows) != 16:
        raise SystemExit("legacy PARTIAL denominator changed")

    overlay = json.loads(OVERLAY_VALIDATION.read_text(encoding="utf-8"))
    if overlay["database_sha256"] != EXPECTED_OVERLAY_DB_SHA:
        raise SystemExit("R2 overlay SQLite pin changed")
    if overlay["object_types"] != {"FIGURE_PANEL_REGISTRY_ROW": 13, "FIGURE_GROUP_SUMMARY": 30}:
        raise SystemExit("unexpected R2 panel registry/group-summary counts")
    if overlay["QCE13_source_status_counts"] != {"PRESENT": 29, "MISSING_OR_EXCLUDED": 1}:
        raise SystemExit("unexpected R05 summary-slot coverage")

    fig5 = json.loads(FIG5_MANIFEST.read_text(encoding="utf-8"))
    if fig5["database"]["sha256"] != EXPECTED_FIG5_DB_SHA:
        raise SystemExit("Figure 5 identity SQLite pin changed")
    if fig5["identity_audit_status_counts"] != {"IDENTITY_UNRESOLVED_DIFFERENT_HASHES": 24}:
        raise SystemExit("Figure 5 identity conflict count changed")

    con = sqlite3.connect(DB)
    try:
        con.execute("PRAGMA foreign_keys=ON")
        con.executescript((HERE / "schema.sql").read_text(encoding="utf-8"))
        for source_id, path, digest, role, n in [
            ("CLAIM_MATRIX_R1", str(CLAIMS.relative_to(ROOT)), EXPECTED_CLAIMS_SHA, "639-row source claim inventory; only FIGURE_PANEL rows copied", 639),
            ("SUBMITTED_MAIN_TEX", "paper/revision1/sn-article-final.tex", EXPECTED_FINAL_TEX_SHA, "submitted main manuscript source pinned by claim rows", None),
            ("SUBMITTED_SI_TEX", "paper/revision1/sn-article-SI.tex", EXPECTED_SI_TEX_SHA, "submitted SI source pinned by claim rows", None),
        ]:
            con.execute("INSERT INTO source_snapshot VALUES (?,?,?,?,?)", (source_id, path, digest, role, n))

        required = [
            "matrix_id", "claim_type", "source_document", "source_location", "source_object_id",
            "assertion_or_panel", "exact_source_quote_or_value", "numeric_tokens", "referenced_labels",
            "sql_item_id", "sql_panel", "registry_content", "artifact_pointer", "artifact_sha256",
            "generator_or_query", "registry_status", "reproduction_status", "lineage_status",
            "gap_reason", "source_sha256",
        ]
        for i, row in enumerate(rows, start=1):
            src = "SUBMITTED_SI_TEX" if row["source_sha256"] == EXPECTED_SI_TEX_SHA else "SUBMITTED_MAIN_TEX"
            canonical = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            key = hashlib.sha256(f"{EXPECTED_CLAIMS_SHA}:{i}:{canonical}".encode()).hexdigest()
            con.execute(
                "INSERT INTO figure_panel_claim VALUES (" + ",".join("?" for _ in range(22)) + ")",
                [key, i, "CLAIM_MATRIX_R1", row["claim_type"], row["source_document"], row["source_location"],
                 row["source_object_id"], row["assertion_or_panel"], row["exact_source_quote_or_value"],
                 row["numeric_tokens"], row["referenced_labels"], row["sql_item_id"], row["sql_panel"],
                 row["registry_content"], row["artifact_pointer"], row["artifact_sha256"],
                 row["generator_or_query"], row["registry_status"], row["reproduction_status"],
                 row["lineage_status"], row["gap_reason"], row["source_sha256"]],
            )
            status = "MISSING" if row["lineage_status"] == "MISSING" else "PARTIAL"
            artifact_sha = bool(re.fullmatch(r"[0-9a-fA-F]{64}", row["artifact_sha256"].strip()))
            gap = (
                "Submitted graphical abstract is marked MISSING_SOURCE; the inventory says it is present only in the received PDF, with no repository source asset."
                if status == "MISSING"
                else "The claim row does not join a complete exact input/model -> run/attempt -> code/environment -> output hash -> caption/visual validation chain, and scientific acceptance is NOT_ASSESSED at this grain."
            )
            legacy_semantics = (
                "Legacy TRACEABLE records an explicit registry pointer; it is not an E2E result or science acceptance."
                if row["lineage_status"] == "TRACEABLE"
                else "Original status retained verbatim; strict audit does not promote status."
            )
            con.execute(
                "INSERT INTO strict_e2e_assessment VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (key, status, STRICT_RULE, "YES", int(bool(row["artifact_pointer"].strip())),
                 int(artifact_sha), int(bool(row["generator_or_query"].strip())), 0,
                 "NOT_ASSESSED", gap, legacy_semantics),
            )

        related = [
            ("FIG4_R05_CLAIM_SOURCE_OVERLAY_R2", str(OVERLAY_VALIDATION.relative_to(ROOT)), sha256(OVERLAY_VALIDATION),
             overlay["database_path"], overlay["database_bytes"], overlay["database_sha256"],
             {"registry_rows": 13, "group_summary_slots": 30, "summary_present": 29, "summary_missing_or_excluded": 1,
              "evidence_links": 145, "run_attempt_NOT_LINKED": 56, "run_attempt_SUMMARY_ONLY": 89},
             "Independent pinned R2 overlay; Fig.4 slots are aggregate grain, missing slot is not zero attempts, science acceptance not assessed."),
            ("FIG5_IDENTITY_AUDIT_R1", str(FIG5_MANIFEST.relative_to(ROOT)), sha256(FIG5_MANIFEST),
             fig5["database"]["path"], fig5["database"]["bytes"], fig5["database"]["sha256"],
             {"identity_conflicts": 24, "groups": 12},
             "Separate 24-cell checkpoint identity audit; preserves unresolved different hashes and does not backfill the plotted model identity."),
        ]
        for snap in related:
            con.execute(
                "INSERT INTO related_audit_snapshot VALUES (?,?,?,?,?,?,?,?)",
                (snap[0], snap[1], snap[2], snap[3], snap[4], snap[5], json.dumps(snap[6], sort_keys=True), snap[7]),
            )
        con.commit()
        quick = con.execute("PRAGMA quick_check").fetchone()[0]
        fk = con.execute("PRAGMA foreign_key_check").fetchall()
        counts = dict(con.execute("SELECT strict_status,count(*) FROM strict_e2e_assessment GROUP BY 1"))
        claims_n = con.execute("SELECT count(*) FROM figure_panel_claim").fetchone()[0]
        if quick != "ok" or fk or claims_n != 30 or counts != {"MISSING": 1, "PARTIAL": 29}:
            raise SystemExit(f"database validation failed: quick={quick}, fk={len(fk)}, claims={claims_n}, statuses={counts}")
    finally:
        con.close()

    os.chmod(DB, 0o600)
    manifest = {
        "snapshot_id": "figure_panel_e2e_audit_r1_20261202",
        "created_utc": "2026-12-02",
        "database": {"path": DB.name, "bytes": DB.stat().st_size, "sha256": sha256(DB), "mode": "0600",
                     "sqlite_user_version": 1, "quick_check": quick, "foreign_key_violations": len(fk)},
        "row_counts": {"figure_panel_claim": claims_n, "strict_e2e_assessment": 30, "partial": 29, "missing": 1,
                       "complete": 0, "related_audit_snapshot": len(related)},
        "legacy_claim_inventory_status_counts": {"TRACEABLE": 13, "PARTIAL": 16, "MISSING": 1},
        "source_pins": {
            "claim_matrix_tsv": {"path": str(CLAIMS.relative_to(ROOT)), "sha256": EXPECTED_CLAIMS_SHA, "row_count": 639},
            "submitted_main_tex": {"path": "paper/revision1/sn-article-final.tex", "sha256": EXPECTED_FINAL_TEX_SHA},
            "submitted_si_tex": {"path": "paper/revision1/sn-article-SI.tex", "sha256": EXPECTED_SI_TEX_SHA},
            "claim_source_overlay_r2_validation": {"path": str(OVERLAY_VALIDATION.relative_to(ROOT)), "sha256": sha256(OVERLAY_VALIDATION),
                "database_sha256": EXPECTED_OVERLAY_DB_SHA},
            "fig5_identity_audit_manifest": {"path": str(FIG5_MANIFEST.relative_to(ROOT)), "sha256": sha256(FIG5_MANIFEST),
                "database_sha256": EXPECTED_FIG5_DB_SHA},
        },
        "strict_rule": STRICT_RULE,
        "boundaries": [
            "No synthetic manuscript claim IDs are created; source_row_key is a deterministic key for an exact source TSV row.",
            "Attempt links are absent at panel claim grain; absence here does not assert no other external evidence exists.",
            "The R2 Figure 4 overlay remains summary grain; its 29 present plus 1 missing slots are not 30 complete figure panels.",
            "The 24 Figure 5 identity conflicts remain in a separate source database and unresolved; no identity is inferred from labels or values.",
            "Scientific acceptance is NOT_ASSESSED; strict completeness status is not a science pass/fail.",
        ],
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    package_checksums()
    print(f"PASS: strict figure-panel audit {counts}; database {DB.stat().st_size} bytes {sha256(DB)}")


if __name__ == "__main__":
    main()
