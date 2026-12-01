#!/usr/bin/env python3
"""Build a compact, additive reconciliation snapshot for neb_data_infra.

The three JSON inputs are read-only copies of distinct Rockfish source states.
This builder does not copy trajectories, raw QE outputs, image arrays, or
iteration arrays into the snapshot.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
SOURCE_MANIFEST = HERE / "SOURCE_CAPTURE_MANIFEST.json"
QE_BRIDGE_MANIFEST = HERE / "ROCKFISH_QE_HASH_BRIDGE.tsv"
RECONSTRUCTION_MANIFEST = HERE / "ROCKFISH_RECONSTRUCTION_HASHES.tsv"
SCHEMA = HERE / "schema.sql"
OUTPUT = HERE / "neb_data_infra_reconciliation_r1.sqlite"
VARIANT_INPUTS = {
    "COMMITTED_HEAD": "committed_head_neb_database.json",
    "WORKING_TRACKED": "working_neb_database.json",
    "UNTRACKED_UPDATED": "untracked_neb_database_updated.json",
}
VARIANT_ORDER = tuple(VARIANT_INPUTS)
R1_QE_CLAIM_ID = "MBR1-REG-TableS5-tab_dft_neb_barriers_revised"


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def digest_json(value: Any) -> str:
    return digest_bytes(canonical_json(value).encode("utf-8"))


def json_summary(value: Any) -> Any:
    """Keep scalar differences exact, but summarize large list changes."""
    if isinstance(value, list):
        return {"type": "list", "length": len(value), "sha256": digest_json(value)}
    if isinstance(value, dict):
        return {"type": "object", "keys": sorted(value), "sha256": digest_json(value)}
    return value


def flattened_differences(before: Any, after: Any, prefix: str = "") -> list[tuple[str, Any, Any]]:
    if isinstance(before, dict) and isinstance(after, dict):
        out: list[tuple[str, Any, Any]] = []
        for key in sorted(set(before) | set(after)):
            path = f"{prefix}.{key}" if prefix else key
            if key not in before:
                out.append((path, {"type": "ABSENT"}, json_summary(after[key])))
            elif key not in after:
                out.append((path, json_summary(before[key]), {"type": "ABSENT"}))
            else:
                out.extend(flattened_differences(before[key], after[key], path))
        return out
    if before != after:
        return [(prefix or "$", json_summary(before), json_summary(after))]
    return []


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def bool_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(bool(value))


def path_values(value: Any) -> list[tuple[str, str | None]]:
    """Flatten file-registry path values without assuming list/dict payloads."""
    if value is None:
        return [("", None)]
    if isinstance(value, str):
        return [("", value)]
    if isinstance(value, list):
        return [(f"[{i}]", item if isinstance(item, str) else canonical_json(item)) for i, item in enumerate(value)] or [("", None)]
    if isinstance(value, dict):
        return [(f".{key}", item if isinstance(item, str) else canonical_json(item)) for key, item in sorted(value.items())] or [("", None)]
    return [("", canonical_json(value))]


def load_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def load_sources(source_dir: Path, manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    variants_by_id = {item["variant_id"]: item for item in manifest["variants"]}
    if set(variants_by_id) != set(VARIANT_INPUTS):
        raise ValueError("SOURCE_CAPTURE_MANIFEST.json must define exactly the three pinned variants")
    for variant_id, filename in VARIANT_INPUTS.items():
        item = variants_by_id[variant_id]
        path = source_dir / filename
        content = path.read_bytes()
        actual_sha = digest_bytes(content)
        if actual_sha != item["sha256"] or len(content) != item["size_bytes"]:
            raise ValueError(f"source pin mismatch for {variant_id}: sha256={actual_sha}, bytes={len(content)}")
        data = json.loads(content)
        records = data.get("calculations")
        if not isinstance(records, dict):
            raise ValueError(f"{variant_id}: calculations is not a JSON object")
        if len(records) != item["calculation_rows"]:
            raise ValueError(f"{variant_id}: observed {len(records)} rows, manifest pins {item['calculation_rows']}")
        if data.get("metadata", {}).get("total_calculations") != item["declared_calculation_rows"]:
            raise ValueError(f"{variant_id}: declared row count differs from the source capture manifest")
        loaded[variant_id] = {"manifest": item, "data": data, "records": records}
    return loaded


def validate_qe_bridge(rows: list[dict[str, str]], sources: dict[str, dict[str, Any]], mb_root: Path) -> list[dict[str, Any]]:
    if len(rows) != 15:
        raise ValueError(f"QE bridge must have exactly 15 raw-file observations, got {len(rows)}")
    registry_hashes: dict[str, str] = {}
    registry = mb_root / "registry/artifacts.sha256"
    for line in registry.read_text(encoding="utf-8").splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            registry_hashes[parts[1].strip()] = parts[0]

    result: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    field_for_name = {"neb.out": "neb_out", "sb2te3.dat": "sb2te3_dat", "sb2te3.xyz": "sb2te3_xyz"}
    for row in rows:
        calc_id = row["calc_id"]
        source_path = row["rockfish_source_path"]
        rel = row["migrationbench_relative_path"]
        if rel in seen_paths:
            raise ValueError(f"duplicate MB bridge path: {rel}")
        seen_paths.add(rel)
        local_file = mb_root / rel
        if not local_file.is_file():
            raise FileNotFoundError(local_file)
        content = local_file.read_bytes()
        mb_sha = digest_bytes(content)
        mb_size = len(content)
        source_sha = row["rockfish_source_sha256"]
        if mb_sha != source_sha or mb_size != int(row["rockfish_source_size_bytes"]):
            raise ValueError(f"source/MB SHA or size mismatch for {source_path}")
        if registry_hashes.get(rel) != mb_sha:
            raise ValueError(f"registry/artifacts.sha256 mismatch for {rel}")
        name = Path(source_path).name
        registry_field = field_for_name[name]
        for variant_id, bundle in sources.items():
            record = bundle["records"].get(calc_id)
            if record is None:
                raise ValueError(f"{variant_id} lacks bridge calculation {calc_id}")
            if record.get("file_registry", {}).get(registry_field) != source_path:
                raise ValueError(f"{variant_id}:{calc_id} does not point to {source_path}")
        result.append({**row, "migrationbench_sha256": mb_sha, "migrationbench_size_bytes": mb_size})
    return result


def status_for_locator(role: str, path: str | None, missing: set[str], exact_paths: set[tuple[str, str]]) -> tuple[int, str]:
    field = role.removeprefix("FILE_REGISTRY:").split("[", 1)[0]
    if path is None:
        if field in missing:
            return 1, "DECLARED_MISSING"
        return 0, "NOT_RECORDED"
    if (field, path) in exact_paths:
        return 0, "EXACT_HASH_MATCH"
    return 0, "NOT_CHECKED"


def insert_source_variant(db: sqlite3.Connection, item: dict[str, Any], source_data: dict[str, Any], readme_count: int, capture_utc: str) -> None:
    metadata = source_data["metadata"]
    observed_source_counts = Counter(row.get("source") for row in source_data["calculations"].values())
    db.execute(
        """INSERT INTO source_variant (
            variant_id, variant_kind, description, source_path, git_revision,
            capture_utc, working_tree_state, source_sha256, source_size_bytes,
            calculation_rows, declared_calculation_rows, declared_source_counts_json,
            observed_source_counts_json, source_metadata_json, readme_calculation_count, notes
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            item["variant_id"], item["working_tree_state"], item["description"], item["source_path"],
            item["git_revision"], capture_utc, item["working_tree_state"],
            item["sha256"], item["size_bytes"], len(source_data["calculations"]),
            metadata.get("total_calculations"), canonical_json(item.get("declared_source_counts", {})),
            canonical_json(dict(sorted(observed_source_counts.items()))),
            canonical_json(metadata), readme_count,
            "Separate observation; do not infer that this variant is canonical or scientifically accepted.",
        ),
    )


def insert_calculations(db: sqlite3.Connection, variant_id: str, records: dict[str, Any], exact_paths_by_calc: dict[str, set[tuple[str, str]]], reconstruction_by_calc: dict[str, dict[str, str]]) -> None:
    for calc_id, row in sorted(records.items()):
        params = row.get("params") or {}
        convergence = row.get("convergence") or {}
        energetics = row.get("energetics") or {}
        metadata = row.get("metadata") or {}
        file_registry = row.get("file_registry") or {}
        missing = set(row.get("file_registry", {}).get("missing_inputs") or [])
        db.execute(
            """INSERT INTO calculation_record VALUES (
                ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
            )""",
            (
                variant_id, calc_id, row.get("source"), row.get("directory"), row.get("pathway_label"),
                row.get("parent_calc_id"), metadata.get("n_atoms"), canonical_json(metadata.get("cell")) if "cell" in metadata else None,
                canonical_json(metadata), params.get("qe_version"), params.get("num_of_images"),
                params.get("string_method"), params.get("opt_scheme"), params.get("ci_scheme"),
                params.get("path_thr"), params.get("k_max"), params.get("k_min"),
                canonical_json(row.get("dft_params") or {}), bool_int(convergence.get("is_converged")),
                convergence.get("n_iterations_completed"), convergence.get("n_iterations_max"),
                convergence.get("final_max_error"), convergence.get("convergence_ratio"),
                convergence.get("stopped_reason"), bool_int(convergence.get("has_scf_warning")),
                energetics.get("E_forward_final"), energetics.get("E_reverse_final"),
                energetics.get("E_forward_initial"), energetics.get("E_reverse_initial"),
                len(row.get("images") or []), len(row.get("iterations") or []),
                canonical_json(sorted(missing)), canonical_json(file_registry),
                canonical_json(row.get("input_reconstruction") or {}), digest_json(row),
            ),
        )

        for field, value in sorted(file_registry.items()):
            for suffix, path in path_values(value):
                role = f"FILE_REGISTRY:{field}{suffix}"
                declared_missing, status = status_for_locator(role, path, missing, exact_paths_by_calc.get(calc_id, set()))
                db.execute(
                    "INSERT INTO input_locator (variant_id,calc_id,locator_role,locator_path,declared_missing,observed_status,note) VALUES (?,?,?,?,?,?,?)",
                    (variant_id, calc_id, role, path, declared_missing, status, "Availability is not inferred from a stored path; only the 15-row SHA bridge was rechecked."),
                )
        reconstruction = row.get("input_reconstruction") or {}
        for field in ("template_source", "endpoint_source", "reconstructed_file"):
            value = reconstruction.get(field)
            if value:
                status = "PLANNED_TARGET_NOT_VERIFIED" if field == "reconstructed_file" else "NOT_CHECKED"
                db.execute(
                    "INSERT INTO input_locator (variant_id,calc_id,locator_role,locator_path,declared_missing,observed_status,note) VALUES (?,?,?,?,?,?,?)",
                    (variant_id, calc_id, f"INPUT_RECONSTRUCTION:{field}", value, 0, status, "Path recorded in this JSON variant; no existence or historical-parity claim."),
                )
        actual = reconstruction_by_calc.get(calc_id)
        if variant_id == "WORKING_TRACKED" and actual and reconstruction.get("reconstructed"):
            db.execute(
                "INSERT INTO input_locator (variant_id,calc_id,locator_role,locator_path,declared_missing,observed_status,note) VALUES (?,?,?,?,?,?,?)",
                (variant_id, calc_id, "INPUT_RECONSTRUCTION:actual_scratch16_file", actual["rockfish_source_path"], 0, "RECONSTRUCTION_HASH_CAPTURED", "Present reconstruction artifact; status is RECONSTRUCTION, not exact historical parity."),
            )


def record_comparisons(db: sqlite3.Connection, sources: dict[str, dict[str, Any]]) -> None:
    pairs = [(VARIANT_ORDER[0], VARIANT_ORDER[1]), (VARIANT_ORDER[0], VARIANT_ORDER[2]), (VARIANT_ORDER[1], VARIANT_ORDER[2])]
    for left_id, right_id in pairs:
        left = sources[left_id]["records"]
        right = sources[right_id]["records"]
        for calc_id in sorted(set(left) | set(right)):
            a = left.get(calc_id)
            b = right.get(calc_id)
            differences = [("$record_presence", {"type": "ABSENT"}, {})] if a is None else []
            if a is not None and b is not None:
                differences = flattened_differences(a, b)
            if b is None:
                differences = [("$record_presence", {}, {"type": "ABSENT"})]
            a_sha = digest_json(a) if a is not None else None
            b_sha = digest_json(b) if b is not None else None
            db.execute(
                """INSERT INTO record_comparison (
                    baseline_variant_id,compared_variant_id,calc_id,records_equal,
                    baseline_record_sha256,compared_record_sha256,changed_fields_json
                ) VALUES (?,?,?,?,?,?,?)""",
                (left_id, right_id, calc_id, int(a_sha == b_sha), a_sha, b_sha, canonical_json([x[0] for x in differences])),
            )
            for field_path, before, after in differences:
                db.execute(
                    "INSERT INTO record_field_difference VALUES (?,?,?,?,?,?)",
                    (left_id, right_id, calc_id, field_path, canonical_json(before), canonical_json(after)),
                )

        left_meta = sources[left_id]["data"].get("metadata", {})
        right_meta = sources[right_id]["data"].get("metadata", {})
        for field_path, before, after in flattened_differences(left_meta, right_meta, "metadata"):
            db.execute(
                "INSERT INTO source_metadata_difference VALUES (?,?,?,?,?)",
                (left_id, right_id, field_path, canonical_json(before), canonical_json(after)),
            )


def build(args: argparse.Namespace) -> Path:
    source_manifest = read_json(SOURCE_MANIFEST)
    mb_source_commit = source_manifest["migrationbench_snapshot"]["commit"]
    sources = load_sources(args.source_dir, source_manifest)
    qe_rows = load_tsv(QE_BRIDGE_MANIFEST)
    qe_artifacts = validate_qe_bridge(qe_rows, sources, args.mb_root)
    claim_path = args.mb_root / "analysis/manuscript_claim_evidence_matrix_revision1_20261125/MIGRATIONBENCH_R1_CLAIM_EVIDENCE_MATRIX_20261125.tsv"
    with claim_path.open(newline="", encoding="utf-8") as handle:
        claim_rows = list(csv.DictReader(handle, delimiter="\t"))
    claim = next((row for row in claim_rows if row.get("matrix_id") == R1_QE_CLAIM_ID), None)
    if claim is None:
        raise ValueError(f"R1 claim matrix row not found: {R1_QE_CLAIM_ID}")
    if "81_atom_2D_421_Diffusion_traj/neb_1..5" not in claim.get("artifact_pointer", ""):
        raise ValueError("Table S5 claim row does not point to the five bridged 81-atom trajectories")
    recon_rows = load_tsv(RECONSTRUCTION_MANIFEST)
    recon_manifest = next((r for r in recon_rows if r["record_kind"] == "MANIFEST"), None)
    if recon_manifest is None:
        raise ValueError("reconstruction manifest row missing")
    reconstruction_by_calc = {
        r["calc_id"]: r for r in recon_rows if r["record_kind"] == "RECONSTRUCTED_INPUT"
    }
    if len(reconstruction_by_calc) != 5:
        raise ValueError(f"expected five reconstructed input records, got {len(reconstruction_by_calc)}")
    expected_recon_ids = {f"2layer/2D_421_neb_{i}" for i in range(1, 6)}
    if set(reconstruction_by_calc) != expected_recon_ids:
        raise ValueError("reconstructed input manifest does not cover neb_1..neb_5 exactly")

    exact_paths_by_calc: dict[str, set[tuple[str, str]]] = {}
    for artifact in qe_artifacts:
        name = Path(artifact["rockfish_source_path"]).name
        field = {"neb.out": "neb_out", "sb2te3.dat": "sb2te3_dat", "sb2te3.xyz": "sb2te3_xyz"}[name]
        exact_paths_by_calc.setdefault(artifact["calc_id"], set()).add((field, artifact["rockfish_source_path"]))

    out = args.output
    if out.exists():
        raise FileExistsError(f"refusing to overwrite existing snapshot: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(out)
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(SCHEMA.read_text(encoding="utf-8"))
    db.execute("PRAGMA user_version=1")

    readme_count = int(source_manifest["readme_claims"]["calculation_count"])
    for variant_id in VARIANT_ORDER:
        bundle = sources[variant_id]
        insert_source_variant(db, bundle["manifest"], bundle["data"], readme_count, source_manifest["capture_utc"])
        insert_calculations(db, variant_id, bundle["records"], exact_paths_by_calc, reconstruction_by_calc)

    record_comparisons(db, sources)
    for artifact in qe_artifacts:
        cursor = db.execute(
            """INSERT INTO r1_qe_artifact (
                calc_id,artifact_role,rockfish_source_path,rockfish_source_sha256,
                rockfish_source_size_bytes,migrationbench_relative_path,migrationbench_sha256,
                migrationbench_size_bytes,migrationbench_commit,observed_utc,identity_status,
                scientific_validation,note
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                artifact["calc_id"], artifact["artifact_role"], artifact["rockfish_source_path"],
                artifact["rockfish_source_sha256"], int(artifact["rockfish_source_size_bytes"]),
                artifact["migrationbench_relative_path"], artifact["migrationbench_sha256"],
                artifact["migrationbench_size_bytes"], mb_source_commit, artifact["observed_utc"],
                "EXACT_SHA256_MATCH", "NOT_ASSESSED", "Byte identity only; not a convergence or publication acceptance gate.",
            ),
        )
        artifact_id = cursor.lastrowid
        for variant_id in VARIANT_ORDER:
            db.execute(
                """INSERT INTO r1_qe_identity_bridge (
                    variant_id,calc_id,artifact_id,source_json_sha256,claim_id,
                    manuscript_target,artifact_pointer,registry_status,reproduction_status,
                    lineage_status,link_scope,identity_basis,scientific_validation
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    variant_id, artifact["calc_id"], artifact_id,
                    sources[variant_id]["manifest"]["sha256"], claim["matrix_id"],
                    claim["source_object_id"], claim["artifact_pointer"], claim["registry_status"],
                    claim["reproduction_status"], claim["lineage_status"],
                    "SOURCE_SET_TO_TABLE_ITEM", "SOURCE_PATH_AND_SHA256", "NOT_ASSESSED",
                ),
            )

    for calc_id, item in sorted(reconstruction_by_calc.items()):
        db.execute(
            """INSERT INTO reconstruction_artifact (
                calc_id,actual_scratch16_path,sha256,size_bytes,intended_data_target,
                manifest_path,manifest_sha256,status,exact_historical_parity,note
            ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                calc_id, item["rockfish_source_path"], item["sha256"], int(item["size_bytes"]),
                item["intended_data_target"], recon_manifest["rockfish_source_path"],
                recon_manifest["sha256"], "RECONSTRUCTION", 0,
                "README identifies Scratch16 copy as current source; intended /data target is not verified present. Not byte-equivalent to a known historical input.",
            ),
        )

    current = sources["WORKING_TRACKED"]["data"]
    actual_counts = Counter(row.get("source") for row in current["calculations"].values())
    db.execute(
        """INSERT INTO reconciliation_note VALUES (?,?,?,?,?)""",
        (
            "README_JSON_COUNT_GAP", "README versus JSON calculation counts", "UNRESOLVED",
            canonical_json({
                "readme_calculations": readme_count,
                "json_calculation_rows": len(current["calculations"]),
                "readme_2layer": source_manifest["readme_claims"]["source_counts"]["2layer"],
                "json_2layer": actual_counts.get("2layer", 0),
                "readme_missing_inputs": source_manifest["readme_claims"]["missing_inputs_count"],
                "json_rows_with_declared_missing_inputs": sum(bool((r.get("file_registry") or {}).get("missing_inputs")) for r in current["calculations"].values()),
                "json_missing_input_locator_counts": dict(Counter(
                    name for r in current["calculations"].values()
                    for name in ((r.get("file_registry") or {}).get("missing_inputs") or [])
                )),
            }),
            "README reports 48 calculations and 14 2layer records; each captured JSON variant has 45 rows and 11 2layer records. Its seven missing-input count matches seven JSON records with missing inputs, but the JSON additionally enumerates 18 missing file locators (six each for neb_in, pw_1_in, and pw_2_in). No missing rows are synthesized.",
        ),
    )
    db.execute(
        """INSERT INTO reconciliation_note VALUES (?,?,?,?,?)""",
        (
            "UPDATED_METADATA_TALLY_GAP", "Untracked updated JSON declared source tally", "UNRESOLVED",
            canonical_json({
                "calculation_rows": len(sources["UNTRACKED_UPDATED"]["records"]),
                "declared_source_counts": sources["UNTRACKED_UPDATED"]["manifest"].get("declared_source_counts", {}),
                "my_source_rows_observed": sum(1 for r in sources["UNTRACKED_UPDATED"]["records"].values() if r.get("source") == "my_source"),
            }),
            "Untracked JSON declares my_source:1 while containing no calculation row with that source; this discrepancy is retained, not normalized away.",
        ),
    )
    db.execute(
        """INSERT INTO reconciliation_note VALUES (?,?,?,?,?)""",
        (
            "SCIENTIFIC_STATUS_BOUNDARY", "Legacy QE results are diagnostic records", "DOCUMENTED",
            canonical_json({"converged_true": 0, "rows_with_scf_warning": 5, "five_81_atom_rows_status": "SCF_FAILED", "identity_bridges": 15}),
            "Exact source-file identity does not validate convergence, barriers, reconstructed inputs, or eligibility for a manuscript claim.",
        ),
    )

    db.commit()
    quick = db.execute("PRAGMA quick_check").fetchone()[0]
    fk = db.execute("PRAGMA foreign_key_check").fetchall()
    if quick != "ok" or fk:
        raise RuntimeError(f"snapshot integrity failed: quick_check={quick}, fk_violations={len(fk)}")
    db.close()

    manifest_path = out.with_suffix(".manifest.json")
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite existing snapshot manifest: {manifest_path}")
    check = sqlite3.connect(out)
    table_names = [
        "source_variant", "calculation_record", "record_comparison",
        "record_field_difference", "source_metadata_difference", "input_locator",
        "r1_qe_artifact", "r1_qe_identity_bridge", "reconstruction_artifact",
        "reconciliation_note",
    ]
    counts = {name: check.execute(f"SELECT count(*) FROM {name}").fetchone()[0] for name in table_names}
    fk_violations = len(check.execute("PRAGMA foreign_key_check").fetchall())
    check.close()
    manifest = {
        "schema_version": 1,
        "capture_utc": source_manifest["capture_utc"],
        "source_manifest": SOURCE_MANIFEST.name,
        "source_manifest_sha256": digest_bytes(SOURCE_MANIFEST.read_bytes()),
        "schema_sha256": digest_bytes(SCHEMA.read_bytes()),
        "builder_sha256": digest_bytes(Path(__file__).read_bytes()),
        "query_file_sha256": digest_bytes((HERE / "queries.sql").read_bytes()),
        "qe_hash_bridge_sha256": digest_bytes(QE_BRIDGE_MANIFEST.read_bytes()),
        "reconstruction_hashes_sha256": digest_bytes(RECONSTRUCTION_MANIFEST.read_bytes()),
        "snapshot_file": out.name,
        "snapshot_sha256": digest_bytes(out.read_bytes()),
        "snapshot_size_bytes": out.stat().st_size,
        "quick_check": "ok",
        "foreign_key_violations": fk_violations,
        "row_counts": counts,
        "source_variants": [
            {"variant_id": vid, "sha256": sources[vid]["manifest"]["sha256"], "rows": len(sources[vid]["records"])}
            for vid in VARIANT_ORDER
        ],
        "identity_bridge": {
            "rockfish_source_artifact_rows": len(qe_artifacts),
            "variant_bridge_rows": len(qe_artifacts) * len(VARIANT_ORDER),
            "scientific_validation": "NOT_ASSESSED",
        },
        "payload_boundary": "Metadata and per-calculation summaries only; no source JSON, QE output, geometry, image arrays, or iteration arrays copied into Git.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="Directory containing the three source JSON variants named in SOURCE_CAPTURE_MANIFEST.json")
    parser.add_argument("--mb-root", type=Path, required=True, help="MigrationBench checkout at the commit recorded in the capture manifest")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="New SQLite output path; existing files are never overwritten")
    args = parser.parse_args()
    out = build(args)
    db = sqlite3.connect(out)
    print(f"snapshot={out}")
    print(f"quick_check={db.execute('PRAGMA quick_check').fetchone()[0]}")
    print(f"foreign_key_violations={len(db.execute('PRAGMA foreign_key_check').fetchall())}")
    for table in ("source_variant", "calculation_record", "record_comparison", "record_field_difference", "input_locator", "r1_qe_artifact", "r1_qe_identity_bridge", "reconstruction_artifact"):
        print(f"{table}_rows={db.execute(f'SELECT count(*) FROM {table}').fetchone()[0]}")
    db.close()


if __name__ == "__main__":
    main()
