#!/usr/bin/env python3
"""Build an immutable, source-pinned SQLite index for the compact Task3 R01 release."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE_ROOT = HERE / "sources"
DB_PATH = HERE / "task3_r01_evidence.sqlite"
CAMPAIGN_ID = "neb_fixed_vs_self_matrix_20261019"
CAMPAIGN_REMOTE_ROOT = "/scratch16/pclancy3/yi/neb_fixed_vs_self_matrix_20261019"
SCRATCH16_USER_ROOT = "/scratch16/pclancy3/yi"
REPO_SOURCE_PREFIX = "/Users/alina/Documents/ChatGPT/Wiley-MigrationBench/"

PINNED_SOURCES = {
    "result_matrix": (
        "derived_r01/TIER1_RESULT_MATRIX.tsv",
        "derived_r01/TIER1_RESULT_MATRIX.tsv",
        "9c5fcfa7fe6e57bf5c1a37cee57d3f86e2f635d21ad60a834536a9a571711ca2",
        "R01 result matrix: exact SHA verified with Rockfish and matches the release manifest.",
    ),
    "image_profiles": (
        "derived_r01/TIER1_IMAGE_PROFILES.tsv",
        "derived_r01/TIER1_IMAGE_PROFILES.tsv",
        "431afb77043fee4104ed691c0de0a46eb8645fa3d21458f167fb4f2ed4bb5a4c",
        "R01 image-profile table: exact SHA verified with Rockfish and matches figure manifests.",
    ),
    "release_manifest": (
        "RELEASE_MANIFEST_r01.json",
        "RELEASE_MANIFEST_r01.json",
        "457cb4c092fe060785b128418010f2cf38dd090b94c5985c7e756706ac511d91",
        "Current R01 release manifest: exact SHA verified with Rockfish.",
    ),
    "release_qa": (
        "RELEASE_QA_REPORT_r01.json",
        "RELEASE_QA_REPORT_r01.json",
        "114f4f6e6fa47b30f9d091bac408154551ae85abe43c157fced0b4a26c22b740",
        "Current R01 release QA report: exact SHA verified with Rockfish.",
    ),
    "tier1_validation_report": (
        "derived_r01/TIER1_VALIDATION_REPORT.json",
        "derived_r01/TIER1_VALIDATION_REPORT.json",
        "ff21a10b2d08ec888111650f28b408cb8c66478f7e47f52c79eb5339c26e45d3",
        "Current Rockfish validation report: exact SHA verified; the local manifest-matching variant is preserved separately with its code-path difference.",
    ),
    "figure_manifest": (
        "figures/FIGURE_MANIFEST_r01.json",
        "figures/FIGURE_MANIFEST_r01.json",
        "09713f7fb61b410ae28ed618d920fdef9413ae6d899558c740b2d7bf118347b2",
        "Aggregate R01 figure manifest: exact SHA verified with Rockfish.",
    ),
    "figure_barrier_manifest": (
        "figures/FIGURE_A1_BARRIER_MATRIX_r01.manifest.json",
        "figures/FIGURE_A1_BARRIER_MATRIX_r01.manifest.json",
        "fc729d1f919b66e5d47b492c2ffff445175f6999a4aeccefec3723b33d93dd2a",
        "R01 barrier-matrix figure manifest: exact SHA verified with Rockfish.",
    ),
    "figure_profiles_manifest": (
        "figures/FIGURE_A1_OPERATOR_PROFILES_r01.manifest.json",
        "figures/FIGURE_A1_OPERATOR_PROFILES_r01.manifest.json",
        "03e55f63c24dfd552baf9d8770142103e1eee4569f702019ea644b7f09bcf198",
        "R01 operator-profile figure manifest: exact SHA verified with Rockfish.",
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def clean(value):
    if value is None or value.strip() in ("", "NA", "NULL"):
        return None
    return value.strip()


def as_int(value):
    value = clean(value)
    return int(value) if value is not None else None


def as_float(value):
    value = clean(value)
    return float(value) if value is not None else None


def split_hashes(value):
    value = clean(value)
    if value is None:
        return []
    return [part.strip().lower() for part in value.split(";") if part.strip()]


def normalize_path(value):
    value = clean(value)
    if value is None:
        return None, None
    if value.startswith(CAMPAIGN_REMOTE_ROOT + "/"):
        return "task3_archive", value[len(CAMPAIGN_REMOTE_ROOT) + 1 :]
    if value == CAMPAIGN_REMOTE_ROOT:
        return "task3_archive", "."
    if value.startswith(SCRATCH16_USER_ROOT + "/"):
        return "scratch16_owner", value[len(SCRATCH16_USER_ROOT) + 1 :]
    if value.startswith(REPO_SOURCE_PREFIX):
        return "legacy_local_source", value[len(REPO_SOURCE_PREFIX) :]
    if not value.startswith("/"):
        return "task3_archive", value
    return None, None


def operator_group(row):
    if row["observable"] == "FIXED_PATH_SINGLE_POINT":
        return "FIXED"
    if row["initialization_method"] == "MIC_LINEAR":
        return "MIC"
    return "SELF"


def read_tsv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def load_pins():
    result = {}
    release_manifest_path = SOURCE_ROOT / "RELEASE_MANIFEST_r01.json"
    release_manifest = json.loads(release_manifest_path.read_text())
    declared_by_suffix = {}
    for artifact in release_manifest["artifacts"]:
        declared_by_suffix[artifact["path"].replace("\\", "/").split("/")[-1]] = artifact["sha256"]

    for source_id, (relative, archive_relative, expected_sha, note) in PINNED_SOURCES.items():
        path = SOURCE_ROOT / relative
        if not path.is_file():
            raise FileNotFoundError("required source missing: {}".format(path))
        local_sha = sha256_file(path)
        if local_sha != expected_sha:
            raise ValueError("source hash mismatch for {}: {} != {}".format(source_id, local_sha, expected_sha))
        declared = declared_by_suffix.get(path.name)
        if source_id in ("result_matrix", "image_profiles") and declared != expected_sha:
            raise ValueError("release manifest does not pin {} to the verified source SHA".format(source_id))
        result[source_id] = {
            "path": path,
            "relative": relative,
            "archive_relative": archive_relative,
            "sha256": local_sha,
            "manifest_declared_sha256": declared,
            "manifest_hash_match": (int(declared == local_sha) if declared is not None else None),
            "note": note,
        }
    return result, release_manifest


def create_snapshot():
    if DB_PATH.exists():
        raise FileExistsError("refusing to overwrite immutable snapshot: {}".format(DB_PATH))
    pins, release_manifest = load_pins()
    qa = json.loads((SOURCE_ROOT / "RELEASE_QA_REPORT_r01.json").read_text())
    validation = json.loads((SOURCE_ROOT / "derived_r01/TIER1_VALIDATION_REPORT.json").read_text())
    local_validation_path = SOURCE_ROOT / "derived_r01/TIER1_VALIDATION_REPORT_local_manifest_variant.json"
    local_validation_sha = sha256_file(local_validation_path)
    local_validation = json.loads(local_validation_path.read_text())
    release_validation_entry = next(
        artifact for artifact in release_manifest["artifacts"]
        if artifact["path"].replace("\\", "/").endswith("/derived_r01/TIER1_VALIDATION_REPORT.json")
    )
    if local_validation_sha != release_validation_entry["sha256"]:
        raise ValueError("local validation report variant does not match the release-manifest SHA")
    normalized_remote_validation = json.loads(json.dumps(validation))
    normalized_remote_validation.setdefault("code", {})["path"] = local_validation.get("code", {}).get("path")
    if normalized_remote_validation != local_validation:
        raise ValueError("local and Rockfish validation reports differ beyond the code.path field")
    figure_index = json.loads((SOURCE_ROOT / "figures/FIGURE_MANIFEST_r01.json").read_text())
    figure_manifests = [
        json.loads((SOURCE_ROOT / "figures/FIGURE_A1_BARRIER_MATRIX_r01.manifest.json").read_text()),
        json.loads((SOURCE_ROOT / "figures/FIGURE_A1_OPERATOR_PROFILES_r01.manifest.json").read_text()),
    ]
    if not qa.get("pass") or not all(qa.get("derived_hash_checks", {}).values()):
        raise ValueError("R01 release QA does not report a passing derived-data gate")
    if (qa.get("raw_counts", {}).get("derived_profiles") != 171
            or not qa.get("gates", {}).get("derived_matrix_171")
            or not qa.get("gates", {}).get("derived_profiles_171")):
        raise ValueError("R01 release QA does not pin the expected 171-row matrix/profile file count")
    if validation.get("all_derived_rows") != 171:
        raise ValueError("R01 validation report does not describe all 171 derived rows")

    matrix = read_tsv(pins["result_matrix"]["path"])
    profiles = read_tsv(pins["image_profiles"]["path"])
    if len(matrix) != 171:
        raise ValueError("result matrix row count is {}, expected 171".format(len(matrix)))
    record_ids = [row["record_id"] for row in matrix]
    if len(set(record_ids)) != len(record_ids):
        raise ValueError("duplicate result record_id")
    row_by_id = {row["record_id"]: row for row in matrix}
    profile_counts = Counter(row["record_id"] for row in profiles)
    if len(profiles) != 1590:
        raise ValueError("profile row count is {}, expected 1590 from exact source".format(len(profiles)))
    if any(row_id not in row_by_id for row_id in profile_counts):
        raise ValueError("profile table contains a record_id absent from result matrix")
    if set(profile_counts.values()) != {10}:
        raise ValueError("present profile records do not all contain ten images")
    missing_profile_ids = set(row_by_id) - set(profile_counts)
    if len(missing_profile_ids) != 12 or any(row_by_id[key]["scientific_status"] != "FAILURE_MODE" for key in missing_profile_ids):
        raise ValueError("the 12 profile-table gaps are not exactly explicit failure rows")
    for profile in profiles:
        result = row_by_id[profile["record_id"]]
        for field in ("path_id", "model_id", "observable", "initialization_method"):
            if profile[field] != result[field]:
                raise ValueError("profile/result key mismatch: {} {}".format(profile["record_id"], field))

    aggregate_by_id = {item["figure_id"]: item for item in figure_index["figures"]}
    if set(aggregate_by_id) != {item["figure_id"] for item in figure_manifests}:
        raise ValueError("aggregate and specific figure manifests name different figure IDs")
    for manifest in figure_manifests:
        if manifest["figure_id"] not in aggregate_by_id:
            raise ValueError("figure manifest missing from aggregate")
        if manifest["inputs"]["matrix"]["sha256"] != pins["result_matrix"]["sha256"]:
            raise ValueError("figure manifest matrix hash does not match current verified matrix")
        if manifest["inputs"]["profiles"]["sha256"] != pins["image_profiles"]["sha256"]:
            raise ValueError("figure manifest profile hash does not match current verified profiles")

    source_sizes = {key: item["path"].stat().st_size for key, item in pins.items()}
    parent_dir = DB_PATH.parent
    fd, temp_name = tempfile.mkstemp(prefix=".task3_r01_build_", suffix=".sqlite", dir=str(parent_dir))
    os.close(fd)
    temp_path = Path(temp_name)
    os.chmod(str(temp_path), 0o600)
    try:
        connection = sqlite3.connect(str(temp_path))
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.execute("PRAGMA synchronous=FULL")
        connection.executescript((HERE / "schema.sql").read_text())

        metadata = {
            "campaign_id": CAMPAIGN_ID,
            "campaign_version": "r01",
            "release_git_commit": release_manifest.get("git_commit", "NOT_RECORDED"),
            "sqlite_bridge_schema_version": "1",
            "source_matrix_rows": str(len(matrix)),
            "source_profile_rows": str(len(profiles)),
            "source_profile_record_ids": str(len(profile_counts)),
            "source_profile_rows_absent_for_results": str(len(missing_profile_ids)),
            "release_status": release_manifest.get("release_status", "NOT_RECORDED"),
            "scientific_boundary": "FIXED, SELF/IDPP, and SELF/MIC_LINEAR remain separate; every row retains COMPLETED_BUT_SCF_WARNING DFT reference status and provisional figure status.",
            "snapshot_scope": "one Task3 R01 campaign subset; not the complete MigrationBench model-by-task matrix",
        }
        connection.executemany("INSERT INTO snapshot_metadata VALUES (?,?)", metadata.items())
        roots = [
            ("task3_archive", "ROCKFISH_SCRATCH16_CAMPAIGN", CAMPAIGN_REMOTE_ROOT,
             "Paths below this root are stored relative to the R01 campaign directory."),
            ("scratch16_owner", "ROCKFISH_SCRATCH16_PERSONAL", SCRATCH16_USER_ROOT,
             "Checkpoint paths outside the campaign use paths relative to the user's authorized Scratch16 root."),
            ("migrationbench_repo", "GIT_REPOSITORY", "<MigrationBench repository root>",
             "Historical repository paths are relative to the source Git checkout; no host-specific home path is required."),
            ("legacy_local_source", "LOCAL_NONCANONICAL_REVIEW_COPY", "<local MigrationBench source-copy root>",
             "A compact historical source file from the old local review copy; path is stored relative to that copy, not treated as canonical Git main."),
        ]
        connection.executemany("INSERT INTO path_root VALUES (?,?,?,?)", roots)

        source_roles = {
            "result_matrix": "R01_RESULT_MATRIX",
            "image_profiles": "R01_IMAGE_PROFILES",
            "release_manifest": "R01_RELEASE_MANIFEST",
            "release_qa": "R01_RELEASE_QA_REPORT",
            "tier1_validation_report": "R01_VALIDATION_REPORT_CURRENT_ROCKFISH_COPY",
            "figure_manifest": "R01_AGGREGATE_FIGURE_MANIFEST",
            "figure_barrier_manifest": "R01_BARRIER_FIGURE_MANIFEST",
            "figure_profiles_manifest": "R01_OPERATOR_PROFILE_FIGURE_MANIFEST",
        }
        for source_id, item in pins.items():
            role = source_roles[source_id]
            connection.execute(
                """INSERT INTO source_file (
                    source_id,source_role,package_relative_path,archive_root_id,archive_relative_path,
                    byte_size,sha256,rockfish_sha256,release_manifest_declared_sha256,
                    release_manifest_hash_match,rockfish_hash_verified,verification_scope
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (source_id, role, "sources/" + item["relative"], "task3_archive", item["archive_relative"],
                 source_sizes[source_id], item["sha256"], item["sha256"],
                 item["manifest_declared_sha256"], item["manifest_hash_match"], 1, item["note"]),
            )
        connection.execute(
            """INSERT INTO source_file (
                source_id,source_role,package_relative_path,archive_root_id,archive_relative_path,
                byte_size,sha256,rockfish_sha256,release_manifest_declared_sha256,
                release_manifest_hash_match,rockfish_hash_verified,verification_scope
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            ("validation_report_local_manifest_variant", "R01_VALIDATION_REPORT_LOCAL_MANIFEST_VARIANT",
             "sources/derived_r01/TIER1_VALIDATION_REPORT_local_manifest_variant.json",
             "legacy_local_source",
             "analysis/task3_endpoint_only_neb/neb_fixed_vs_self_matrix_20261019/derived_r01/TIER1_VALIDATION_REPORT.json",
             local_validation_path.stat().st_size, local_validation_sha, None,
             release_validation_entry["sha256"], 1, 0,
             "Local noncanonical review-copy SHA matches release manifest; JSON comparison with current Rockfish report differs only at /code/path."),
        )

        models = {}
        for row in matrix:
            model_id = row["model_id"]
            model_sha = clean(row["model_sha256"])
            model_path_root, model_path_relative = normalize_path(row["model_path"])
            value = (clean(row["model_family"]), clean(row["model_label"]), model_path_root,
                     model_path_relative, model_sha, clean(row["model_head"]),
                     clean(row["training_seed"]), clean(row["seed_semantics"]))
            if model_id in models and models[model_id] != value:
                raise ValueError("model identity changes within matrix rows: {}".format(model_id))
            models[model_id] = value
        connection.executemany(
            """INSERT INTO model_checkpoint (
                model_id,model_family,model_label,model_path_root_id,model_path_relative,
                checkpoint_sha256,model_head,training_seed,seed_semantics,checkpoint_hash_status
            ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            [(model_id,) + values + ("DECLARED_IN_R01_MATRIX_NOT_REHASHED_BY_BRIDGE",)
             for model_id, values in models.items()],
        )

        result_sql = """INSERT INTO result_record (
            record_id,source_row_number,source_record_sha256,attempt_key,model_id,scope_tier,system_id,
            system_family,atom_count,path_id,path_class,image_count,observable,initialization_method,
            operator_group,initialization_source,endpoint_policy,leakage_gate,dft_reference_id,
            dft_reference_status,endpoint_hashes_raw,path_geometry_sha256,cell_sha256,pbc,
            source_template_root_id,source_template_relative,input_hashes_raw,optimizer_converged,
            target_model_convergence,final_max_internal_neb_force_eV_A,final_max_neb_residual_eV_A,
            forward_barrier_eV,reverse_barrier_eV,barrier_proxy_eV,profile_root_id,profile_relative_path,
            profile_table_coverage,convergence_trace_root_id,convergence_trace_relative_path,
            trajectory_sha256,provenance_status,scientific_status,publication_status,failure_class,
            declared_figure_refs,declared_claim_refs,raw_row_json
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"""
        attempt_sql = """INSERT INTO evaluation_attempt (
            attempt_key,source_record_id,campaign_id,job_id,attempt_uuid,attempt_locator,
            attempt_locator_status,run_root_relative,runner_sha256,environment_manifest_relative,
            retry_parent,raw_row_json
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)"""
        input_hash_rows = []
        endpoint_hash_rows = []
        pointer_rows = []
        claim_rows = set()
        result_claim_rows = []
        status_counts = Counter()
        for source_row_number, row in enumerate(matrix, start=2):
            record_id = row["record_id"]
            run_root_id, run_root_relative = normalize_path(row["run_root"])
            attempt_locator = (run_root_relative.rstrip("/").split("/")[-1]
                              if run_root_relative else None)
            if (not clean(row["job_id"]) or not attempt_locator
                    or attempt_locator != "attempt_" + clean(row["job_id"])):
                raise ValueError("job ID and run-root attempt locator do not match on {}".format(record_id))
            environment_root, environment_relative = normalize_path(row["environment_manifest"])
            attempt_status = "SOURCE_ROW_JOB_ID_AND_PATH_SUFFIX_MATCH_UUID_AND_SLURM_PRODUCER_NOT_REVERIFIED"
            connection.execute(attempt_sql, (
                record_id, record_id, row["campaign_id"], clean(row["job_id"]), None,
                attempt_locator, attempt_status, run_root_relative, clean(row["runner_sha256"]),
                environment_relative, clean(row["retry_parent"]), canonical_json(row),
            ))

            source_root, source_relative = normalize_path(row["source_template"])
            profile_root, profile_relative = normalize_path(row["profile_artifact"])
            trace_root, trace_relative = normalize_path(row["convergence_trace_artifact"])
            operator = operator_group(row)
            profile_coverage = ("ROWS_PRESENT_IN_COMPACT_PROFILE_TABLE" if record_id in profile_counts
                                else "NO_ROWS_FOR_RESULT_IN_COMPACT_PROFILE_TABLE_FILE_EXISTENCE_NOT_CHECKED")
            record_hash = hashlib.sha256(canonical_json(row).encode("utf-8")).hexdigest()
            connection.execute(result_sql, (
                record_id, source_row_number, record_hash, record_id, row["model_id"], row["scope_tier"],
                clean(row["system_id"]), clean(row["system_family"]), as_int(row["atoms"]), row["path_id"],
                clean(row["path_class"]), as_int(row["image_count"]), row["observable"],
                row["initialization_method"], operator, clean(row["initialization_source"]),
                clean(row["endpoint_policy"]), clean(row["leakage_gate"]), clean(row["dft_reference_id"]),
                clean(row["dft_reference_status"]), clean(row["endpoint_hash"]),
                clean(row["path_geometry_sha256"]), clean(row["cell_hash"]), clean(row["pbc"]),
                source_root, source_relative, clean(row["input_sha256"]),
                clean(row["optimizer_converged_under_optimization_potential"]),
                clean(row["target_model_convergence"]), as_float(row["final_max_internal_neb_force_eV_A"]),
                as_float(row["final_max_neb_residual_eV_A"]), as_float(row["forward_barrier_eV"]),
                as_float(row["reverse_barrier_eV"]), as_float(row["barrier_proxy_eV"]), profile_root,
                profile_relative, profile_coverage, trace_root, trace_relative,
                clean(row["trajectory_sha256"]), row["provenance_status"], row["scientific_status"],
                row["publication_status"], clean(row["failure_class"]), clean(row["figure_refs"]),
                clean(row["claim_refs"]), canonical_json(row),
            ))
            status_counts[(operator, row["scientific_status"], row["publication_status"])] += 1

            input_hashes = split_hashes(row["input_sha256"])
            for ordinal, digest in enumerate(input_hashes, start=1):
                if not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError("invalid input SHA on {}".format(record_id))
                input_hash_rows.append((record_id, ordinal, digest, "DECLARED_IN_R01_MATRIX_NOT_REHASHED_BY_BRIDGE"))
            for ordinal, digest in enumerate(split_hashes(row["endpoint_hash"]), start=1):
                if not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError("invalid endpoint SHA on {}".format(record_id))
                endpoint_hash_rows.append((record_id, ordinal, digest, "DECLARED_IN_R01_MATRIX_NOT_REHASHED_BY_BRIDGE"))

            model_path_root, model_path_relative = normalize_path(row["model_path"])
            pointer_specs = [
                ("MODEL_CHECKPOINT", model_path_root, model_path_relative, clean(row["model_sha256"]),
                 "DECLARED_PATH_AND_HASH_NOT_REHASHED_OR_COPIED"),
                ("INPUT_TEMPLATE", source_root, source_relative, None,
                 "DECLARED_SOURCE_TEMPLATE_PATH; input SHA values are stored separately"),
                ("PROFILE_OUTPUT", profile_root, profile_relative, None,
                 profile_coverage),
                ("CONVERGENCE_TRACE", trace_root, trace_relative, None,
                 "PATH_POINTER_ONLY; convergence trace bytes and hash are not imported"),
                ("ENVIRONMENT_MANIFEST", environment_root, environment_relative, None,
                 "DECLARED_PATH_ONLY; environment manifest bytes are not imported"),
            ]
            for role, root_id, relative_path, digest, note in pointer_specs:
                if role == "CONVERGENCE_TRACE" and relative_path is None:
                    note = "No convergence-trace artifact path is declared in this result row."
                if root_id is None and relative_path is None and digest is None:
                    pointer_status = "NOT_RECORDED_IN_SOURCE_ROW"
                elif root_id is None or relative_path is None:
                    pointer_status = "UNMAPPED_ABSOLUTE_PATH_PRESERVED_IN_RAW_SOURCE_ROW"
                else:
                    pointer_status = "PORTABLE_ARCHIVE_RELATIVE_POINTER"
                pointer_rows.append((record_id, role, root_id, relative_path, digest,
                                     pointer_status, note))

            claim_value = clean(row["claim_refs"])
            if claim_value:
                for claim_id in claim_value.split(";"):
                    claim_id = claim_id.strip()
                    if claim_id:
                        claim_rows.add(claim_id)
                        result_claim_rows.append((record_id, claim_id,
                                                  "SOURCE_ROW_REFERENCE_ONLY_CLAIM_TEXT_NOT_IMPORTED",
                                                  "TIER1_RESULT_MATRIX.tsv:claim_refs"))

        connection.executemany("INSERT INTO result_input_hash VALUES (?,?,?,?)", input_hash_rows)
        connection.executemany("INSERT INTO result_endpoint_hash VALUES (?,?,?,?)", endpoint_hash_rows)
        connection.executemany(
            """INSERT INTO artifact_pointer (
                record_id,artifact_role,archive_root_id,archive_relative_path,declared_sha256,
                path_status,note
            ) VALUES (?,?,?,?,?,?,?)""", pointer_rows)
        connection.executemany("INSERT INTO claim_reference VALUES (?,?,?)",
                               [(claim, "NOT_IMPORTED_BY_AUTHORIZED_SOURCE_SCOPE",
                                 "Retained verbatim from the TIER1 result row; text and cross-document claim mapping are not imported.")
                                for claim in sorted(claim_rows)])
        connection.executemany("INSERT INTO result_claim_link VALUES (?,?,?,?)", result_claim_rows)

        profiles_by_id = defaultdict(list)
        for profile in profiles:
            profiles_by_id[profile["record_id"]].append(profile)
            root_id, relative = normalize_path(profile["profile_source"])
            connection.execute("INSERT INTO image_profile VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                profile["record_id"], as_int(profile["image_index"]), profile["path_id"],
                clean(profile["path_class"]), profile["model_id"], profile["observable"],
                profile["initialization_method"], as_float(profile["energy_eV"]),
                as_float(profile["relative_energy_eV"]), as_float(profile["fmax_eV_A"]),
                as_float(profile["true_force_fmax_eV_A"]), as_float(profile["neb_force_fmax_eV_A"]),
                as_float(profile["neb_residual_eV_A"]), clean(profile["is_endpoint"]),
                root_id, relative, canonical_json(profile),
            ))

        figure_source_ids = {
            "A1_TIER1_BARRIER_MATRIX_r01": "figure_barrier_manifest",
            "A1_TIER1_OPERATOR_PROFILES_r01": "figure_profiles_manifest",
        }
        matrix_source_id = "result_matrix"
        profile_source_id = "image_profiles"
        for manifest in figure_manifests:
            figure_id = manifest["figure_id"]
            source_id = figure_source_ids[figure_id]
            connection.execute("INSERT INTO figure_manifest VALUES (?,?,?,?,?,?,?,?)", (
                figure_id, figure_id, source_id, manifest["status"], manifest["claim_boundary"],
                manifest.get("grammar"), as_int(str(manifest.get("model_count"))) if manifest.get("model_count") is not None else None,
                canonical_json(manifest),
            ))
            model_order = manifest.get("model_order")
            if model_order:
                connection.executemany("INSERT INTO figure_manifest_dimension VALUES (?,?,?,?)",
                                       [(figure_id, "MODEL", model, index)
                                        for index, model in enumerate(model_order)])
            for dimension_type, values in (("PATH", manifest.get("paths", [])),
                                           ("OBSERVABLE", manifest.get("observables", []))):
                connection.executemany("INSERT INTO figure_manifest_dimension VALUES (?,?,?,NULL)",
                                       [(figure_id, dimension_type, value) for value in values])
            connection.execute("INSERT INTO figure_input VALUES (?,?,?,?)",
                               (figure_id, matrix_source_id, "matrix", manifest["inputs"]["matrix"]["sha256"]))
            connection.execute("INSERT INTO figure_input VALUES (?,?,?,?)",
                               (figure_id, profile_source_id, "profiles", manifest["inputs"]["profiles"]["sha256"]))
            outputs = manifest.get("outputs", {})
            output_hashes = manifest.get("output_sha256", {})
            for role, path in outputs.items():
                output_root, output_relative = normalize_path(path)
                connection.execute("INSERT INTO figure_output VALUES (?,?,?,?,?,?,?)", (
                    figure_id, role, output_root or "task3_archive", output_relative or path,
                    output_hashes[role], 0, "DECLARED_IN_FIGURE_MANIFEST_NOT_REHASHED_OR_COPIED",
                ))

        model_set = set(models)
        for manifest in figure_manifests:
            figure_id = manifest["figure_id"]
            declared_models = set(manifest.get("model_order", []))
            model_scope_matches = (model_set <= declared_models if declared_models
                                   else manifest.get("model_count") == len(model_set))
            for row in matrix:
                if not model_scope_matches:
                    continue
                if row["path_id"] not in manifest.get("paths", []):
                    continue
                if row["observable"] not in manifest.get("observables", []):
                    continue
                basis = ("Manifest dimensions match the model/path/observable source scope; the manifest does not distinguish IDPP from MIC_LINEAR or declare an exact result-to-cell key."
                         if row["observable"] == "SELF_RELAXED_ENDPOINT_ONLY_NEB"
                         else "Manifest model/path/observable scope includes this source record; exact figure-cell ID is not declared.")
                connection.execute("INSERT INTO result_figure_scope_link VALUES (?,?,?,?,?)", (
                    row["record_id"], figure_id, "MANIFEST_SCOPE_MATCH_NOT_CELL_BINDING", basis, None,
                ))

        # The release manifest is retained as a compact file. This table indexes its
        # declared paths without touching any referenced run, model, or trace payload.
        release_source = pins["release_manifest"]
        for artifact in release_manifest.get("artifacts", []):
            original = artifact["path"]
            root_id, relative = normalize_path(original)
            if root_id is None and original.startswith(REPO_SOURCE_PREFIX):
                root_id, relative = "migrationbench_repo", original[len(REPO_SOURCE_PREFIX):]
            path_status = "PORTABLE_ARCHIVE_RELATIVE_POINTER" if root_id and relative is not None else "EXTERNAL_OR_UNMAPPED_PATH_RETAINED"
            connection.execute("INSERT INTO release_artifact VALUES (NULL,?,?,?,?,?,?,?,?)", (
                "release_manifest", root_id, relative, original, int(bool(artifact.get("exists"))),
                clean(artifact.get("sha256")), path_status, canonical_json(artifact),
            ))

        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        fk_violations = list(connection.execute("PRAGMA foreign_key_check"))
        if integrity != "ok" or fk_violations:
            raise ValueError("SQLite integrity failure: {} / {}".format(integrity, fk_violations[:3]))
        counts = {name: connection.execute("SELECT count(*) FROM {}".format(name)).fetchone()[0]
                  for name in ("result_record", "evaluation_attempt", "image_profile", "model_checkpoint",
                               "result_input_hash", "result_endpoint_hash", "result_figure_scope_link",
                               "result_claim_link", "artifact_pointer", "release_artifact", "source_file")}
        if counts["result_record"] != 171 or counts["evaluation_attempt"] != 171 or counts["image_profile"] != 1590:
            raise ValueError("unexpected imported row counts: {}".format(counts))
        if len(fk_violations) != 0:
            raise ValueError("foreign-key violations found")
        connection.commit()
        connection.close()
        os.chmod(str(temp_path), 0o600)
        # The final path is created only after all validation has passed.
        if DB_PATH.exists():
            raise FileExistsError("refusing to overwrite immutable snapshot: {}".format(DB_PATH))
        temp_path.rename(DB_PATH)
        os.chmod(str(DB_PATH), 0o600)
        repository_root = HERE.parents[1]
        built_from_commit = subprocess.check_output(
            ["git", "-C", str(repository_root), "rev-parse", "HEAD"], text=True
        ).strip()
        manifest = {
            "snapshot_id": "task3_tier1_r01_sql_bridge_20261201_v1",
            "campaign_id": CAMPAIGN_ID,
            "campaign_version": "r01",
            "source_release_git_commit": release_manifest.get("git_commit"),
            "built_from_migrationbench_commit": built_from_commit,
            "database": DB_PATH.name,
            "database_sha256": sha256_file(DB_PATH),
            "database_bytes": DB_PATH.stat().st_size,
            "database_mode": "0600",
            "sqlite_user_version": 1,
            "sqlite_integrity_check": "ok",
            "foreign_key_violations": 0,
            "row_counts": counts,
            "source_counts": {
                "result_rows": len(matrix),
                "profile_rows": len(profiles),
                "profile_record_ids": len(profile_counts),
                "result_rows_without_profile_rows": len(missing_profile_ids),
            },
            "status_counts": [
                {"operator_group": operator, "scientific_status": scientific,
                 "publication_status": publication, "row_count": count}
                for (operator, scientific, publication), count in sorted(status_counts.items())
            ],
            "source_files": {
                key: {"package_path": item["relative"], "archive_root_id": "task3_archive",
                      "archive_relative_path": item["archive_relative"], "bytes": source_sizes[key],
                      "sha256": item["sha256"], "rockfish_sha256_verified": True,
                      "release_manifest_declared_sha256": item["manifest_declared_sha256"],
                      "release_manifest_hash_match": item["manifest_hash_match"]}
                for key, item in pins.items()
            },
            "local_manifest_variant": {
                "package_path": "sources/derived_r01/TIER1_VALIDATION_REPORT_local_manifest_variant.json",
                "archive_root_id": "legacy_local_source",
                "archive_relative_path": "analysis/task3_endpoint_only_neb/neb_fixed_vs_self_matrix_20261019/derived_r01/TIER1_VALIDATION_REPORT.json",
                "sha256": local_validation_sha,
                "release_manifest_declared_sha256": release_validation_entry["sha256"],
                "sha256_matches_release_manifest": True,
                "rockfish_sha256_verified": False,
                "comparison_to_rockfish_copy": "JSON fields are identical except /code/path",
                "rockfish_code_path": validation.get("code", {}).get("path"),
                "local_code_path": local_validation.get("code", {}).get("path"),
            },
            "explicit_boundaries": [
                "one campaign subset, not a full MigrationBench model-by-task matrix",
                "fixed path, endpoint-only self-relaxed IDPP, and endpoint-only self-relaxed MIC_LINEAR are separate operators",
                "all result rows retain DFT reference status COMPLETED_BUT_SCF_WARNING",
                "attempt UUIDs, figure cell IDs, and claim text are not synthesized",
                "profile table contains 1590 rows for 159 result IDs; 12 failure rows have no profile rows in this compact table",
                "no raw runs, weights, convergence traces, or figure output payloads were copied or hashed by this bridge",
            ],
            "release_manifest_discrepancy": {
                "source": "derived_r01/TIER1_VALIDATION_REPORT.json",
                "current_rockfish_sha256": pins["tier1_validation_report"]["sha256"],
                "release_manifest_declared_sha256": pins["tier1_validation_report"]["manifest_declared_sha256"],
                "local_variant_sha256": local_validation_sha,
                "local_variant_matches_release_manifest": True,
                "json_diff_fields": ["/code/path"],
                "status": "PATH_ONLY_VARIANT_PRESERVED_BOTH_PATHS_AND_HASHES",
            },
        }
        (HERE / "SNAPSHOT_MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"database": str(DB_PATH), "integrity_check": integrity,
                          "foreign_key_violations": len(fk_violations), "row_counts": counts,
                          "sha256": manifest["database_sha256"]}, indent=2))
    except Exception:
        try:
            connection.close()
        except Exception:
            pass
        raise


if __name__ == "__main__":
    create_snapshot()
