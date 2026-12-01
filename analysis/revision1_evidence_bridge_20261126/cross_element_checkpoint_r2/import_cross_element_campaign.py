#!/usr/bin/env python3
"""Build a compact, payload-free SQLite provenance overlay for three runs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sqlite3
import stat
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EVIDENCE_ROOT = REPO / "analysis/task2_cross_element_broad_roster_final_20261006"
SOURCE_MAP = HERE / "source_map.json"


def sha256(path: Path) -> str:
    """Hash compact evidence files only; this function is never given payload paths."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_sha(value: str, label: str) -> None:
    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value.lower()):
        raise ValueError("invalid SHA-256 in {}".format(label))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "cross_element_campaign_r2.sqlite")
    parser.add_argument("--force", action="store_true", help="replace only the requested generated SQLite and manifest")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    if not args.force and (output.exists() or manifest_path.exists()):
        raise ValueError("refusing to replace existing output; pass --force for generated snapshot only")
    if output == SOURCE_MAP.resolve() or output == HERE / "schema.sql":
        raise ValueError("output path overlaps a source file")
    if args.force:
        for generated in (output, manifest_path):
            if generated.exists():
                if not generated.is_file():
                    raise ValueError("refusing to replace non-file output: {}".format(generated))
                generated.unlink()

    source_map = load_json(SOURCE_MAP)
    model_manifest_path = EVIDENCE_ROOT / "manifests/model_manifest.json"
    model_manifest = load_json(model_manifest_path)
    if model_manifest.get("schema_version") != "task2-three-seed-final-model-manifest-1.0":
        raise ValueError("unexpected model manifest schema")
    model_by_id = {r["model_id"]: r for r in model_manifest["records"]}

    run_records = {r["seed"]: r for r in source_map["runs"]}
    if set(run_records) != {123, 456, 789}:
        raise ValueError("source map must describe exactly seeds 123, 456, and 789")

    prov_by_seed = {}
    for seed in (123, 456, 789):
        prov = load_json(EVIDENCE_ROOT / "results/provenance/seed{}_final_model_provenance.json".format(seed))
        if prov.get("status") != "complete" or prov.get("expected_epoch") != 999:
            raise ValueError("seed {} final provenance is not complete epoch 999".format(seed))
        if not prov.get("state_dict_exact_match") or prov.get("state_dict_max_abs_difference") != 0.0:
            raise ValueError("seed {} checkpoint/export tensor equality is not established".format(seed))
        model_id = "broad_roster_ft_seed{}".format(seed)
        model_record = model_by_id.get(model_id)
        if not model_record or model_record.get("training_epoch") != 999:
            raise ValueError("seed {} model manifest row missing or not epoch 999".format(seed))
        if model_record.get("model_sha256") != prov.get("model_sha256"):
            raise ValueError("seed {} model hashes differ between manifests".format(seed))
        if not model_record.get("checkpoint_model_exact_match"):
            raise ValueError("seed {} model manifest omits checkpoint/export match".format(seed))
        prov_by_seed[seed] = prov

    metrics_path = EVIDENCE_ROOT / "results/broad_roster/seed_validation_metrics.csv"
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        validation_rows = {int(r["seed"]): r for r in csv.DictReader(handle)}
    if set(validation_rows) != {123, 456, 789}:
        raise ValueError("validation table must contain exactly three seed rows")
    for seed, row in validation_rows.items():
        run = run_records[seed]
        if row["job_id"] != run["job_id"] or int(row["final_epoch"]) != 999:
            raise ValueError("seed {} validation row job/epoch mismatch".format(seed))
        if row["checkpoint_model_exact_match"].lower() != "true":
            raise ValueError("seed {} validation row does not affirm checkpoint/model identity".format(seed))

    foundation = source_map["foundation_model"]
    validate_sha(foundation["sha256"], "Foundation model")
    for item in source_map["shared_inputs"]:
        validate_sha(item["sha256"], item["artifact_id"])
    for seed, prov in prov_by_seed.items():
        for key in ("checkpoint_sha256", "model_sha256", "compiled_model_sha256"):
            validate_sha(prov[key], "seed {} {}".format(seed, key))

    # Pin/hashes are calculated only for compact local source files (JSON/CSV/plan/script).
    # Model/checkpoint/XYZ payload paths are never opened or hashed here.
    source_rows = []
    for item in source_map["sources"]:
        if item["source_id"] in ("r1_checkpoint_inventory", "r1_scheduler_capture"):
            validate_sha(item["sha256"], item["source_id"])
            source_rows.append((item, item["sha256"], "PINNED_EXTERNAL_HASH", item["path"]))
            continue
        if item["kind"] == "rockfish_training_log":
            validate_sha(item["sha256"], item["source_id"])
            source_rows.append((item, item["sha256"], "REMOTE_LOG_SHA256_CAPTURED", item["path"]))
            continue
        rel = Path(item["path"])
        src_path = (EVIDENCE_ROOT / rel).resolve() if not str(rel).startswith("../") else (REPO / "analysis" / str(rel)[3:]).resolve()
        if not src_path.is_file():
            raise FileNotFoundError("compact source file missing: {}".format(src_path))
        if src_path.stat().st_size > 25 * 1024 * 1024:
            raise ValueError("refusing to hash non-compact source file: {}".format(src_path))
        source_rows.append((item, sha256(src_path), "SHA256_COMPUTED_COMPACT_SOURCE", str(src_path)))

    output.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(output))
    try:
        db.executescript((HERE / "schema.sql").read_text(encoding="utf-8"))
        db.execute("INSERT INTO xe_metadata VALUES(?,?)", ("snapshot_id", source_map["snapshot_id"]))
        db.execute("INSERT INTO xe_metadata VALUES(?,?)", ("source_map_sha256", sha256(SOURCE_MAP)))
        db.execute("INSERT INTO xe_metadata VALUES(?,?)", ("payload_policy", "No model/checkpoint/dataset payload bytes were opened or hashed by this importer."))
        db.execute("INSERT INTO xe_metadata VALUES(?,?)", ("source_scope", ";".join(source_map["campaign_roots"])))

        for item, digest, hash_status, resolved_path in source_rows:
            source_evidence_status = {
                "SHA256_COMPUTED_COMPACT_SOURCE": "LOCAL_COMPACT_SOURCE_HASHED",
                "PINNED_EXTERNAL_HASH": "EXTERNAL_SNAPSHOT_HASH_PINNED_RAW_SOURCE_NOT_REINSPECTED",
                "REMOTE_LOG_SHA256_CAPTURED": "REMOTE_SMALL_LOG_HASHED_READ_ONLY",
            }[hash_status]
            source_size = item.get("size_bytes")
            if source_size is None and hash_status == "SHA256_COMPUTED_COMPACT_SOURCE":
                source_size = Path(resolved_path).stat().st_size
            db.execute(
                "INSERT INTO xe_source VALUES(?,?,?,?,?,?,?,?)",
                (item["source_id"], item["path"], item["kind"], source_size, digest or item.get("sha256"),
                 hash_status, source_evidence_status,
                 item.get("notes", "") + (" Resolved source: " + resolved_path if digest else "")))

        db.execute("INSERT INTO xe_campaign VALUES(?,?,?,?,?)", (
            source_map["campaign_id"], source_map["campaign_title"], "THREE_RUNS_COMPLETE_WITH_SCIENCE_BOUNDARY",
            "Three seed replicas, 1000 training epochs each; downstream Task 2 outputs remain diagnostic-only.",
            "Owner-scoped Scratch16 campaign. Metrics and operational completion do not imply scientific acceptance."))

        for seed, run in run_records.items():
            db.execute("INSERT INTO xe_run VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                run["run_id"], source_map["campaign_id"], seed, "Slurm", run["job_id"], run["job_array_parent"],
                run["other_job_id_reported"], run["job_id_evidence_status"], run["run_path"],
                "R1_REPORTED_COMPLETED_NOT_RAW_VERIFIED", "R1_SCHEDULER_CAPTURE_HASH_PINNED_RAW_FILE_NOT_REINSPECTED",
                run["exit_code"], run["ended_utc"],
                "FINAL_EPOCH_OUTPUTS_PRESENT_SCHEDULER_REPORT_NOT_REVERIFIED", "FINAL_HASHES_MANIFESTED_AND_RECHECKED_PREVIOUSLY",
                "DIAGNOSTIC_ONLY_DFT_SCF_GATE_FAILED", "CONFIGURATION_WARNING_REVIEW_REQUIRED"))

        # Artifacts are constructed from compact source manifests, not by reading payloads.
        artifacts = []
        artifact_run_roles = []
        artifacts.append((foundation["model_id"], "model", "foundation_input", foundation["path"],
                          foundation["size_bytes"], foundation["sha256"], "PREVIOUSLY_VERIFIED_HASH",
                          "MANIFESTED_PRESENT", "model_manifest", foundation["hash_evidence"]))
        for item in source_map["shared_inputs"]:
            artifacts.append((item["artifact_id"], "dataset", item["role"], item["path"], item["size_bytes"],
                              item["sha256"], "PREVIOUSLY_VERIFIED_HASH", "MANIFESTED_PRESENT",
                              "seed_plan", "Shared preflight input; exact hash/size recorded from prior verification."))

        for seed, prov in prov_by_seed.items():
            run = run_records[seed]
            for artifact_id, kind, role, path_key, hash_key in (
                ("seed{}_final_checkpoint".format(seed), "checkpoint", "final_epoch_checkpoint", "checkpoint_path", "checkpoint_sha256"),
                ("seed{}_exported_model".format(seed), "model", "exported_model", "model_path", "model_sha256"),
                ("seed{}_compiled_model".format(seed), "compiled_model", "compiled_model", "compiled_model_path", "compiled_model_sha256"),
            ):
                artifacts.append((artifact_id, kind, role, prov[path_key], None, prov[hash_key],
                                  "PREVIOUSLY_VERIFIED_HASH", "MANIFESTED_PRESENT", "seed{}_provenance".format(seed),
                                  "Exact SHA-256 from final_model_provenance.json; previous current-file recheck recorded."))
                artifact_run_roles.append((run["run_id"], artifact_id, role))

        for row in artifacts:
            db.execute("INSERT INTO xe_artifact VALUES(?,?,?,?,?,?,?,?,?,?)", row)
        for seed, run in run_records.items():
            for item in source_map["shared_inputs"]:
                artifact_run_roles.append((run["run_id"], item["artifact_id"], item["role"]))
            artifact_run_roles.append((run["run_id"], foundation["model_id"], "foundation_initialization"))
        db.executemany("INSERT INTO xe_run_artifact VALUES(?,?,?)", artifact_run_roles)

        db.execute("INSERT INTO xe_model VALUES(?,?,?,?,?,?,?,?,?,?,?)", (
            foundation["model_id"], foundation["label"], "FOUNDATION_INPUT", None,
            foundation["model_id"], foundation["sha256"], None, "BASE_LINEAGE_PINNED",
            "EXISTING_XFORCE_MODEL", "FOUNDATION_MODEL_IDENTITY_ONLY",
            "Source checkpoint is in the X-FORCE-owned path; no model payload copied into this snapshot."))
        for seed, prov in prov_by_seed.items():
            model_id = "broad_roster_ft_seed{}".format(seed)
            model_record = model_by_id[model_id]
            db.execute("INSERT INTO xe_model VALUES(?,?,?,?,?,?,?,?,?,?,?)", (
                model_id, model_record["model_label"], "FINE_TUNED_SEED_MODEL", run_records[seed]["run_id"],
                "seed{}_exported_model".format(seed), prov["model_sha256"], prov["exported_model_tensor_digest"],
                "CHECKPOINT_AND_EXPORT_TENSOR_STATE_EXACT_MATCH", "PROVISIONAL_NOT_IN_MANUSCRIPT",
                model_record["scientific_status"],
                "Epoch 999; 90 keys; zero tensor mismatches. Compiled export kept as separate artifact identity."))
            db.execute("INSERT INTO xe_model_lineage VALUES(?,?,?,?,?)", (
                model_id, foundation["model_id"], run_records[seed]["run_id"],
                "MULTIHEAD_FINE_TUNING_INITIALIZED_FROM_FOUNDATION", "seed_plan"))

        # Validation metrics are sourced from the compact CSV. Test values are linked
        # to exact remote log paths/lines but remain log-reported, not recomputed.
        metric_count = 0
        for seed, row in validation_rows.items():
            run_id = run_records[seed]["run_id"]
            for field, metric_name, units in (
                ("validation_rmse_energy_meV_atom", "energy_rmse", "meV/atom"),
                ("validation_rmse_force_meV_A", "force_rmse", "meV/angstrom"),
            ):
                db.execute("INSERT INTO xe_metric VALUES(?,?,?,?,?,?,?,?,?,?)", (
                    "validation_{}_{}".format(seed, metric_name), run_id, "validation", metric_name,
                    float(row[field]), units, None, "COMPACT_CSV_REPORTED_NOT_INDEPENDENTLY_RECOMPUTED",
                    "validation_metrics", "results/broad_roster/seed_validation_metrics.csv seed {} row".format(seed)))
                metric_count += 1
            test = source_map["test_metrics"]["rows"][(123,456,789).index(seed)]
            for metric_name, value, units in (
                ("energy_rmse", test["energy_rmse_mev_atom"], "meV/atom"),
                ("force_rmse", test["force_rmse_mev_angstrom"], "meV/angstrom"),
            ):
                db.execute("INSERT INTO xe_metric VALUES(?,?,?,?,?,?,?,?,?,?)", (
                    "test_{}_{}".format(seed, metric_name), run_id, "test", metric_name,
                    float(value), units, source_map["test_metrics"]["sample_count"],
                    source_map["test_metrics"]["status"], "seed{}_test_log".format(seed),
                    "line 1081; TEST error table lines 1079-1084; test config count line 22 (767 configurations)"))
                metric_count += 1

        warnings = [
            ("W_CONFIG_OVERRIDE", None, "CONFIGURATION_OVERRIDE", "REVIEW",
             "The available Slurm script template requests hidden_irreps 128x0e+128x1o together with num_channels=32 and max_L=1; the prior run-log audit says runtime settings resolved to 32x0e+32x1o. Keep intended and effective settings distinct.",
             "SCRIPT_TEMPLATE_PLUS_PRIOR_RUN_LOG_AUDIT", "slurm_script_seed123_template", 1),
            ("W_FOUNDATION_MULTHEAD", None, "FOUNDATION_MULTHEAD_INPUT_WARNING", "HIGH",
             "Prior run-log audit recorded a warning that the checkpoint is not a Materials Project model and multihead fine-tuning needs --pt_train_file; the final scripts in the compact package are not preserved for direct confirmation.",
             "PRIOR_RUN_LOG_AUDIT_LOG_FILE_NOT_LOCAL", "seed_plan", 1),
            ("W_ASE_KEYS", None, "ASE_LABEL_KEY_WARNING", "REVIEW",
             "Prior run-log audit recorded ASE energy/forces key warnings while the script template supplies --energy_key=energy and --forces_key=forces.",
             "SCRIPT_TEMPLATE_PLUS_PRIOR_RUN_LOG_AUDIT", "slurm_script_seed123_template", 0),
            ("W_TEST_LOG_CAPTURED", None, "TEST_METRIC_LOG_CAPTURED", "INFO",
             "Test metrics have exact Rockfish log paths and line locators and were SHA-256 pinned during this read-only audit; they were not independently recomputed.",
             "REMOTE_LOG_TABLE_CAPTURED_NOT_INDEPENDENTLY_RECOMPUTED", "test_log_for_current_run", 0),
            ("W_SCIENCE_GATE", None, "DOWNSTREAM_DFT_GATE", "HIGH",
             "The Task 2 model manifest marks the three model profile packages diagnostic-only because the DFT SCF gate failed; do not promote the broad-roster outputs to validated scientific claims.",
             "MODEL_MANIFEST_STATUS", "model_manifest", 1),
        ]
        for seed in (123, 456, 789):
            for code, _, warning_code, severity, message, ev_status, source_id, blocks in warnings:
                if source_id == "test_log_for_current_run":
                    source_id = "seed{}_test_log".format(seed)
                db.execute("INSERT INTO xe_warning VALUES(?,?,?,?,?,?,?,?,?)", (
                    "{}_seed{}".format(code, seed), source_map["campaign_id"], run_records[seed]["run_id"],
                    warning_code, severity, message, ev_status, source_id, blocks))

        inv = source_map["checkpoint_inventory_summary"]
        db.execute("INSERT INTO xe_checkpoint_inventory_summary VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            source_map["campaign_id"], inv["source_snapshot_sha256"], inv["checkpoint_file_count"],
            inv["epochs_per_seed"], inv["first_epoch"], inv["last_epoch"],
            inv["intermediate_count_epochs_0_998"], inv["intermediate_logical_bytes_epochs_0_998"],
            inv["final_checkpoint_logical_bytes_sum"], inv["all_checkpoint_logical_bytes_sum"],
            inv["intermediate_hash_status"], inv["intermediate_retention_status"],
            "Aggregate only from prior R1 metadata snapshot; this importer does not enumerate or open epochs 0-998."))

        db.commit()
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("SQLite quick_check failed")
        fk = db.execute("PRAGMA foreign_key_check").fetchall()
        if fk:
            raise ValueError("SQLite foreign_key_check failed: {}".format(fk))
        counts = {
            "runs": db.execute("SELECT COUNT(*) FROM xe_run").fetchone()[0],
            "models": db.execute("SELECT COUNT(*) FROM xe_model").fetchone()[0],
            "artifacts": db.execute("SELECT COUNT(*) FROM xe_artifact").fetchone()[0],
            "run_artifact_links": db.execute("SELECT COUNT(*) FROM xe_run_artifact").fetchone()[0],
            "metrics": db.execute("SELECT COUNT(*) FROM xe_metric").fetchone()[0],
            "warnings": db.execute("SELECT COUNT(*) FROM xe_warning").fetchone()[0],
            "sources": db.execute("SELECT COUNT(*) FROM xe_source").fetchone()[0],
        }
        if counts != {"runs": 3, "models": 4, "artifacts": 13, "run_artifact_links": 21,
                      "metrics": 12, "warnings": 15, "sources": 12}:
            raise ValueError("unexpected imported counts: {}".format(counts))
        if db.execute("SELECT COUNT(*) FROM xe_artifact WHERE sha256 IS NOT NULL").fetchone()[0] != 13:
            raise ValueError("expected 13 exact linked payload hashes")
        if db.execute("SELECT COUNT(*) FROM xe_metric WHERE split='test' AND metric_status='REMOTE_LOG_TABLE_CAPTURED_NOT_INDEPENDENTLY_RECOMPUTED'").fetchone()[0] != 6:
            raise ValueError("test metric evidence status mismatch")
        db.close()
    except Exception:
        db.close()
        if output.exists():
            output.unlink()
        raise

    os.chmod(output, stat.S_IRUSR | stat.S_IWUSR)
    db_hash = sha256(output)
    manifest = {
        "snapshot_id": source_map["snapshot_id"], "database_filename": output.name,
        "database_location_note": "Colocate this manifest with database_filename; the builder path is intentionally not pinned to one host.",
        "database_bytes": output.stat().st_size, "database_sha256": db_hash,
        "user_version": 2, "quick_check": "ok", "foreign_key_violations": 0,
        "counts": counts, "compact_source_hashes": {item[0]["source_id"]: item[1] for item in source_rows if item[2] == "SHA256_COMPUTED_COMPACT_SOURCE"},
        "remote_small_log_hashes": {item[0]["source_id"]: {"path": item[0]["path"], "size_bytes": item[0]["size_bytes"], "sha256": item[1]} for item in source_rows if item[2] == "REMOTE_LOG_SHA256_CAPTURED"},
        "linked_payload_hashes": 13, "epoch_0_998_payloads_read_or_hashed": 0,
        "limitations": [
            "Test RMSE values are exact log-table reports with paths, line locators, sizes, and SHA-256 pinned; they were not independently recomputed.",
            "R1 records historical COMPLETED/0:0 scheduler states, but the raw scheduler capture was not re-inspected; seed456 has a conflicting prior job token 31585681 versus array task 31585322_456.",
            "The intermediate checkpoint inventory is an aggregate reference to R1; no epoch 0-998 payloads were opened or hashed.",
            "Scientific status remains diagnostic-only because the downstream DFT SCF gate failed.",
            "The available Slurm script is a configuration template and is not asserted to be the exact final 1000-epoch script."
        ]
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(manifest_path, stat.S_IRUSR | stat.S_IWUSR)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, sqlite3.Error, KeyError, json.JSONDecodeError) as exc:
        sys.stderr.write("cross-element overlay build failed: {}\n".format(exc))
        raise SystemExit(2)
