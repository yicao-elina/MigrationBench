# Grouped-A2 source retirement dry run R01

**Status: dry run only; no deletion authorization or cleanup batch staged.** The exact three source paths and archive copies are identified and freshly hash-matched. This record is intended to make a later owner decision and any path-level receipt precise; it is not an execution manifest.

See [`DRY_RUN_RETIREMENT_MANIFEST.json`](DRY_RUN_RETIREMENT_MANIFEST.json) for the machine-readable allowlist, sizes, hashes, source/archive paths, R17 artifact IDs, run outcomes, current inode metadata, queue/open-file checks and explicit execution gates.

## R17 catalog source and schema

The immutable Rockfish snapshot is:

`/scratch16/pclancy3/yi/MigrationBench_data_archive/provenance_catalog_snapshots/20261130_legacy_delta_r17/provenance_catalog_20261130_r17.sqlite`

It is 4,037,926,912 bytes, SHA-256 `58391ca6240ede9d7683e74053a48447c15714c6bcdd43a55367e109bdd610e1`, `quick_check=ok`, zero foreign-key violations. `PRAGMA user_version` is 0; the authoritative schema ledger is `schema_migration`, whose maximum recorded version is 16. R17 is a frozen snapshot; do not mutate it to record a future cleanup.

Relevant R17 tables and exact columns:

| Table | Columns |
|---|---|
| `schema_migration` | `version, migration_file, applied_utc, description` |
| `registry_source` | `source_id, source_key, source_path, registry_kind, sha256, captured_utc, as_of_utc, immutable_snapshot, authority_note, notes` |
| `artifact` | `artifact_id, project_id, artifact_key, artifact_kind, semantic_role, owner_status, sha256, byte_size, scientific_status, retention_class, notes` |
| `artifact_location` | `location_id, artifact_id, path_id, availability, first_verified_utc, last_verified_utc` |
| `storage_root` | `root_id, cluster_name, filesystem_name, mount_path, scoped_path, owner_user, owner_group, scope_kind, project_id, status, notes` |
| `storage_path` | `path_id, root_id, relative_path, first_seen_utc` |
| `workflow_run` | `run_id, project_id, campaign_id, run_label, workflow_type, method, system_key, source_root_id, source_relative_path, scheduler_state, scientific_status, start_utc, end_utc, supersedes_run_id, notes` |
| `run_artifact` | `run_id, artifact_id, role, direction, required_for_reproduction, notes` |
| `scheduler_job_source_observation` | `scheduler_observation_id, run_id, cluster_name, job_id, job_name, sacct_state, exit_code, submit_time_raw, start_time_raw, end_time_raw, workdir, observed_utc, source_artifact_id, notes` |
| `cleanup_batch` | `cleanup_batch_id, created_utc, source_root_id, policy, rationale, status, authorization_note, expected_bytes, actual_bytes, completed_utc, evidence_artifact_id` |
| `cleanup_item` | `cleanup_batch_id, artifact_id, disposition, decision_reason, owner_clearance, pre_delete_sha256, pre_delete_size_bytes, pre_delete_mtime_ns, deletion_state, deleted_utc, actual_bytes, legacy_cleanup_source_id, legacy_cleanup_table, legacy_cleanup_row_key, notes` |
| `cleanup_candidate_context` | `cleanup_batch_id, artifact_id, run_id, candidate_kind, manifest_paths, manifest_present, manifest_restart_required_flag, manifest_restart_required_basis, input_paths, output_log_paths, coordinate_evidence_path, coordinate_evidence_sha256, coordinate_xml_parse, coordinate_nat, coordinate_evidence_kind, neb_path_evidence, neb_image_ids, neb_complete_image_coverage, source_queue_capture_utc, source_queue_status, source_queue_workdir_overlap, disposition_reason, notes` |
| `cleanup_execution_receipt` | `cleanup_execution_receipt_id, cleanup_batch_id, receipt_source_id, observed_utc, execution_state, deleted_file_count, actual_logical_bytes, actual_allocated_bytes, quota_before_observation_id, quota_after_observation_id, queue_snapshot_source_id, notes` |
| `duplicate_group` | `duplicate_group_id, detection_run_id, match_method, verification_status, disposition, rationale` |
| `duplicate_member` | `duplicate_group_id, artifact_id, canonical_member` |
| `duplicate_group_evidence` | `duplicate_group_id, source_id, evidence_role, notes` |

The three payloads are existing artifacts `750597`, `750603`, and `750621`; each has one source and one archive location marked `PRESENT`, and `run_artifact.required_for_reproduction=0`. Their archived run states remain separate: one reached the step target, two stopped at scientific thresholds. There are no `cleanup_item` rows or `duplicate_group` memberships for these artifact IDs in R17.

## Source/import and receipt conventions

The six-run archive was registered by [`import_revision1_md_fig6_archive_20261124.py`](../../rockfish_skipjack_migration_audit_20261121/phase2_schema/import_revision1_md_fig6_archive_20261124.py). It reads the pinned `ARCHIVE_MANIFEST.tsv`, `RUN_SUMMARY.tsv`, and `VERIFICATION_REPORT.json`; rejects incomplete/non-`PASS_SIZE_SHA256` evidence; checks control-file hashes; represents archive payloads as artifacts with both the original source location and archive location; and records source/copy identity in artifact notes. The manifest was imported at R17; do not rerun that importer against the immutable snapshot.

The catalog schema is defined by [`001_provenance_catalog.sql`](../../rockfish_skipjack_migration_audit_20261121/phase2_schema/001_provenance_catalog.sql), with cleanup receipt fields added by [migration 006](../../rockfish_skipjack_migration_audit_20261121/phase2_schema/006_cleanup_execution_receipts.sql) and nullable allocated-byte handling added by [migration 015](../../rockfish_skipjack_migration_audit_20261121/phase2_schema/015_cleanup_receipt_allocated_bytes_nullable.sql).

The guarded staging example is [`stage_restart_coordinate_cleanup.py`](../../rockfish_skipjack_migration_audit_20261121/phase2_schema/stage_restart_coordinate_cleanup.py). It supports `/scratch16/pclancy3/yi` via `RF-SCRATCH16-YI`, but is hard-coded to a different cleanup batch and reviewed candidate manifest; it is not a generic executor for these trajectories. It demonstrates the catalog pattern: exact-path manifest, queue/preflight evidence, separate `cleanup_batch`/`cleanup_item`, explicit `owner_clearance`, frozen pre-delete identity, and a no-follow exact-path executor.

The receipt reconciler is [`record_cleanup_execution_receipt.py`](../../rockfish_skipjack_migration_audit_20261121/phase2_schema/record_cleanup_execution_receipt.py). It accepts a JSONL lifecycle (`preflight_passed`, one `deleted_verified` per exact file, and `complete`) or a JSON deletion receipt; checks zero queue overlap, exact file count/bytes/SHA, exact match to staged cleanup items, verified absence, and before/after quota observations. The current CLI permits only `RF-DATA-FS` and `RF-SCRATCH4-FS`, not Scratch16, and its byte aggregation defaults missing `allocated_bytes` to logical size. Therefore it must not be used for a Scratch16 cleanup unchanged: extend it to represent Scratch16 and nullable/unmeasured allocation/quota cleanly before execution.

## Current checks and limits

At 2026-12-01 09:35:18 UTC, the six exact paths had the recorded sizes, inodes, `nlink=1`, owner `3901:3001`, and unchanged mtimes. Source files and archive copies occupy distinct inodes. At 09:35:32 UTC, the owner-only queue query had no matching rows for the exact root or candidate job IDs; `lsof -t` and `fuser` on the Rockfish login node returned no matching PID. A prior `lsof` invocation emitted warnings that it could not inspect unrelated tracefs/fuse filesystems. These checks cannot exclude a process on a compute node or a non-Slurm reader.

All six live payloads were SHA-256 streamed and matched both the 2026-11-24 archive manifest and R17 catalog. The hash command's exact UTC timestamp was not captured; each file's pre/post-hash stat identity was unchanged. The captured mtime/inode check is dated 2026-12-01 09:35:18 UTC. No payload was moved or deleted.

Before any retirement, require an explicit owner decision, a fresh exact-path queue/open-file preflight, and a Scratch16-capable receipt/import path. If retired, mark only the source location as removed after verified deletion; leave archive location present and keep original source path as historical provenance. The nominal source allocated bytes are 1,781,530,624; a quota delta remains unverified.
