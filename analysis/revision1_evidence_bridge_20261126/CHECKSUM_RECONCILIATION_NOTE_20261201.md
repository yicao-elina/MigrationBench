# Checksum ledger reconciliation — 2026-12-01

At `2026-12-01 15:51 UTC`, while validating the additive Table S3 source-link sidecar against MigrationBench main `db71e1ac7a4e21a1b63bd8469c107e8b08fa018b`, the evidence-bridge `SHA256SUMS` file contained three stale entries: `claim_source_link_overlay_r2/README.md`, `learning_loop_review_r1/README.md`, and `learning_loop_review_r1/snapshot_manifest.json`.

The current file contents were rehashed and only those three digest lines were corrected. No source file, SQLite snapshot, manuscript claim, scientific status, or result was changed by this reconciliation. The updated checksums now verify against the unchanged files.
