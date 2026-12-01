# Scratch16 project-root loose files — R2

Captured `2026-12-01T06:17:00.858847Z` with a direct-child-only metadata scan of `/scratch16/pclancy3/yi`. It found **106 regular files / 636,382,803 logical bytes**. The two broad cleanup scripts in R1 were moved, unchanged, to `MigrationBench_data_archive/storage_audits/root_script_archive_20261201_r1/`. They were read for safe classification and never executed. The archive contains their SHA-256, sizes, original paths, and same-filesystem rename receipt.

R2 preserves the R1 roles/statuses for the remaining paths and refreshes size/mtime from the new scan. Status counts: 6 mapped, 52 partial, 5 unmapped, and 43 `possible_active_use` holds. That last label is conservative workflow/reference review, not a confirmed running job. The archive tar and other large/scientific candidates remain in place because their source/run links are not yet complete.

This is a metadata-only organization index; it stores no payload hashes and makes no scientific-acceptance claim. It is not the paper result catalog or a complete manuscript provenance graph. The SQLite file is rebuildable with `python import_inventory.py`; the importer refuses to overwrite and verifies the row count, byte sum, `quick_check`, and foreign keys. See `queries.sql` for read-only examples.
