# Scratch16 project-root loose files — R3

Captured `2026-12-01T06:30:00.603667Z` with a direct-child-only metadata scan of `/scratch16/pclancy3/yi`. It found **105 regular files / 380,040,354 logical bytes**. Since R2, the 256,342,449-byte divergent MigrationBench recovery bundle was moved unchanged into the dated audit archive; its SHA and Git topology are in `legacy_git_bundle_r1/ARCHIVE_RECEIPT.json`. It is held there because it contains 263 unique commits and is not safe to merge wholesale.

R3 has one row per remaining root file and refreshes size/mtime from the latest metadata scan. Status counts: 6 mapped, 51 partial, 5 unmapped, and 43 `possible_active_use` holds. These status labels describe path mapping and conservative reference review, not scientific acceptance. The current root-file SQLite snapshot records 105 rows / 380,040,354 logical bytes, stores no payload hashes, and is not the scientific result catalog.

Build it with `python import_inventory.py`; the importer refuses overwrite and verifies the row count, byte sum, `quick_check`, and foreign keys. Read-only views and examples are in `queries.sql`.
