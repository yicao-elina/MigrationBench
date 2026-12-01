# Owner-scoped Rockfish inventory R2 (2026-12-01)

This metadata-only snapshot covers exactly `/data/pclancy3/yi`, `/scratch4/pclancy3/yi`, and `/scratch16/pclancy3/yi`. It records `lstat` metadata only: no file contents were read, symlink targets were not traversed, and no paths owned by other users were scanned.

The immutable SQLite database is stored on Rockfish at:

`/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/scoped_personal_root_inventories/20261201_r2/scoped_personal_root_inventory_r1.sqlite`

Capture window: `2026-12-01T09:53:13Z` to `2026-12-01T10:18:09Z` (sequential, not atomic). Snapshot ID: `personal-roots-r1-20261201-r2`. The database is 518,832,128 bytes, mode `0600`, SHA-256 `496a801ddb9b9b95af8198bede57ac3427abba9cc77ce258062eacbedc42eb4d`. `quick_check=ok`; foreign-key violations: 0; traversal errors: 0.

| Root | Files | Directories | Symlinks | Logical bytes | Unique allocated bytes |
|---|---:|---:|---:|---:|---:|
| `/data/pclancy3/yi` | 673,601 | 79,150 | 22,992 | 257,588,816,651 | 257,957,907,456 |
| `/scratch4/pclancy3/yi` | 2,875 | 59 | 0 | 382,958,312 | 403,117,056 |
| `/scratch16/pclancy3/yi` | 246,336 | 41,467 | 1,273 | 1,438,564,855,420 | 1,438,460,732,928 |

`SNAPSHOT_SUMMARY_R2.json` contains the project-root rollup and the largest Scratch16 first-level experiment/archive roots. Use `queries.sql` for root totals, first-level folder sizes, high-storage campaign subfolders, large files, and scan errors. Allocated bytes are inode-deduplicated where possible; these metadata totals are not a quota measurement and do not identify safe deletion targets.

Reproduction uses the already versioned scanner and schema in `../scoped_personal_inventory_r1/`. `scan_personal_roots_capture_20261201_r2.py` pins the exact output exclusion used for this snapshot. The input script SHA-256 is `033cd38455381582955212417b877f06cda6c7d902cc4e1fd9959ddf982b8bbd`; schema SHA-256 is `66e58fddc10ff63253ac87a53f3f82aebe4043f3fa940afce6f3ad8299688f4b`.

## Scope notes

- The root scan was performed on login node `login02`; the Scratch16-only corroborating snapshot is not retained because the complete three-root scan already covers it.
- The snapshot excludes only its own output directory. It includes other dated campaign roots and the small interrupted inventory attempts present during capture; those temporary scan artifacts were separately receipted and removed afterward.
- `/data` and `/scratch4` counts match the prior R4 scale, but this is a fresh owner-only sequential scan. It does not infer whole-filesystem access or quota usage.
