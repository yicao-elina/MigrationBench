# Owned Rockfish root inventory — 2026-12-01

This additive metadata snapshot covers exactly `/data/pclancy3/yi` and `/scratch4/pclancy3/yi`. It does not scan other owners or mount roots. The scan used `os.scandir` plus `lstat`, did not follow symlinks, read payload contents, or calculate payload hashes. Full compressed inventories and the sidecar SQLite catalog are archived under `/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/owned_roots_metadata_refresh_20261201/final_20261201_r4/`; this compact directory contains the loader, schema, queries, checksums, and interpretation.

## Snapshot summary

| Root | Captured UTC | Files | Directories | Symlinks | Logical bytes | Allocated regular-file bytes | >=100 MiB | >500 MiB | Scan errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `/data/pclancy3/yi` | 2026-12-01 03:25:23 | 673,601 | 79,149 | 22,992 | 257,588,816,651 | 270,846,348,800 | 575 | 31 | 0 |
| `/scratch4/pclancy3/yi` | 2026-12-01 03:34:03 | 2,875 | 58 | 0 | 382,958,312 | 403,117,056 | 0 | 0 | 0 |

All observed regular-file paths reported uid 3901 / gid 3001. The queue receipt records 36 owner job rows and zero work directories under these exact roots at 03:44:20 UTC. This is only a WorkDir overlap check; it does not inspect open file handles or jobs launched elsewhere.

The `/data` broad `wfc`/`mix` substring list has 712 false-positive candidates; the strict QE `wfc<number>.dat`, `.wfc`, `.mix<number>` filename audit found no current candidates in either root. The 31 paths >500 MiB match the Nov 25 path and metadata list; no new or changed path in that subset was identified. This inventory yields no deletion-ready target. Eight old zero-byte `.mix1`–`.mix4` placeholders seen Nov 23 are absent, with no causal deletion attribution.

## Querying

Load the archived compressed inventories with `load_inventory.py` to recreate the sidecar catalog, then run statements in `queries.sql`. The catalog is a dated snapshot, not a live filesystem view and not a replacement for the immutable scientific provenance catalog. Rows preserve `lstat` metadata only. `content_hash_scope='NONE'` is explicit; no file content or scientific validity is inferred from names or sizes.
