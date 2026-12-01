# Scratch16 R22 hierarchy derived from R2

This package refreshes the Scratch16 path hierarchy from the existing, complete R2 metadata SQLite inventory captured on 2026-12-01. It does **not** rescan the filesystem, follow symlinks, or read scientific payloads. The R2 SQLite database is opened read-only and identified by SHA-256 in `PUBLIC_R22_STATUS_MANIFEST.json`; the full source manifest remains private.

The repository contains the schema, generator, query/validation code, source and updated first-level navigation labels, a safe aggregate map, and hash/count manifest. The full nested directory TSV and SQLite snapshot stay in the user's personal Rockfish archive because MigrationBench is public and nested paths reveal private workspace organization. On Rockfish, run the tools from this repository package while pointing to the archived database/TSV. Do not copy the nested path snapshot into the public repository.

## What the hierarchy means

- `scratch16_directory_hierarchy_r22.sqlite` and `scratch16_directory_hierarchy_r22.tsv` contain every directory path in the R2 inventory, at every recorded depth, with immediate child counts and direct/recursive logical and non-directory allocated-byte sums. The synthetic `.` root row accounts for loose files directly under `/scratch16/pclancy3/yi`; QH22_02 lists only its child directories.
- `R22_NAV_CLASSIFICATION.tsv` carries forward all 222 R21 first-level folder-family labels unchanged and adds four current root directories: `dualx_al_20261129`, `intercalation_r0r1_20261130`, `intercalation_switch_audit_20261130`, and `shared_infrastructure`.
- Each label is explicitly `PATH_NAVIGATION_ONLY`; project identity, campaign identity, and scientific provenance remain `NOT_ASSESSED`. A folder label is not evidence that its runs, outputs, figures, or claims belong to a paper.
- Recursive non-directory allocated bytes sum the R2 lstat allocation for files, symlinks, and special entries; directory inode allocation is excluded. They can count hard-linked file paths more than once and are not quota usage or reclaimable space. The R2 root `allocated_path_sum_bytes` field is a regular-file-only sum and is stored separately. Symlink targets are not followed. This R22 package did not move or delete any data.

The four additive groups are: `X-FORCE / DUAL-X experiments` for the active DUAL-X path; `Intercalation campaigns` for the two intercalation workspaces; and `Shared tools and HPC environment` for `shared_infrastructure`. These are navigation labels based on existing dated project-status information, not payload or run inspection.

## Source and reproduction

Source R2 snapshot ID: `personal-roots-r1-20261201-r2`, SHA-256 `496a801ddb9b9b95af8198bede57ac3427abba9cc77ce258062eacbedc42eb4d`. The source database path remains private.

R21 labels are copied from `R21_NAV_CLASSIFICATION_SOURCE.tsv` (SHA-256 in the manifest). To derive the package from an available copy of R2:

```sh
python3 derive_r22.py \
  --source-db /path/to/scoped_personal_root_inventory_r1.sqlite \
  --r21-tsv R21_NAV_CLASSIFICATION_SOURCE.tsv \
  --schema schema.sql \
  --output-dir . \
  --derived-utc 2026-12-01T00:00:00Z
python3 validate_r22.py
```

The builder checks the R2 source SHA and exact R21-plus-R22 directory-label coverage. It emits a SQLite database and TSV from R2 rows, plus a manifest. `validate_r22.py` checks file hashes, row totals, coverage, scientific-status boundaries, recursive byte sums, SQLite `quick_check` and foreign keys. Run it against the private archived package directory, which contains the private TSV and SQLite; do not expect those two files in this public GitHub checkout. The separate archive receipt records actual Rockfish execution time, hashes, SQLite version, permissions, and validation result; only its hash pointer is public.

## Queries

`queries.sql` defines six read-only queries. `export_top_level_summary.py` exports only the 226 first-level directory names and aggregate counts/sizes; it never emits a depth-2+ path. Execute, for example:

```sh
python3 query_r22.py --query-id QH22_01
python3 query_r22.py --query-id QH22_02 --format csv
python3 query_r22.py --query-id QH22_03
python3 query_r22.py --query-id QH22_04 --format csv
python3 query_r22.py --query-id QH22_05 --parameter dualx_al_20261129
python3 query_r22.py --query-id QH22_06
```

`QH22_02` provides first-level labels, recursive folder counts/sizes and symlink counts without nested paths; `QH22_03` groups sizes by navigation family; `QH22_04/05` show the private nested tree; `QH22_06` lists any unclassified direct-child directory. The queries expose path organization only, not experiment lineage or scientific acceptance. Run them on Rockfish with `--database` set to the private archived SQLite path.

The post-snapshot cross-element move is represented as an additive overlay from the existing move receipt and targeted symlink metadata. R2 `logical_bytes` count regular-file bytes and assign zero to symlinks. The moved campaign payload is therefore reattributed under the archive family, while 238 bytes of symlink `lstat` allocation are reported separately. The raw R2 top-level TSV remains an immutable historical export.
