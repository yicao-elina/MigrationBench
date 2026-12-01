# Revision 1 Table S3 cell-source links R1

This additive sidecar links only the 24 numeric count cells in Revision 1 `Table S3` (`tab:profile_coverage`) to the matching R4 inventory-count result and R02 coverage source row. It uses the claim inventory's matrix ID and explicit table row/column coordinates, then a reviewed operator/path/group vocabulary. Values are validation fields, never join keys.

The claim inventory contains 25 Table S3 cell records: 24 numeric values and one text header (`FT-600K`). The header is retained in the source inventory and excluded from this numeric-only package.

## Exact join policy

The reviewed table coordinates map rows 2–4 to `Fixed` and rows 5–7 to `Self`; columns 2–5 map to `foundation`, `scratch_legacy`, `ft_600k`, and `ft_multit`. Path labels map explicitly to the R02/R05 `path_class` values. These yield the composite join key:

```text
(observable, path_class, group)
```

For all 24 keys, the package requires exactly one R4 result and one R02 source row. It validates the submitted count against the R4 and R02 counts after joining on the explicit key. R05 is a comparison-only left join on the same composite key:

- 18 keys exist in R05 with matching count and status: `R05_MATCH`.
- 6 `scratch_legacy` keys have no same-group R05 row because R05 separates `scratch_600k` and `scratch_multit`: `GROUP_RECLASSIFICATION_CONFLICT`.

The package never maps `scratch_legacy` to either newer group by matching counts. It preserves R4's existing `CONFLICT` evidence status and scientific status, and all 24 claim rows remain `PARTIAL`. The counts describe profile-ensemble inventory only; `scientific_acceptance` remains `NOT_ASSESSED`, and `run_attempt_linkage` remains `NOT_LINKED`.

## Pinned sources

| Source | SHA-256 |
|---|---|
| Claim TSV `MIGRATIONBENCH_R1_CLAIM_EVIDENCE_MATRIX_20261125.tsv` | `8373598837d3525a0702c2be85954ad2335dadd29cb2878b3aff6bc0389072e0` |
| R4 lineage SQLite at `/scratch16/pclancy3/yi/MigrationBench_data_archive/revision1_lineage_overlays/20261125_r4/migrationbench_r1_lineage_overlay_20261125_r4.sqlite` | `d033f47913eaf33d61a2ce7b0b0281b90b385d23190890a97f477e2f901896d7` |
| Submitted SI source `paper/revision1/sn-article-SI.tex` | `2e65eb40ca03c0b90332ae64998447f453e33acdfeabfe51be8dcc66b8226ab5` |
| R02 coverage source `cr_three_path_coverage_audit_R02.tsv` | `16413c0831c45205752384945a80d105647ec7e0043672baa819a95f2de0e3c2` |
| R05 comparison source `cr_three_path_coverage_audit_R05.tsv` | `753de574b2e73912500385f3edfbbdd088fae95623975a10c3d8ecab93db3cc3` |

The R4 SQLite remains in the organized Scratch16 archive; this repository stores its path and SHA-256 rather than a duplicate database.

## Build

Run from the MigrationBench repository root on an environment that can read the pinned R4 SQLite and the committed TSV/TeX sources:

```sh
python3 analysis/revision1_evidence_bridge_20261126/revision1_s3_cell_source_links_r1/build_s3_cell_source_links.py \
  --output-db analysis/revision1_evidence_bridge_20261126/revision1_s3_cell_source_links_r1/revision1_s3_cell_source_links_r1.sqlite
```

The builder refuses to overwrite the database or manifest, reads R4 with `mode=ro`, checks all five source hashes and R4 integrity, asserts 24 unique claim cells/R4/R02 keys, and requires exactly 18 R05 matches plus 6 group conflicts. It publishes the completed SQLite atomically with mode `0600`, then writes `snapshot_manifest.json` with the final database hash and validation counts. The committed database is a compact query snapshot; large source data are not copied.

## Queries

`queries.sql` provides:

- `QS301`: all 24 cell → R4 result → R02 row links and R05 comparison statuses;
- `QS302`: 18/6 status totals, explicitly not scientific pass rates;
- `QS303`: immutable source pins and grain boundaries;
- `QS304`: uniqueness and link-completeness checks.

`SHA256SUMS` covers the schema, query pack, builder, README, SQLite snapshot, and snapshot manifest. Rebuild verification is limited to the pinned source-key and count assertions; it does not validate the underlying science or establish run/attempt provenance.
