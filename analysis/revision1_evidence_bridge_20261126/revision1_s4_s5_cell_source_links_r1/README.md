# Revision 1 Tables S4/S5 cell-source links R1

This additive sidecar indexes exactly 52 existing R4 table-cell objects: 28 cells from submitted Table S4 and 24 forward/reverse cells from submitted Table S5. Every cell is linked only to the unique 639-row inventory `TABLE_OBJECT` row that contains its table. The relation is `CONTAINED_BY_TABLE_OBJECT`.

The 639-row inventory has no S4/S5 `TABLE_CELL` rows. This sidecar therefore records **zero cell-level claim IDs** and does not synthesize any. Its table row/column coordinates are resolved against the pinned TeX table sources and exact R4 object/result/source-row keys. Numeric values are never join keys.

## Source version and pins

Built from MigrationBench main `0ed803c3c6e5e12e88befb2d881e12e6f81a25e5` (PR #100 merged). The submitted SI is `paper/revision1/sn-article-SI.tex` SHA-256 `2e65eb40ca03c0b90332ae64998447f453e33acdfeabfe51be8dcc66b8226ab5`.

The archived Overleaf metadata capture at `2026-12-01T07:03:51Z` recorded commit `de5adab0f53f0161878d12eb87a7b58b9196a8d4`; at that capture, `sn-article-SI.tex` had comparison status `IDENTICAL` and the same Git blob OID `7804a5868c1d94aec973235b0fe63158befe0adb` as the submitted SI. The capture manifest SHA-256 is `1b5f7b70dfd064612aa000af5a85156a76c201828e922a6d1b59f6dbb265c968`; its SQLite comparison snapshot SHA-256 is `2b2aeb01e182b4dee6d8552f593a4bfec9a823eb4bda87c4afa56a58942c3b92`. This is an archived capture, not a check of the current Overleaf tip.

| Input | Path | SHA-256 |
|---|---|---|
| 639-row claim inventory | `analysis/manuscript_claim_evidence_matrix_revision1_20261125/MIGRATIONBENCH_R1_CLAIM_EVIDENCE_MATRIX_20261125.tsv` | `8373598837d3525a0702c2be85954ad2335dadd29cb2878b3aff6bc0389072e0` |
| R4 lineage snapshot | `/scratch16/pclancy3/yi/MigrationBench_data_archive/revision1_lineage_overlays/20261125_r4/migrationbench_r1_lineage_overlay_20261125_r4.sqlite` | `d033f47913eaf33d61a2ce7b0b0281b90b385d23190890a97f477e2f901896d7` |
| Submitted SI | `paper/revision1/sn-article-SI.tex` | `2e65eb40ca03c0b90332ae64998447f453e33acdfeabfe51be8dcc66b8226ab5` |
| Table S4 | `paper/revision1/tables/current_neb_errors.tex` | `2faaab944be402b919b2c05e5225acf1e603ea3add4bdcbd451523ff6f13dd84` |
| Table S5 | `paper/revision1/tables/dft_neb_barriers.tex` | `0820631f15ed2aebf54224e996b4d743a97b8d20b0144bab7617802d10ad08fc` |
| Archived Overleaf capture manifest | `analysis/revision1_evidence_bridge_20261126/claim_matrix_r4_overleaf_live/CAPTURE_MANIFEST.json` | `1b5f7b70dfd064612aa000af5a85156a76c201828e922a6d1b59f6dbb265c968` |
| Archived Overleaf comparison SQLite | `analysis/revision1_evidence_bridge_20261126/claim_matrix_r4_overleaf_live/overleaf_revision1_comparison.sqlite` | `2b2aeb01e182b4dee6d8552f593a4bfec9a823eb4bda87c4afa56a58942c3b92` |

The R4 database was read through SQLite read-only mode and SHA-256 verified before link generation. It contains 52 distinct table cell objects and 52 distinct `result_id`/`source_row_key` pairs. The submitted SI embeds S4 with `tab:current_neb_errors` and S5 with `tab:dft_neb_barriers_revised`. The claim inventory has one matching `TABLE_OBJECT` row for each exact `(sql_item_id, sql_panel, source_document, source_sha256)` tuple.

## Keys and coverage

| Table | Row keys | Column keys represented by R4 | R4 source-row key pattern | Unique R4 cell keys |
|---|---|---|---|---:|
| S4 | `MP-0B3`, `OMAT-0`, `MPA0`, `FT-600K`, `FT-MultiT`, `Scratch-600K`, `Scratch-MultiT` | `In gap`, `Within QL`, `Pristine sliding`, `Cr sliding` | `<model> / migration_in_gap_fixed`, `<model> / migration_within_ql_fixed`, `<model> / sliding_pristine_fixed`, `<model> / sliding_cr_in_gap_fixed` | 28 |
| S5 | `G1`, `G2`, `Q1`, `Q2`, `Q3`, `M1`, `L1`, `C1`–`C5` | `forward`, `reverse` | `<path> / forward`, `<path> / reverse` | 24 |

For S5, the table's `N_img` field is not in the 24 R4 cell-object scope. The query package reports source/output availability separately from the manuscript-cell crosswalk.

## Preserved evidence boundaries

- R4 evidence status remains `PARTIAL` for all 52 cells.
- R4 scientific status is copied verbatim: S4 has 28 `PROVISIONAL`; S5 has 12 `PROVISIONAL` and 12 `PROVENANCE_PARTIAL`.
- Scientific acceptance is `NOT_ASSESSED`; R4 result-to-run/attempt linkage is `NOT_LINKED` for all 52 cells.
- S4 has no R4 `OUTPUT`-role artifacts. S5 has `OUTPUT` links for 12 of 24 cells across six distinct `neb.out` files; 12 S5 cells have no linked `OUTPUT` artifact. This counts existing metadata links and does not establish convergence or scientific acceptance.
- R4 object/result statuses, hashes, and source keys are copied; no manuscript claim, R4 record, value, or scientific status is changed.

## Build and validate

The builder refuses to overwrite output. Provide a local read-only copy of the pinned R4 database if building from a workstation; the default R4 path is the canonical Rockfish archive path.

```sh
python3 analysis/revision1_evidence_bridge_20261126/revision1_s4_s5_cell_source_links_r1/build_s4_s5_cell_source_links.py \
  --r4-db /path/to/migrationbench_r1_lineage_overlay_20261125_r4.sqlite \
  --output-db analysis/revision1_evidence_bridge_20261126/revision1_s4_s5_cell_source_links_r1/revision1_s4_s5_cell_source_links_r1.sqlite
```

The builder pins the claim TSV, R4 SQLite, SI source, both table TeX files, and the archived Overleaf capture manifest/comparison snapshot; verifies the archived SI blob identity without claiming current Overleaf state; validates the SI label/include links, row/column vocabulary and exact R4 composite keys; checks source database integrity; creates the SQLite atomically with mode `0600`; and records the resulting database hash in `snapshot_manifest.json`.

Run the read-only queries with SQLite `-readonly`:

```sh
sqlite3 -readonly analysis/revision1_evidence_bridge_20261126/revision1_s4_s5_cell_source_links_r1/revision1_s4_s5_cell_source_links_r1.sqlite < analysis/revision1_evidence_bridge_20261126/revision1_s4_s5_cell_source_links_r1/queries.sql
```

Verify the committed bundle with `shasum -a 256 -c analysis/revision1_evidence_bridge_20261126/revision1_s4_s5_cell_source_links_r1/SHA256SUMS`.

QS401 lists all 52 containment links. QS402 checks 28+24 rows, 52 unique cell and source-row keys, zero cell claim IDs and zero key conflicts. QS403 reports unchanged statuses. QS404 reports the 6 `OUTPUT` files and 12 S5 cells without output links. QS405 reports the two parent table claims and input pins. QS406 reports zero result-to-run links in the pinned R4 data. QS407 lists exact row/column/source keys and table source hashes. QS408 returns exact existing R4 `OUTPUT` artifact paths and hashes without copying payloads.
