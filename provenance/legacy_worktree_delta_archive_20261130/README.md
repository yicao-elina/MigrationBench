# Legacy worktree delta archive map (2026-11-30)

This record links preserved, previously unmapped project and audit components from local MigrationBench commit `8fd83b65676de7c35d1cc6fe646af017565e8a89` to the owner-scoped Rockfish archive and additive provenance catalog snapshot. The archive preserves source-relative paths and original bytes. It does not upgrade scientific status or establish manuscript authority.

## Rockfish archive components

Root: `/scratch16/pclancy3/yi/MigrationBench_data_archive/legacy_worktree_deltas_20261130/`

| Component | Source-relative tree | Files | Payload bytes | Manifest SHA-256 |
|---|---|---:|---:|---|
| MD/NEB owner-root deltas | `md_path_search/` | 529 | 130,860,188 | `c3c94156ce5d15522ef933a5cab3aba9fb3b91da57e4570f6f047e9ac1363798` |
| Local Revision 1 manuscript variant | `paper_revision1_local_8fd83b6/paper/revision1/` | 41 | 3,796,599 | `2919017aa83b9acd472bc2c362fd07d7a9df0952ab1386f6d1a903e1b312cf35` |
| Compact NEB and SHAP files | `raw_compact_local_8fd83b6/data/raw_compact/revision1/` | 20 | 126,723 | `9da99694b120c6d278d46b6ccdd93586b99af7ee7976422585bc2997ad81529a` |

Each component contains its own `COMPARISON_MANIFEST.jsonl`, README, and archive receipt. The MD archive contains 529 files missing or size-mismatched at their `/data/pclancy3/yi/.../md_path_search` counterparts. For example, the local 99,186,961-byte `phase2_smd` trajectory is kept as a separate archive file because its existing `/data` path contains a distinct 321,887,566-byte file; `/data` was not overwritten. The compact bundle contains 19 NEB files plus one SHAP trajectory prediction table. It retains two distinct `1-7` output pairs instead of deduplicating them.

The manuscript subtree is labeled `UNVERIFIED_LOCAL_VARIANT`. Its `sn-article-final.tex` and `sn-article-SI.tex` differ from both the Overleaf-export sync commit `334260cdda3869d55999081cd610b34bfba53257` and earlier GitHub candidate `51cb06f71732e46cd10eb92cee1f0c5f8f4833c9`. The local `8fd83b6` snapshot has no verified submission receipt or Overleaf export provenance. See its Rockfish README and comparison manifest; do not replace canonical manuscript sources with it.

## SQL catalog snapshot

R17 is an additive chain; prior snapshots remain unchanged.

- Snapshot: `/scratch16/pclancy3/yi/MigrationBench_data_archive/provenance_catalog_snapshots/20261130_legacy_delta_r13/provenance_catalog_20261130_r13.sqlite`
- SHA-256: `99f85a2c07dee7d8674fae440b28302ffd6059b4f377e1fa5d9169af27c2280e`
- Size: 4,035,784,704 bytes; `quick_check=ok`; foreign-key violations: 0
- Registered locations: 590 (529 MD/NEB, 41 manuscript, 20 compact)
- New artifact rows: 536 across the R12→R13 chain; paths with hashes already in the parent were linked to those artifacts.
- R13 manifest: `provenance_catalog_snapshots/20261130_legacy_delta_r13/DB_SNAPSHOT_MANIFEST.json`

The evidence remains `PROVENANCE_PARTIAL`. Catalog membership means the path, size, and SHA-256 are mapped; it does not imply scientific acceptance, manuscript submission, or complete model/job/run lineage.

R15 adds the remaining owner-scoped candidate/restart audit metadata and paths for two exact existing refresh archives. It adds 12 locations (10 archived source files + 2 exact existing Rockfish copies) and 12 artifact rows; `quick_check=ok`; foreign-key violations: 0.

- R15: `/scratch16/pclancy3/yi/MigrationBench_data_archive/provenance_catalog_snapshots/20261130_legacy_delta_r15/provenance_catalog_20261130_r15.sqlite`
- R15 SHA-256: `c7df1477823b69913d23faf1d5d10b46a3360d463237cd0c6d3db1306901eda1`; size: 4,037,914,624 bytes
- R15 manifest: `provenance_catalog_snapshots/20261130_legacy_delta_r15/DB_SNAPSHOT_MANIFEST.json`; receipt: `legacy_worktree_deltas_20261130/R15_IMPORT_RECEIPT.json`.
- The original local clean-up candidate list and Scratch16 restart-name inventory are preserved under `owner_scoped_remainder_20261130/`, alongside source code and six nested Git-candidate metadata files.

Run [`archive_query.sql`](archive_query.sql) against R17 to retrieve the mapped paths, hashes, status, and manifest-source registry records.

## Additional source-root coverage (R14)

The R14 catalog extends R13 without changing it. The previously reported 581 nonexact scientific/data outputs divide exactly into 529 files (130,860,188 B) archived in the first MD package and 52 files (1,262,179 B) included in the residual package. All 581 paths and hashes are represented; zero remain unmatched. The additional residual bundle also preserves 232 other code/configuration/test/diagnostic files and zero-byte placeholders. It also maps the 1,750 exact files (13,705,876 bytes) that remain at the original `/data/pclancy3/yi/.../md_path_search` source path, and archives the 284 residual local code/configuration/test/diagnostic files plus 9 root-level `data/processed` files. The metadata-only source-root manifest records all exact hashes; those 1,750 files were re-hashed in place on Rockfish before registration. The 284 residual files (1,991,547 B) and 9 processed files (33,453 B) are separately preserved under the same dated archive root.

- R14: `/scratch16/pclancy3/yi/MigrationBench_data_archive/provenance_catalog_snapshots/20261130_legacy_delta_r14/provenance_catalog_20261130_r14.sqlite`
- SHA-256: `b75f10423449b761e6fd1fffe0c06ee3852f051b77b337c6aa4d848852347546`; size: 4,037,894,144 bytes
- R14 adds 2,043 storage-path mappings (1,750 `/data`, 284 residual archive, 9 processed archive), 1,882 new artifact rows, and 10 links to existing hashes. `quick_check=ok`; foreign-key violations: 0.
- Across these packages, R14 maps 2,633 local project paths: 590 prior archive paths plus the 2,043 additions.


R16 archives the final seven owner-scoped files from the local `revision1_large_file_review_20261122/` package plus its capture utility (7 payload files, 38,094 bytes). The review is limited to `/scratch16/pclancy3/yi/revision1_migrationbench_runs`. It documents a historical 574-file over-500-MB disposition gap as unresolved; the archived review is not a deletion receipt and does not attribute the historical disappearance to this cleanup. The R16 source manifest SHA-256 is `7145e512a67a3c0edd6f2bc149b3efe640abc4fafebe20f054e9a80de81bc431`.

- R16: `/scratch16/pclancy3/yi/MigrationBench_data_archive/provenance_catalog_snapshots/20261130_legacy_delta_r16/provenance_catalog_20261130_r16.sqlite`
- R16 SHA-256: `157fd263c39e3bbbbd0a2e65c68cd929daaadfc9a1e90eed102fc5d7cbe9ec33`; size: 4,037,922,816 bytes
- R16 adds 7 storage-path mappings and 4 artifact rows; `quick_check=ok`; foreign-key violations: 0. See `DB_SNAPSHOT_MANIFEST.json` and `R16_IMPORT_RECEIPT.json` beside the snapshot.
- The 581 nonexact scientific/data outputs are exactly mapped: 529 files (130,860,188 B) in the initial package and 52 files (1,262,179 B) in the residual package; zero remain unmapped.

Run [`archive_query.sql`](archive_query.sql) against R17 to retrieve the mapped paths, hashes, status, and manifest-source registry records. The paper subtree remains an `UNVERIFIED_LOCAL_VARIANT`; no canonical manuscript was rewritten.

## Figure 1 R06 rerun outputs (R17)

The canonical-consolidation worktree at `8f0f3c58f9dbcc94d4eb351d3a9f52f6e0cdb712` contained an ignored `Fig1_overview/rerun_output/fig1b/` directory. Its tracked `evidence/Fig1_a-c.json` records the PDF hash below and a 100-dpi pixel comparison against the R06 PDF with zero differing pixels. We archived the exact rerun PDF and SVG. The PNG is omitted because its hash already matches the R06 PNG in current main. These are generated reproduction outputs, not replacements for the submitted Canva composition or scientific claims.

Archive root: `/scratch16/pclancy3/yi/MigrationBench_data_archive/legacy_worktree_deltas_20261130/fig1_r06_rerun_output_20261130/`. The source manifest SHA-256 is `ae5ff2c38ff9e468ec936b6bbb100540956914725bd66d18fba75f1527613c05`; the receipt records source commit, evidence-manifest hash, source paths, payload sizes, and exact hashes.

| Source-relative path | Bytes | SHA-256 |
|---|---:|---|
| `release/revision1_submitted_20261110/items/main/Fig1_overview/rerun_output/fig1b/figure01a_clean_raw_pca.pdf` | 346,634 | `22e59bb2001bf80e1d8104bbb845c42bd1df0b928b1fd95261a92a98158f3a38` |
| `release/revision1_submitted_20261110/items/main/Fig1_overview/rerun_output/fig1b/figure01a_clean_raw_pca.svg` | 1,509,445 | `3610ad396ca06abf1f6510859e0ab5099adf720dc7043510f0760479226c71b0` |

- R17: `/scratch16/pclancy3/yi/MigrationBench_data_archive/provenance_catalog_snapshots/20261130_legacy_delta_r17/provenance_catalog_20261130_r17.sqlite`
- R17 SHA-256: `58391ca6240ede9d7683e74053a48447c15714c6bcdd43a55367e109bdd610e1`; size: 4,037,926,912 bytes
- R17 adds 2 locations and 2 artifact rows; `quick_check=ok`; foreign-key violations: 0. See its `DB_SNAPSHOT_MANIFEST.json` and `R17_IMPORT_RECEIPT.json`.

The paper subtree remains an `UNVERIFIED_LOCAL_VARIANT`; no canonical manuscript was rewritten.
