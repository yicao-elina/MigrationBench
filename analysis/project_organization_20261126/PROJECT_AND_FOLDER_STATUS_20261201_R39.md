# Scratch16 root cleanup and hierarchy delta — R39

**Captured:** 2026-12-01T06:17:00Z. R39 records one narrowly scoped relocation from the Scratch16 project root and a fresh direct-child metadata snapshot. It updates the current-state view after R38; R1 and R2 inventories remain historical snapshots.

## Current project and repository layout

The logical hierarchy remains as shown in [R37](PROJECT_AND_FOLDER_STATUS_20261201_R37.md): canonical code roots `MigrationBench/` and `X-FORCE/`; separate data archives; independent model-training, NEB/DFT, MD, Scratch-Lmax1, intercalation, material-data, PolymerNetwork and tool workspaces. Current Git heads and sync receipts are in [R38](PROJECT_AND_FOLDER_STATUS_20261201_R38.md). No branches beyond `main` remain on either GitHub repository or either Scratch16 checkout.

The latest direct-child scan of `/scratch16/pclancy3/yi` found **106 regular files totaling 636,382,803 logical bytes**. This is a metadata path-sum, not allocated quota. The count is 108 in R1; two small broad cleanup helpers were moved without deletion:

| Original root file | Size | SHA-256 | Reason and current archive |
|---|---:|---|---|
| `0-rm_r.sh` | 1,502 B | `38d61ea772d2e9bc8c81d62cd8210741da9cc7fec70f5a5919e8aa2944c061c0` | Recursively deletes WFC/mixing-named files below several directory names relative to the current working directory; archived unexecuted at `MigrationBench_data_archive/storage_audits/root_script_archive_20261201_r1/0-rm_r.sh` |
| `clean_up.sh` | 655 B | `a7c32a4461b758ccd807f9d4bf49213622153bac9400e664deb70dfee64e2d26` | Interactively recursively removes all `out` directories below the current working directory; archived unexecuted at `MigrationBench_data_archive/storage_audits/root_script_archive_20261201_r1/clean_up.sh` |

The same-filesystem rename preserved their bytes, mode, and mtime after pre-move hash/size checks. The remote `RETIREMENT_RECEIPT.json` SHA-256 is `8d4649a03e6ab20dc9a6c6e7b42080b08b40597dc4a2a5e24e6063be6f67925c`; a review copy is in [`root_script_archive_r1/`](root_script_archive_r1/README.md). The scripts were not run and remain retained as audit evidence.

## Current row-level inventory

R2 refreshed the remaining paths at `2026-12-01T06:17:00.858847Z` with one direct-child-only `os.scandir`/`stat` pass. It did not recurse or read/hash the remaining payload contents. The row-level TSV and queryable SQLite snapshot are in [`scratch16_root_files_r2/`](scratch16_root_files_r2/README.md): 106 unique paths, 6 `mapped`, 52 `partial`, 5 `unmapped`, and 43 conservative `possible_active_use` holds. SQLite has matching 106-row / 636,382,803-byte snapshot totals, `quick_check=ok`, and zero foreign-key violations.

The four exact-SHA duplicates retained from R1 remain direct-root archive candidates: X-FORCE `MANIFEST.tsv`, `SHA256SUMS.txt`, and `archive_verification.json`, plus MigrationBench `compute_soap_pca.py`. They are still held pending direct-reference closure and a separate archive-retirement receipt. The large Git bundle, R container, PDOS output, six MSD/VACF exports, and workflow launchers remain held pending source/run mapping.

The `crsb2te3_basin_switch_20260924_inputs.tar.gz` was listed without extraction. Its members include an input manifest, package checksum list, job table, submit script, trajectories, periodic-path extxyz, and logs. It is a scientific input package and stays in place until it is matched against the sibling campaign runs and current consumers.

## SQL and evidence boundaries

The new R2 SQL snapshot is a cleanup/navigation layer for direct-root loose files. It is not the 778,675-row owned-root `/data` + `/scratch4` inventory, the immutable R17 scientific provenance catalog, or the incomplete Revision 1 claim/attempt matrix. Current MigrationBench `main` is `037f09614eb9f7dccb8fb959cb2e697c4ed2a174`; current X-FORCE `main` is `dcf4d7a7567481347b6aac0106aceacf6dfee8bb`. Both Scratch16 checkouts are clean on only `main`; see the R12 and X-FORCE R9 receipts under their respective `storage_audits/canonical_mainline_sync_20261201_*` folders.

No large scientific output or model was deleted or relocated in this delta. The only physical changes were two small script renames into the audit archive; all source bytes are retained and checksummed.
