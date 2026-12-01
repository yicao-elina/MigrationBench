# Scratch16 hierarchy and legacy Git bundle delta — R40

**Captured:** 2026-12-01T06:30:00Z. This delta records the new direct-root snapshot after two narrowly scoped archival moves and the topology audit of the large root-level MigrationBench bundle.

## Current project layout and canonical repositories

The project hierarchy remains as mapped in [R37](PROJECT_AND_FOLDER_STATUS_20261201_R37.md), with the current synchronization corrections in [R38](PROJECT_AND_FOLDER_STATUS_20261201_R38.md) and direct-root cleanup in [R39](PROJECT_AND_FOLDER_STATUS_20261201_R39.md). The single canonical Git roots remain `/scratch16/pclancy3/yi/MigrationBench` and `/scratch16/pclancy3/yi/X-FORCE`; their current checkpoints at the R40 inventory capture are MigrationBench `7130a878229c590ab642c085ed71599e17130379` and X-FORCE `dcf4d7a7567481347b6aac0106aceacf6dfee8bb`. Both Scratch16 checkouts are clean on only `main`; sync receipts are MB R13 and X-FORCE R9.

## Scratch16 direct root after cleanup

The direct-child metadata scan at `2026-12-01T06:30:00.603667Z` found **105 regular files / 380,040,354 logical bytes**. The row-level TSV and SQLite index are in [`scratch16_root_files_r3/`](scratch16_root_files_r3/README.md); query status totals are 6 mapped, 51 partial, 5 unmapped and 43 possible-active-use holds. SQLite stores no root payload hashes; `quick_check=ok`, FK violations 0, and row count/byte sum match the scan.

Since R1's 108 files / 636,384,960 B, the following items were moved within Scratch16 and retained:

| Artifact | Original location | Organized location | Disposition |
|---|---|---|---|
| Two broad cleanup helpers (`0-rm_r.sh`, `clean_up.sh`; total 2,157 B) | project root | `MigrationBench_data_archive/storage_audits/root_script_archive_20261201_r1/` | archived unchanged, not executed |
| `.migrationbench_unified_main_20261123.bundle` (256,342,449 B) | project root | `MigrationBench_data_archive/storage_audits/legacy_git_bundles_20261123_r1/` | archived unchanged pending selective history/evidence reconciliation |

Together these remove one large and two small loose files from the direct project root without deleting data. The recovery bundle SHA-256 is `784611677ab8c201e080618c5da271014a3297d6ba9509f455dc5467fafe82e6`; the retirement-script hashes and both move receipts are recorded in the linked archive package.

## Why the legacy bundle remains archived

Git verified the bundle's single `refs/heads/main` tip `8fd83b65676de7c35d1cc6fe646af017565e8a89`. Compared with current MB main at `7130a878`, it shares merge base `476ca161` but is divergent: 263 commits are unique to the bundle and 294 to current main. Endpoint trees differ at 10,781 paths: 10,195 current paths are absent from the bundle, 447 paths exist only in the bundle, and 139 differ. Replacing current main with that tip would discard current paths; a wholesale merge is unsafe.

The bundle-only history includes potentially useful scoped cleanup/audit snapshots, paper figures, SHAP/NEB evidence and 1 ns MACE records. The principal audit subtree has 442 additions, 16 modifications and 291 paths absent from current main. Some historical snapshots cover other users. They are not imported or rescanned under the current own-root-only scope. Keep the immutable bundle archived while a selective path-level comparison identifies own-root/manuscript evidence that merits a focused PR. Full topology and disposition are in [`legacy_git_bundle_r1/`](legacy_git_bundle_r1/README.md).

## Remaining direct-root holds

The root still contains 105 files. The 343 MB R 4.4.2 SIF remains the largest unresolved payload; its exact project/environment reference is not yet proven. The 33 MB PDOS file, six MSD/VACF exports, NEB/MACE launchers and basin-switch input tar remain held pending source-run mapping. Four exact-SHA duplicates (three X-FORCE sidecars and the MB SOAP/PCA script) remain root-level pending direct-reference closure. Current scheduler checks do not establish historic path use. No scientific status was changed.

The next owner-level decisions remain those listed in R36/R37: retention of 2,997 un-hashed intermediate MACE checkpoints and eight intercalation WFC restarts; retirement of three exact duplicate grouped-A2 MD paths after job/process checks; authoritative Overleaf version; handling of the dirty desktop copy; and whether the separate DUAL-X repository should be archived. The legacy bundle itself is not a decision to merge wholesale; it is retained while we map selectable evidence from the user-owned project scope.
