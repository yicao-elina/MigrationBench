# Rockfish hierarchy synchronization delta — R38

**Captured:** 2026-12-01T06:08:49Z. R38 closes the post-R37 synchronization loop for both canonical repositories and records the current cross-project pointer.

## Canonical repositories

| Repository | GitHub `main` | Scratch16 checkout | Branch state | Receipt |
|---|---|---|---|---|
| MigrationBench | `5be80df0acd8166358deb04759ee2231205181d8` (PR #66) | same commit, clean | only `main` | `MigrationBench_data_archive/storage_audits/canonical_mainline_sync_20261201_r11/ROCKFISH_SYNC_RECEIPT.json` |
| X-FORCE / DUAL-X | `dcf4d7a7567481347b6aac0106aceacf6dfee8bb` (PR #23) | same commit, clean | only `main` | `X-FORCE_data_archive/storage_audits/canonical_mainline_sync_20261201_r9/ROCKFISH_SYNC_RECEIPT.json` |

Both PRs passed their configured checks and their topic branches were deleted after merge. Updates used verified incremental Git bundles with the previous main commits as prerequisites and `git merge --ff-only`; no checkout content was copied over files. The R37 map and its 108-row inventory are present in MigrationBench main. R37's source-head table records the pre-PR #66 state captured before the merge; R11 is the final current-head and artifact-hash receipt.

## Current hierarchy and query entry point

Use [R37](PROJECT_AND_FOLDER_STATUS_20261201_R37.md) for the project-level folder map and current detailed holds. The two code repositories and their separate data archives are the only canonical code/archive roots; dated campaign directories remain independent scientific workspaces. The root's 108 regular files have an additive row-level TSV and SQLite status index at [`scratch16_root_files_r1/`](scratch16_root_files_r1/README.md). It records 6 mapped, 52 partial, 7 unmapped and 43 possible-active-use holds. The snapshot is metadata-only: 636,384,960 logical bytes, no payload hash, no science-status inference. Remote receipt R11 verifies the TSV and SQLite SHA-256, 108 rows, matching byte sum, `quick_check=ok`, and zero foreign-key violations.

The 4 exact-SHA duplicate files (three X-FORCE archive control sidecars and one MigrationBench SOAP/PCA script) remain at the root pending path-reference closure and a separate archive-retirement receipt. The 256 MB Git bundle, 343 MB container image, QE/PDOS item, basin-switch tar, six MSD/VACF exports and unmapped scripts remain held. No `/scratch16` payload was moved or deleted during R1/R37/R38.

## MigrationBench → DUAL-X reuse pointer

X-FORCE PR #23 refreshed its current MigrationBench pin to `5be80df0` and merged the R11 Scratch16 receipt location into:

- `xforce/docs/revision1_dualx/MB_REUSE_AND_DIAGNOSTIC_LOOP.md`
- `xforce/reproducibility/revision1_dualx_20261123/external_evidence/v3/MIGRATIONBENCH_MATRIX_REUSE_GUIDE.md`

Historical extracts remain pinned to their original commits. The guide now distinguishes the submitted 15×8 / 120-record slice, the sparse 41×16 catalog with 110 coverage rows, the 639-row claim inventory, and the DUAL-X 23×18 design with 80 run records. The current attempt-linked MigrationBench matrix remains incomplete: 313 claim rows are `MISSING`, 313 are `PARTIAL`, and 13 are `TRACEABLE`. Exact-checkpoint matches remain partial, and there is no established active-learning gain. R38 improves discoverability and current-main alignment; it does not promote evidence status or complete missing source lineage.

## Authorized inventory scope

This update concerns `/scratch16/pclancy3/yi` and its two canonical checkouts only. The current `/data/pclancy3/yi` and `/scratch4/pclancy3/yi` exact-owner metadata snapshots remain those cited in R36/R33; no other owner's directory was scanned.
