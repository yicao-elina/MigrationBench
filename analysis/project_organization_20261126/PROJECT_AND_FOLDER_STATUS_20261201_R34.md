# Rockfish project and folder map — R34 consolidation delta

**Baseline:** [R33 project and folder map](PROJECT_AND_FOLDER_STATUS_20261201_R33.md). **Captured:** after MigrationBench PR #60 and X-FORCE PR #19 merged on 2026-12-01. The two Git repositories and the two archive roots remain distinct; campaign workspaces remain linked by catalog IDs, manifests, hashes and read-only SQL.

## Current mainline status

| Canonical checkout | Current GitHub `main` at this checkpoint | Scratch16 state | Branch inventory |
|---|---|---|---|
| `/scratch16/pclancy3/yi/MigrationBench` | `d5334a3355310186f6529d2429fe9331c2c600f7` (PR #60) | Clean `main...origin/main`; fast-forward from `2e2bff58`; receipt in `MigrationBench_data_archive/storage_audits/canonical_mainline_sync_20261201_r5/ROCKFISH_SYNC_RECEIPT.json` | only `main` |
| `/scratch16/pclancy3/yi/X-FORCE` | `1b43045bd85cfc61828fd76f6c6d6bb709eb92c9` (PR #19) | Clean `main...origin/main`; fast-forward from `d0820c1` using verified Git bundle; receipt in `X-FORCE_data_archive/storage_audits/canonical_mainline_sync_20261201_r5/ROCKFISH_SYNC_RECEIPT.json` | only `main` |

GitHub reports only `main` and no open PRs in either repository at this checkpoint. The R33 map was committed in MigrationBench #60; the X-FORCE reuse guide now points to MigrationBench #60's merged `main` while keeping its older immutable evidence snapshots pinned to their original source commits. The Desktop `Wiley-MigrationBench` worktree remains a separate local copy and is not a Scratch16 branch.

## Owned-root metadata sidecar transfer reconciliation

The authoritative filesystem metadata database remains separate from the scientific provenance catalog R17:

`/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/owned_roots_metadata_refresh_20261201/final_20261201_r4/`

R4 contains two exact-root snapshots (`/data/pclancy3/yi`, `/scratch4/pclancy3/yi`), 778,675 path rows, `content_hash_scope=NONE`, SQLite `quick_check=ok`, zero foreign-key violations, all 13 manifest entries verified, and a mode-`0600` database with SHA-256 `7b02b8e3e64d67d40d4c21731d3317babbc7a4fef23af0dcd8bf7ed88738568a`.

The transfer archive now has one preserved complete legacy-schema bundle (R1) and the current R4 bundle. A delayed R1 copy completed after its initial transfer check; its final manifest and SQLite integrity check passed, and its reconciliation note records the corrected state. R2 was an exact duplicate of R1 across all 14 files; the duplicate copy (400,347,699 B) was removed. The R3 partial inventory stream (5,079,040 B) was also removed while its incomplete-transfer marker was retained. The itemized checksums and outcomes are in:

`/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/owned_roots_metadata_refresh_20261201/TRANSFER_CLEANUP_RECEIPT_20261201_R1.json`

Total duplicate/incomplete transfer data removed: **405,426,739 logical bytes**. The actual user data roots `/data/pclancy3/yi` and `/scratch4/pclancy3/yi` were not changed by these transfer cleanups. No other-owner paths were scanned.

## Folder/project organization and science boundary

The R33 diagram remains the current hierarchy: two canonical Git source roots plus two project-specific data archives at the top; linked campaign/material/pilot directories stay independent until physical move and provenance updates are evidenced. The depth-limited Scratch16 hierarchy and QH01–QH05 navigation query remain useful for locating direct project folders; they are not a scientific-completeness score. The date-stamped `intercalation_r0r1_20261130/` remains active in place; 108 direct-child sidecar files remain held pending path/reference mapping; the eight DUAL-X workspaces still need one aggregate manifest.

MigrationBench QMB08 and X-FORCE's current reuse guide expose the submitted 15×8 Figure 5 slice by exact checkpoint SHA. This is a useful, auditable reuse bridge, but the full attempt-linked MigrationBench task matrix, all-panel claim-to-evidence links, and a DUAL-X root-level campaign rollup remain incomplete. No active-learning improvement or stable cross-run failure-detection gain is established. The manuscript source boundary and scientific audit findings in R33 remain unchanged.

## Decisions that block broader retirement or source reconciliation

1. Retention of 2,997 unhashed intermediate cross-element MACE checkpoints (889.5 GB logical).
2. Retention/restart policy for eight intercalation WFC files (~38.9 GB).
3. Whether to retire three exact archive-duplicate grouped-A2 MD source paths (1.78 GB). The archive match, completed-run status and current Slurm WorkDir check pass; the residual gap is a job or process launched elsewhere opening those exact paths.
4. Which submitted or exported Overleaf snapshot is authoritative; live tip is still unverified.
5. Whether the separate dirty desktop MigrationBench copy should remain separate or be mapped selectively after its diff is reviewed.

