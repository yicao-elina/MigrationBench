# Canonical MigrationBench / DUAL-X mainline sync — R43

**Captured:** 2026-12-01 07:23 UTC. This is a small follow-on to R42; it adds no new filesystem scan and makes no data movement or science-status change.

## Canonical repository heads

| Project | GitHub `main` | Scratch16 checkout | Branch / working tree | Sync receipt |
|---|---|---|---|---|
| MigrationBench | `4592fe4fa2d1a028c456f2501e490c4182907b9a` (PR #72) | `/scratch16/pclancy3/yi/MigrationBench` | `main` only; clean | `MigrationBench_data_archive/storage_audits/canonical_mainline_sync_20261201_r17/ROCKFISH_SYNC_RECEIPT.json` |
| X-FORCE / DUAL-X | `a532d9a1338dac85ad48215ffae5efe68cd36e43` (PR #24) | `/scratch16/pclancy3/yi/X-FORCE` | `main` only; clean | `X-FORCE_data_archive/storage_audits/canonical_mainline_sync_20261201_r10/ROCKFISH_SYNC_RECEIPT.json` |

Both syncs used verified incremental Git bundles and fast-forward-only updates. GitHub has no open PRs in either repository after #72 and #24 merged, and their topic branches were deleted. The PR #72 hierarchy map remains [R42](PROJECT_AND_FOLDER_STATUS_20261201_R42.md); the 104-file Scratch16 root index remains R4. These receipts make the two Scratch16 checkouts the sole canonical project repositories. Campaign output roots and `_data_archive` folders remain separate from Git.

X-FORCE now points to MB R17/R42 for *current source location and organization*. Its imported v1/v2 evidence extracts and results SQLite v14 still cite their own historical MB commits and hashes; that is intentional and must not be rewritten as though those frozen rows were rebuilt from the latest source.

## What changed since R42

- MigrationBench PR #72 merged the exact-path live Overleaf comparison and three-root folder map, then Scratch16 advanced from R16 to R17.
- X-FORCE PR #24 refreshed the MB source pin to R17/R42, recorded the Overleaf figure-version difference, then Scratch16 advanced from R9 to R10.
- No new scan, payload hash sweep, cleanup, or scientific reclassification occurred.

## Current source/reuse boundary

The current Overleaf `main` is pinned at `de5adab0f53f0161878d12eb87a7b58b9196a8d4`. Main text, SI and response remain identical to the submitted release; one Fig. 5 PDF uses a different label/title. R42's QOL01–QOL05 index preserves the source comparison. Neither repository chooses which figure is publication authority; its input table, protocol and render lineage need reconciliation.

MigrationBench has a submitted 15 × 8 figure-task slice (120 finite records), not a complete task matrix. DUAL-X has a 23 × 18 design grid (414 cells) and 80 recorded runs. Exact checkpoint hashes and explicit task/protocol mappings remain required to reuse results; design cells do not count as completed measurements, and no active-learning gain has been measured.

## Scope

This update covers only the user's three Rockfish trees: `/data/pclancy3/yi`, `/scratch4/pclancy3/yi`, and `/scratch16/pclancy3/yi`. Use R42 for their folder/SQL structure, cleanup decisions, data hierarchy and live Overleaf source comparison. This R43 file records only the current Git sync heads and cross-project pointer status.
