# Rockfish project and folder map

This bundle covers only the user's personal Rockfish roots:

- `/data/pclancy3/yi`
- `/scratch4/pclancy3/yi`
- `/scratch16/pclancy3/yi`

No other users' directory trees were scanned. Start with the [R31 project and folder map](PROJECT_AND_FOLDER_STATUS_20261201_R31.md) for the post-R2 Scratch16 additions, intercalation audit hierarchy, cross-element checkpoint boundary, and completed read-only MD path-search audit. The [R30 project and storage map](PROJECT_AND_FOLDER_STATUS_20261201_R30.md) remains the dated recursive inventory baseline. The [R2 Git sync receipt](ROCKFISH_CANONICAL_GIT_SYNC_20261201_R2.md) records both current canonical checkout heads, bundle hashes, and the temporary-tool cleanup; the [R1 Git sync receipt](ROCKFISH_CANONICAL_GIT_SYNC_20261201.md) retains the earlier ref and dangling-commit audit. The [R2 direct-child map](scratch16_top_level_r2/README.md) contains metadata and classification for the 329 direct children present at that snapshot; it does not include the three later Scratch16 additions described in R31.

## Canonical Scratch16 layout

```text
/scratch16/pclancy3/yi/
  MigrationBench/               canonical Git repository, main
  MigrationBench_data_archive/  campaign data, model files, provenance snapshots, audits
  X-FORCE/                      canonical Git repository, main
  X-FORCE_data_archive/         Paper 1, DUAL-X, and X-FORCE payloads and SQL indexes
```

As verified on 2026-12-01, the canonical Scratch16 checkouts are synchronized to GitHub `main`: MigrationBench `eb50cc99cb55fc191248218ab6df479ad881e2e0` and X-FORCE `47fa8fd825a426daf75c906059644803cce0275e`. Each canonical checkout is clean and has only its `main` branch. The R30 project map and R31 additions are included in MigrationBench `main`; the separate DUAL-X Safe-core source PR was closed as superseded after its evidence was imported and mapped into X-FORCE. R31 is the current directory-map entry point; R30 remains the dated recursive-inventory baseline, not a live inventory.

Git holds code, schemas, compact manifests, queries, reports, and reviewable figures. Large runs, trajectories, model weights, hidden-state arrays, and immutable catalog snapshots stay in the personal Scratch16 archives and are linked by path and SHA-256 where verified.

## Snapshot boundary

The recursive R2 inventory is a sequential metadata-only snapshot from 2026-11-30 15:40:39–16:04:37 UTC, not a live or atomic listing. Later archive additions have their own manifests and are shown as dated deltas in R30. The 574-file historical large-file disposition gap has no preserved path list and remains unresolved. The 23-model × 18-task, 414-cell design belongs to DUAL-X v14; it is not a complete MigrationBench result matrix.

The active desktop workspace at `/Users/alina/Documents/ChatGPT/Wiley-MigrationBench` remains a separate dirty `master` working copy and was not staged or deleted. Its status and the author decisions needed to reconcile it and the live Overleaf source are recorded in R30.
