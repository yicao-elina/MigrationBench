# Rockfish project and folder map

This bundle covers only the user's personal Rockfish roots:

- `/data/pclancy3/yi`
- `/scratch4/pclancy3/yi`
- `/scratch16/pclancy3/yi`

No other users' directory trees were scanned. Start with the [R41 hierarchy and environment delta](PROJECT_AND_FOLDER_STATUS_20261201_R41.md) for the current 104-file direct-root snapshot and archived SIF. [R40](PROJECT_AND_FOLDER_STATUS_20261201_R40.md) records the divergent bundle move and history boundary; [R39](PROJECT_AND_FOLDER_STATUS_20261201_R39.md) records the two cleanup-script moves; [R38](PROJECT_AND_FOLDER_STATUS_20261201_R38.md) has the canonical GitHub/Scratch16 heads and cross-project reuse pointer; [R37](PROJECT_AND_FOLDER_STATUS_20261201_R37.md) preserves the original 108-file snapshot and hierarchy; [R36](PROJECT_AND_FOLDER_STATUS_20261201_R36.md) retains the broader project/SQL hierarchy, DUAL-X workspace map, and cleanup/science boundaries. [R33](PROJECT_AND_FOLDER_STATUS_20261201_R33.md) has the exact-owner `/data` and `/scratch4` inventory; [R32](PROJECT_AND_FOLDER_STATUS_20261201_R32.md) and [R31](PROJECT_AND_FOLDER_STATUS_20261201_R31.md) remain historical deltas; [R30](PROJECT_AND_FOLDER_STATUS_20261201_R30.md) remains the dated recursive inventory baseline. See [Scratch16 root inventory R4](scratch16_root_files_r4/README.md) for the current 104-row SQL index.

## Canonical Scratch16 layout (R33 historical detail)

```text
/scratch16/pclancy3/yi/
  MigrationBench/               canonical Git repository, main
  MigrationBench_data_archive/  campaign data, model files, provenance snapshots, audits
  X-FORCE/                      canonical Git repository, main
  X-FORCE_data_archive/         Paper 1, DUAL-X, and X-FORCE payloads and SQL indexes
```

As verified on Rockfish 2026-12-01, the canonical checkouts are synchronized to GitHub `main`: MigrationBench `bceb342aa538d557549f1409c00fb1cac60daecf` and X-FORCE `8e7be2d461152a3c2bfcc7a6a2a3c86fd482f18b`. Each checkout is clean and has only its local `main` branch. The R30 project map, R31 delta, current R32 map, and QMB08 evidence query are included in MigrationBench `main`; X-FORCE consumes the same QMB08 contract while preserving its own evidence snapshots. The separate DUAL-X Safe-core source PR was closed as superseded after its evidence was imported and mapped into X-FORCE.

Git holds code, schemas, compact manifests, queries, reports, and reviewable figures. Large runs, trajectories, model weights, hidden-state arrays, and immutable catalog snapshots stay in the personal Scratch16 archives and are linked by path and SHA-256 where verified.

## Snapshot boundary

The recursive R2 inventory is a sequential metadata-only snapshot from 2026-11-30 15:40:39–16:04:37 UTC, not a live or atomic listing. Later archive additions have their own manifests and are shown as dated deltas in R30. The 574-file historical large-file disposition gap has no preserved path list and remains unresolved. The 23-model × 18-task, 414-cell design belongs to DUAL-X v14; it is not a complete MigrationBench result matrix.

The active desktop workspace at `/Users/alina/Documents/ChatGPT/Wiley-MigrationBench` remains a separate dirty `master` working copy and was not staged or deleted. Its status and the author decisions needed to reconcile it and the live Overleaf source are recorded in R30.
