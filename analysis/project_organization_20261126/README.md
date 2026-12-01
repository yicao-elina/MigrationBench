# Rockfish project and folder map

This bundle covers only the user's personal Rockfish roots:

- `/data/pclancy3/yi`
- `/scratch4/pclancy3/yi`
- `/scratch16/pclancy3/yi`

No other users' directory trees were scanned. Start with [R43](PROJECT_AND_FOLDER_STATUS_20261201_R43.md) for current MigrationBench/X-FORCE main heads and Scratch16 R17/R10 sync receipts. Use [R42](PROJECT_AND_FOLDER_STATUS_20261201_R42.md) for the three-root project map, SQL layers, live Overleaf source capture, desktop-copy boundary, and grouped decision list. R42 incorporates R41's 104-file direct-root inventory and archive receipts; [R41](PROJECT_AND_FOLDER_STATUS_20261201_R41.md) remains the dated SIF relocation delta, and [R40](PROJECT_AND_FOLDER_STATUS_20261201_R40.md), [R39](PROJECT_AND_FOLDER_STATUS_20261201_R39.md), [R38](PROJECT_AND_FOLDER_STATUS_20261201_R38.md), and [R37](PROJECT_AND_FOLDER_STATUS_20261201_R37.md) preserve prior append-only hierarchy/sync snapshots. [R36](PROJECT_AND_FOLDER_STATUS_20261201_R36.md) retains the SQL-layer definitions, DUAL-X workspace map, exact-owner `/data` and `/scratch4` baseline and cleanup/science boundaries. [R33](PROJECT_AND_FOLDER_STATUS_20261201_R33.md), [R32](PROJECT_AND_FOLDER_STATUS_20261201_R32.md), [R31](PROJECT_AND_FOLDER_STATUS_20261201_R31.md), and [R30](PROJECT_AND_FOLDER_STATUS_20261201_R30.md) are historical inventory deltas. See [Scratch16 root inventory R4](scratch16_root_files_r4/README.md) for the 104-row SQL index and [the live Overleaf source capture R4](../revision1_evidence_bridge_20261126/claim_matrix_r4_overleaf_live/README.md) for the 3,303-path manuscript comparison.

## Canonical Scratch16 layout (historical detail)

```text
/scratch16/pclancy3/yi/
  MigrationBench/               canonical Git repository, main
  MigrationBench_data_archive/  campaign data, model files, provenance snapshots, audits
  X-FORCE/                      canonical Git repository, main
  X-FORCE_data_archive/         Paper 1, DUAL-X, and X-FORCE payloads and SQL indexes
```

This block records the historical R33 heads only. For the current verified GitHub/Scratch16 heads and sync receipts, use [R42](PROJECT_AND_FOLDER_STATUS_20261201_R42.md): MigrationBench `129b2c1e1ee9d293a46f3e59d7dd89dd4b5f8968` and X-FORCE `dcf4d7a7567481347b6aac0106aceacf6dfee8bb`. Both canonical checkouts are clean on their sole `main` branches.

Git holds code, schemas, compact manifests, queries, reports, and reviewable figures. Large runs, trajectories, model weights, hidden-state arrays, and immutable catalog snapshots stay in the personal Scratch16 archives and are linked by path and SHA-256 where verified.

## Snapshot boundary

The recursive R2 inventory is a sequential metadata-only snapshot from 2026-11-30 15:40:39–16:04:37 UTC, not a live or atomic listing. Later archive additions have their own manifests and are shown as dated deltas in R30. The 574-file historical large-file disposition gap has no preserved path list and remains unresolved. The 23-model × 18-task, 414-cell design belongs to DUAL-X v14; it is not a complete MigrationBench result matrix.

The separate dirty desktop copy and latest Overleaf source are mapped in R42. The old worktree remains untouched pending selective file-level reconciliation; the live Overleaf tree and the submitted release remain pinned as separate source versions.
