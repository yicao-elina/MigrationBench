# Rockfish project and folder map

This bundle covers only the user's personal Rockfish roots:

- `/data/pclancy3/yi`
- `/scratch4/pclancy3/yi`
- `/scratch16/pclancy3/yi`

No other users' directory trees were scanned. Start with [R52](PROJECT_AND_FOLDER_STATUS_20261201_R52.md) for evidence coverage, manuscript/Overleaf trace gaps, SQL architecture and active-learning limits. Use [R50](PROJECT_AND_FOLDER_STATUS_20261201_R50.md) for the fresh three-root inventory, current two-repository heads, Scratch16 hierarchy, legacy checkout map and cleanup decisions. The linked [inventory R2 package](scoped_personal_inventory_20261201_r2/README.md) includes root-level totals and query SQL. The [legacy checkout comparison R50](legacy_workspace_reconciliation_r50/README.md) inventories all expanded paths against current GitHub main. Use [R49](PROJECT_AND_FOLDER_STATUS_20261201_R49.md) for the manuscript-source correction and claim/Figure 5 SQL bridge; [R48](PROJECT_AND_FOLDER_STATUS_20261201_R48.md) records the prior mainline sync. Use [R47](PROJECT_AND_FOLDER_STATUS_20261201_R47.md) for exact MACE/WFC retention evidence and grouped-A2 cleanup history; R49 narrows its Figure 5 finding. Use [R46](PROJECT_AND_FOLDER_STATUS_20261201_R46.md) for the earlier project map and SQL layers, R45 for the five-checkout map and Task3 tree comparison, R44 for nested `/data` rollups and dirty desktop groups, R43 for its at-capture heads/receipts, and R42 for the three-root map, SQL layers, Overleaf capture, desktop boundary and decisions. R42 incorporates R41's 104-file direct-root inventory and archive receipts; R41 remains the dated SIF relocation delta, and R40–R37 preserve earlier snapshots. R36 retains SQL-layer definitions, the DUAL-X workspace map, and exact-owner `/data` and `/scratch4` baseline. See [Scratch16 root inventory R4](scratch16_root_files_r4/README.md) for the 104-row SQL index and [the live Overleaf source capture R4](../revision1_evidence_bridge_20261126/claim_matrix_r4_overleaf_live/README.md) for the 3,303-path manuscript comparison.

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
