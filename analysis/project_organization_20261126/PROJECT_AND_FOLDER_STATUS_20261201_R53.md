# Project and folder status — R53

**Captured:** 2026-12-01 UTC. **Scope:** only the user's `/data/pclancy3/yi`, `/scratch4/pclancy3/yi`, and `/scratch16/pclancy3/yi`, plus the two canonical repositories and their directly relevant evidence packages. No sibling-owner trees were scanned.

## Canonical repository state

| Project | Canonical path | GitHub/Scratch16 `main` | Tree | State |
|---|---|---|---|---|
| MigrationBench | `/scratch16/pclancy3/yi/MigrationBench` | `310f6e632b2b90900cc2b9c87d66db36a083a204` | `7350bef0f85e36fcec7652c9eec85fcc37888258` | clean; sole local branch `main` |
| X-FORCE / DUAL-X | `/scratch16/pclancy3/yi/X-FORCE` | `0088259125e76148291e109f027a50287a96cd4f` | `46d2c0fb3b7ae959755002d88564293444b444f1` | clean; sole local branch `main` |

X-FORCE PR #30 merged after its guardrails check passed. The new workspace SQL package is in both GitHub `main` and the Scratch16 checkout. The [sync receipt](canonical_mainline_sync_20261201_r12_xforce/ROCKFISH_SYNC_RECEIPT_R12.json) and bundle are in `/scratch16/pclancy3/yi/X-FORCE_data_archive/storage_audits/canonical_mainline_sync_20261201_r12/`. MigrationBench and X-FORCE each have one canonical main checkout on Scratch16. The user-facing desktop legacy clone remains a separately preserved, unmigrated workspace; it is not a canonical repository.

## Project and folder hierarchy

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                  canonical paper, source, figure, schema, SQL and compact evidence repo
├── MigrationBench_data_archive/     MB campaigns, raw inputs, checkpoints, trajectories, DB snapshots, receipts
│   ├── campaigns/                   grouped campaign payloads; cross-element seeds now live here
│   ├── revision1_*_snapshots/       dated result, attempt, claim and inventory snapshots
│   ├── provenance_catalog_snapshots/ immutable central catalog history
│   └── storage_audits/              inventory, cleanup and Git bundle receipts
├── X-FORCE/                         canonical DUAL-X code, manuscript claims, SQL and MB pointers
├── X-FORCE_data_archive/            DUAL-X payloads, source DBs, models and synchronization receipts
│   └── sqlite_sources/              separately pinned source-native result snapshots
├── dualx_al_20261129/               ws1-ws8 campaign workspaces; ws6 absent; remains at source root
├── intercalation_*_20261130/        recent QE/NEB pilot and WFC evidence; current use unresolved
├── neb_data_infra/                  separate NEB source-data infrastructure
├── Gen-COMPAS/, Smoke-Tests/        separate projects
└── other research roots             kept separate unless exact ownership/project lineage supports a link

/data/pclancy3/yi/                    owner-only projects and environments, including FLARE data
/scratch4/pclancy3/yi/                owner-only Cr-Sb2Te3 and WSe2 project folders
```

The two Git repositories hold compact code, schemas, manifests, query packages, source tables, and reviewable reports. Large model weights, raw structures, MD trajectories and source-native run databases stay in the corresponding Scratch16 archive and are referenced by exact path/hash when available. Logical path totals are not quota or free-space measurements.

## Personal-root inventory and completed organization

The latest owner-only metadata snapshot is [inventory R2](scoped_personal_inventory_20261201_r2/README.md). It covers exactly the three roots above and has no traversal failures. It is sequential, not atomic; it reads path metadata, not scientific content.

| Root | Files | Directories | Symlinks | Logical bytes |
|---|---:|---:|---:|---:|
| `/data/pclancy3/yi` | 673,601 | 79,150 | 22,992 | 257,588,816,651 |
| `/scratch4/pclancy3/yi` | 2,875 | 59 | 0 | 382,958,312 |
| `/scratch16/pclancy3/yi` | 246,336 | 41,467 | 1,273 | 1,438,564,855,420 |

Completed cleanup/organization entries with receipts include the previously authorized 3,817 WFC and 481 mixing-restart deletions, the stale partial database transfer, generated partial inventory files, temporary Git build artifacts, and the move of completed cross-element training trees under the MigrationBench archive with compatibility symlinks preserved. These receipts report logical bytes; allocation/quota recovery was not measured.

The MB and DUAL-X evidence indexes are now mutually navigable at the compact-snapshot level. MigrationBench's `AUXILIARY_SQL_SNAPSHOTS.json` pins the R2 three-root inventory and the X-FORCE workspace-index SQLite. X-FORCE's `workspace_index_20261201/` contains the SQL sidecar for the seven observed workspaces, missing `ws6`, 65 path records, 456 parsed manifest fields, and eight read-only queries. It has no payload hashes and no inferred attempt, figure, claim, or accepted-result links. The cross-element shared MB evidence remains three seeds and one task subset, not a complete model matrix.

## Evidence and manuscript completion boundary

The evidence layer is materially more orderly, but it is **not a complete SOTA database or fully traceable manuscript**. The MB evidence bridge has separate source-native snapshots and an 11-source read-only federation, plus independent sidecars where SQLite's attachment ceiling applies. It preserves snapshot identity and source-specific row grain.

- R4 catalogs 44 models × 16 task definitions but has 110 sparse coverage rows. It is not a complete measured model-by-task matrix.
- The 639-row manuscript inventory still has substantial partial/missing lineage. Figure 5 is a 15×8 release slice; 24 rows lack model SHA. Figure 4 remains summary-grain.
- Task3 R01 provides a strong 171-row attempt/result subset with model, input, endpoint, profile, artifact, claim and figure-scope links; it is one campaign subset.
- The seven-row active-learning register is an audit summary, not event labels. No joined `diagnostic → acquisition decision → labelled data → retrained checkpoint → matched held-out result` chain establishes measured gain.
- The X-FORCE v14 design set is 23×18 (414 planned cells) and records 80 run rows; these are not 414 completed evaluations. Its dated `ws1`–`ws8` workspace index is metadata-only and has no exact result-row join yet.

The [R52 evidence report](PROJECT_AND_FOLDER_STATUS_20261201_R52.md) retains the manuscript and SQL gap analysis. No science claim or status was upgraded in this R53 update.

## Items held for a specific check or decision

1. Three grouped-A2 source trajectories (~1.78 GB) have exact hashed archive copies but remain held pending a final source-path deletion receipt and current-use check.
2. Eight recent intercalation WFC files (~38.87 GB) remain because no current owner-only Slurm/open-file check is available from this login environment.
3. 2,997 intermediate MACE checkpoints (~889.5 GB) remain under the explicit `save_all_checkpoints/keep_checkpoints` policy.
4. DUAL-X `dualx_al_20261129/` is ~109.74 GB and remains in place until a current scheduler/path-use check supports relocation; `ws6` is missing. The prior dated cancellation capture is historical, not live queue state.
5. Historical provenance catalog snapshots (~72.56 GB) remain until a retention rule preserves the required audit chain.
6. The dirty desktop clone (~12.7K expanded paths / 17.17 GB) remains untouched; its code, figure sources, logs, models and trajectories need selective exact-hash/claim mapping before migration or removal.
7. MigrationBench full-tree Git format diagnostics remain inherited history. Connectivity checks pass; no object rewrite, prune or history replacement was done.

These are the remaining high-impact organization/retention decisions. A successful Git sync, a finite file, or an exact duplicate does not by itself establish that scientific payload can be deleted or moved safely.
