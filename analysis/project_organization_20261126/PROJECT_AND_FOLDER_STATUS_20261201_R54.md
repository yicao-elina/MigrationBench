# Current canonical heads and project navigation — R54

**Captured:** 2026-12-01 UTC. This addendum supersedes the repository-head values in R53; R53 remains the earlier hierarchy, owner-only inventory and cleanup-decision snapshot.

## One canonical main checkout per project

| Repository | GitHub `main` | Scratch16 checkout | Tree | State |
|---|---|---|---|---|
| MigrationBench | `1acb87d0e0bb9f57843db7e74f713e89ca31fff2` | `/scratch16/pclancy3/yi/MigrationBench` | `17c480e98b724890cc9be52f2c35ed5b714a9b72` | clean; only local `main` |
| X-FORCE / DUAL-X | `eff94a5bd709bc89525fca7e7d7f0e301e446f56` | `/scratch16/pclancy3/yi/X-FORCE` | `bdd840e83011858cab191580916fd68cb53c3310` | clean; only local `main` |

Both GitHub heads and trees match their Scratch16 checkouts. The R13 X-FORCE and R20 MigrationBench bundle receipts are in this folder's two sync packages. Merged feature branches were removed from the local canonical clones; GitHub shows no open PRs in either repository.

## Project/folder navigation

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                  paper, source, schemas, compact evidence and SQL queries
├── MigrationBench_data_archive/     MB runs, raw structures, models, trajectories, SQL snapshots, receipts
│   ├── campaigns/                   campaign-grouped large outputs (including cross-element seeds)
│   ├── revision1_*_snapshots/       dated result, claim, run and inventory catalogs
│   └── storage_audits/              personal-root scans, cleanup receipts and Git sync bundles
├── X-FORCE/                         DUAL-X code/claims, SQL, MB reuse pointers and workspace index
├── X-FORCE_data_archive/            DUAL-X payloads, model files, source DBs and sync receipts
├── dualx_al_20261129/               ws1-ws8 workspaces; ws6 missing; retained at source path
├── intercalation_*_20261130/        recent QE/NEB pilots; WFC files held pending live-use check
├── neb_data_infra/                  separate source-native NEB infrastructure
├── Gen-COMPAS/, Smoke-Tests/        separate projects
└── other independent work           stays separate absent exact lineage evidence

/data/pclancy3/yi/                    owner-only research, environments and FLARE data
/scratch4/pclancy3/yi/                owner-only Cr-Sb2Te3 and WSe2 project folders
```

The [R53 status report](PROJECT_AND_FOLDER_STATUS_20261201_R53.md) gives the latest detailed folder map, root inventory totals, cleanup receipts, evidence gaps and held decisions. The latest inventory covers only `/data/pclancy3/yi`, `/scratch4/pclancy3/yi`, and `/scratch16/pclancy3/yi`; it is metadata-only and is not a quota measurement.

## Evidence package links

- MigrationBench [R1 federation](../revision1_evidence_bridge_20261126/README.md) keeps its 11 source-native snapshots separate and exposes versioned read-only queries. Its [auxiliary SQL index](../revision1_evidence_bridge_20261126/AUXILIARY_SQL_SNAPSHOTS.json) now includes the R2 three-root inventory and X-FORCE's queryable workspace index.
- X-FORCE [workspace SQL index](https://github.com/yicao-elina/X-FORCE/blob/eff94a5bd709bc89525fca7e7d7f0e301e446f56/xforce/reproducibility/revision1_dualx_20261123/workspace_index_20261201/README_SQL.md) catalogs 65 workspace path/manifest records and 456 parsed fields; it does not infer attempt, figure, claim or acceptance links.
- The full MigrationBench model/task performance matrix, complete manuscript claim trace and measured active-learning benefit remain unfinished. R52 documents the evidence gaps; no source status or scientific conclusion was promoted in R53–R54.
