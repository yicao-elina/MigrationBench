# Current project map and canonical heads — R55

**Captured:** 2026-12-01 UTC. This addendum updates the repository heads in R54 after the Task3-to-DUAL-X bridge PRs merged. R53 remains the detailed folder hierarchy, owner-only inventory, cleanup ledger, and held-decision report.

## Canonical repositories

| Project | Canonical Scratch16 checkout | GitHub `main` | Tree | State |
|---|---|---|---|---|
| MigrationBench | `/scratch16/pclancy3/yi/MigrationBench` | `7fa8211c00e6ac57a1067264e8eec84406e580d0` | `75afef8ec8ced0a5ce7c405f11f697e3bec8765b` | clean; sole local branch `main` |
| X-FORCE / DUAL-X | `/scratch16/pclancy3/yi/X-FORCE` | `3588d76a597dcc1215c02fa589617a62848fdb1d` | `e8734ff455239890277de7e01f790866006e312e` | clean; sole local branch `main` |

Both GitHub `main` refs match the Scratch16 checkout refs. GitHub had no open PRs at capture. Merged local feature branches were pruned from both canonical local clones. Rockfish's login environment has no `git` executable; sync receipts pin the verified Git bundle target commit/tree and bundle SHA-256.

## Project and storage hierarchy

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                  paper, code, figures, schemas, SQL, compact evidence indexes
├── MigrationBench_data_archive/     MB raw inputs, runs, checkpoints, trajectories, SQL snapshots, receipts
├── X-FORCE/                         DUAL-X code, claims, queries, MB reuse pointers, workspace index
├── X-FORCE_data_archive/            DUAL-X payloads, models, source databases, sync receipts
├── dualx_al_20261129/               ws1-ws8 campaign workspaces; ws6 missing; retained at source path
├── intercalation_*_20261130/        recent QE/NEB pilots; WFC files held for use-state verification
├── neb_data_infra/                  separate NEB source-data infrastructure
├── Gen-COMPAS/, Smoke-Tests/        separate projects
└── other dated campaign roots       preserve boundaries; map lineage before relocating

/data/pclancy3/yi/                    owner-only project data, environments, and FLARE sources
/scratch4/pclancy3/yi/                owner-only Cr-Sb2Te3, WSe2, and cluster recipes
```

The latest recursive owner-only inventory is R2 in R53: it covers exactly the three roots above, with 0 traversal errors. It is a sequential metadata snapshot, not a quota measurement. R53 and the R2 package provide the root totals and detailed hierarchy; do not interpret the dated totals as live usage.

## Newly merged evidence navigation

- MigrationBench PR #91 adds the cross-project SQL bridge catalog to `analysis/revision1_evidence_bridge_20261126/`.
- X-FORCE PR #32 adds an exact declared-checkpoint-SHA bridge for MigrationBench Task3 R01. The read-only query returned 19 crosswalk rows, 90 Task3 result rows on shared identities, and 13 unmatched DUAL-X model IDs on the pinned Rockfish source snapshots.
- The bridge is identity-only. It does not claim payload rehashing, DUAL-X run/result/figure/acceptance linkage, or active-learning benefit. Task3's fixed-path, IDPP, and MIC protocols and provisional source statuses remain separate.
- PRs #91 and #32 passed their repository guardrails and are merged. Their current main tips are the two commits above.

## Completion boundary

This organization improves the canonical repository structure and SQL navigation, but does **not** complete the SOTA evidence database. MigrationBench's complete model-by-task run matrix, every manuscript claim/figure's end-to-end evidence chain, and a measured diagnostic-to-acquisition-to-retraining active-learning loop remain incomplete. R52–R54 preserve the detailed gaps, cleanup decisions, and evidence boundaries. No scientific claim or result status was upgraded here.

See [R53 for the detailed folder map, inventory totals, cleanup receipts, and held decisions](PROJECT_AND_FOLDER_STATUS_20261201_R53.md), [R52 for evidence coverage and manuscript/SQL gaps](PROJECT_AND_FOLDER_STATUS_20261201_R52.md), and [R54 for the earlier snapshot and evidence navigation](PROJECT_AND_FOLDER_STATUS_20261201_R54.md).
