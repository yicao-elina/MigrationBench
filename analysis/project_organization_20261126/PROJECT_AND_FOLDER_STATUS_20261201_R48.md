# Canonical project sync and evidence hierarchy — R48

**Captured:** 2026-12-01 UTC. **Scope:** only `/data/pclancy3/yi`, `/scratch4/pclancy3/yi`, and `/scratch16/pclancy3/yi`, plus the two GitHub repositories and cited local canonical worktrees. No other users' directory trees were scanned. This is a post-merge addendum to [R47](PROJECT_AND_FOLDER_STATUS_20261201_R47.md), which remains the source for detailed inventory, retained-file evidence and unresolved science decisions.

## Canonical repository state

| Project | GitHub and local canonical `main` | Scratch16 checkout | Remote branches / open PRs |
|---|---|---|---|
| MigrationBench | `a5b6decd7ea251ba554a8f9a40cd9941ccc6dc8c`, tree `af44944a828b1a7973a9ff173198d2c04441358e`; local checkout clean | `/scratch16/pclancy3/yi/MigrationBench`, clean at same commit; only local `main` | only `main`; no open PRs |
| X-FORCE / DUAL-X | `1e03aa0b94e38fae3728c769fd3f1ce3e8a5bfb2`, tree `bcb9f2723c97b50c1eec85dfac50100b95074635`; local checkout clean | `/scratch16/pclancy3/yi/X-FORCE`, clean at same commit; only local `main` | only `main`; no open PRs |

MigrationBench PRs #76–#79 and X-FORCE PR #26 were merged after their required checks passed; the source branches were deleted. Both GitHub repositories expose only `main`, with no open PRs at capture. X-FORCE #26 added a versioned SQLite pointer snapshot for archived MultiT train/valid/test payloads and updated its current MigrationBench pin to merged R47 main. It preserves historical v2/R4 pins and does not copy raw XYZ or model weights into Git.

The X-FORCE Scratch16 sync used an incremental bundle requiring exactly predecessor `4226a58d05200ec281dd1c05a0338f847238da88`. Local and remote bundle SHA-256: `4f46bfaf7d85e960bf88b8b2f4be936ee001db05f176200cc4dac863420544f6`. Bundle verification passed and the checkout advanced by fast-forward to `1e03aa0b94e38fae3728c769fd3f1ce3e8a5bfb2`. Receipt bundle: `/scratch16/pclancy3/yi/X-FORCE_data_archive/storage_audits/canonical_mainline_sync_20261201_r5/xforce-mainline-r5.bundle`.

The earlier MigrationBench R4/R5 bundle receipts remain under `/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/`. Rockfish's login shell does not expose Git by default; the successful sync loaded `git/2.42.0`. This operational detail prevents mistaking a missing login command for a missing checkout.

## Scratch16 project and archive hierarchy

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                 canonical paper, workflows, schemas, compact evidence and queries
├── MigrationBench_data_archive/    MB raw MD/NEB/DFT payloads, checkpoints, snapshots, manifests, sync receipts
├── X-FORCE/                        canonical DUAL-X code, claims, analysis, SQL pointer snapshots
├── X-FORCE_data_archive/           DUAL-X raw split data, weights, archive manifests and sync receipts
├── neb_data_infra/                 separate upstream source/data checkout; intentionally not a Git branch merge
├── Gen-COMPAS/                     separate polymer project
├── Smoke-Tests/                    separate validation project
└── campaign / audit folders        dated execution evidence; not Git branches or extra canonical repos
```

Only the first two checkouts are canonical homes for MigrationBench and X-FORCE/DUAL-X. Archive roots hold large scientific payloads; Git holds compact code, schemas, manifests, queryable summaries and immutable path/hash references. `neb_data_infra`, Gen-COMPAS and Smoke-Tests remain independent projects. The old `pclancy-lab/DUAL-X` remote is historical input, not another active branch or checkout.

## Evidence layers and reuse boundary

1. **Project and paper layer:** manuscript/Overleaf versions and claim/figure/table mappings. R47 records unresolved manuscript alignment and scientific definitions; no paper claim is upgraded by repository consolidation.
2. **Campaign layer:** task/run/job, model/checkpoint, input, protocol and status records. Task3 R01's SQL sidecar covers 171 results across 19 models and 1,590 compact profiles; it is explicitly a campaign subset, not a complete result matrix.
3. **Source-data layer:** separate NEB reconciliation sidecar preserves three competing 45-row variants (135 total), with no canonical variant selected; exact file identity bridges do not imply scientific convergence.
4. **Cross-project reuse layer:** X-FORCE v4 SQLite pins three archived MultiT splits (34,607,993 bytes) and offers Q1–Q3. MigrationBench current source identity is pinned to `a5b6decd…` / `af44944…`; historical pins remain intact. Reuse claims still require exact model/checkpoint, protocol, dataset and result-row identity.
5. **Physical archive layer:** immutable raw trajectories, checkpoints, QE directories and weights stay under project-specific archive roots with manifests, hashes, receipts and SQL pointers. No raw scientific payload was deleted in this sync.

The existing federated SQLite has an attachment limit and does not replace the versioned sidecars. Keep each evidence source separately versioned with schema, snapshot hash, read-only query set, foreign-key/integrity result and a clear scope statement. Never describe designed matrix cells as measured rows or operational completion as scientific acceptance.

## Cleanup and user decision boundary

This repository sync removed no scientific payload. Previously authorized Revision 1 WFC/mixing cleanup is complete and separately receipted. Exact holds from R47 remain: 2,997 intermediate MACE checkpoints (889,524,761,151 logical bytes); eight intercalation WFC files (38,872,891,488 bytes); three grouped-A2 duplicate candidates totaling 1,781,506,196 bytes but lacking recoverable exact path-level receipts; the Figure 5 `Forward peak` versus `Barrier` definition and SCF warning; and a dirty desktop/detached PR #49 worktree with ignored local files. Do not delete these holds based on this sync. R47 lists their run lineages, evidence gaps and required next audit.

The last `/data` and `/scratch4` owner-only metadata inventory remains R4: 673,601 regular-file paths under `/data/pclancy3/yi` and 2,875 under `/scratch4/pclancy3/yi`, no traversal errors. These are not a fresh atomic scan or quota readings. No other users' data was scanned. Git alignment now has a final clean state for both canonical projects; scientific evidence completion and retention decisions remain separate work.
