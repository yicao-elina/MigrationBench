# Personal project hierarchy and evidence-infrastructure status — R46

**Captured:** 2026-12-01 UTC, after MigrationBench PR #76 and #77 merged. **Scope:** only `/data/pclancy3/yi`, `/scratch4/pclancy3/yi`, and `/scratch16/pclancy3/yi`, plus previously captured local desktop worktree evidence explicitly discussed in R44. No other users' directory trees were scanned. No science payload was moved or deleted in this update.

## Project-level map

```text
/scratch16/pclancy3/yi/                     active project workspace
├── MigrationBench/                         canonical paper/code/SQL repo, GitHub main
├── MigrationBench_data_archive/            raw runs, weights, trajectories, snapshots, receipts
├── X-FORCE/                                 canonical DUAL-X/X-FORCE code and results repo, GitHub main
├── X-FORCE_data_archive/                    raw DUAL-X inputs/outputs, weights, manifests, snapshots
├── neb_data_infra/                          separate legacy QE NEB source; MB evidence pointer only
├── Gen-COMPAS/                              separate polymer/COMPAS repository
├── Smoke-Tests/                             separate smoke-test repository
├── neb_fixed_vs_self_matrix_20261019/       Task3 R01 experiment payload tree (not a Git branch)
└── other dated campaign roots/              individual experiments; classify by manifests/run IDs

/data/pclancy3/yi/                           durable personal data and project sources
└── flare-data/1-Cr-Sb2Te3/                   186.34 GB metadata rollup across QE/NEB/MD/MLIP work

/scratch4/pclancy3/yi/                        fast scratch, distinct from durable /data
├── 2.Cr-Sb2Te3/                              2,843 files / 378.59 MB
├── 3.WSe2/                                   31 files / 4.37 MB
└── cluster_recipes/                          small reusable environment/setup file
```

The only canonical checkouts for the two requested projects are `MigrationBench/` and `X-FORCE/`. `neb_data_infra/` is a distinct unremote source dataset, not an MB branch. Gen-COMPAS and Smoke-Tests have separate identities and must remain separate. The dated Task3 folder is experiment output, not another repository checkout. Keep Git repositories for code, schemas, compact derived evidence, query tools, manifests and reviewable figures; keep raw calculations, full MD/NEB trajectories, weights and large traces in their archive roots, linked by stable relative path and SHA-256.

## Current canonical Git and Scratch16 sync state

| Repo | GitHub canonical `main` | Scratch16 live `main` at capture | State/action |
|---|---|---|---|
| MigrationBench | `bc2070f887865ee191d7a5aeda122f302f3f0863` | `dc6c10a190837cfc40fab59a51f9afcb7ec59226` | PR #76 and #77 are merged; Scratch16 is behind by PR #75, #76 and #77. Create an incremental bundle from the observed `dc6c10a` prerequisite and apply with fast-forward only. |
| X-FORCE | `4226a58d05200ec281dd1c05a0338f847238da88` | Verify live before transfer | Existing repo is a clean single-main canonical checkout in the prior R45 capture. Its MigrationBench current-source pointers are inconsistent and need one additive PR after the final MB head is fixed. |

GitHub's canonical code refs use one `main` branch per repo. The only MigrationBench topic branch/open PR at this report's update is the R46 hierarchy report (#78); #76/#77 topic branches were deleted after merge. X-FORCE had no open PR at capture. The source-only legacy `pclancy-lab/DUAL-X` remote also has only one `main`; its May 2026 tip is historical, not a second Scratch16 checkout or branch to merge. Local detached worktrees and the old dirty desktop copy are separately listed in R44 and remain preserved pending exact artifact/ignored-file disposition.

## Evidence/database layers now available

### MigrationBench Task3 R01

The merged [`task3_r01_sql_bridge_20261201`](../task3_r01_sql_bridge_20261201/README.md) is a pinned, compact, read-only SQLite snapshot with queries `QTC01`–`QTC10`. It contains 171 result rows (19 models), 171 source-row job/run-root records, 1,590 image-profile rows, figure-manifest scope references and source-declared claim IDs. Fixed, self/IDPP and self/MIC are separate grains. The bridge passed SQLite `integrity_check`, foreign keys, importer checks and GitHub CI. It preserves all scientific/provenance limits: every row still references `COMPLETED_BUT_SCF_WARNING` DFT; no attempt UUIDs; 63 trajectory hashes and six path-geometry hashes are absent; 12 failures have no row in the compact profile TSV; figure links are manifest-scope only; claim text is not imported. It is a single campaign subset, not the full MigrationBench model-by-task result matrix.

### `neb_data_infra` reconciliation

The merged [`neb_data_infra_reconciliation_r1`](../neb_data_infra_reconciliation_r1/README.md) stores three source variants independently: committed `neb_database.json` (45 rows), modified tracked `neb_database.json` (45), and untracked `neb_database_updated.json` (45). The README says 48, so the three-row difference remains unresolved; no variant is designated canonical. SQLite preserves 135 versioned calculation rows and 20 record-field differences. Its 15-file QE bridge to tracked MigrationBench Revision 1 files is `EXACT_SHA256_MATCH` for identity only; it does not establish convergence or paper acceptance. Five reconstructed inputs retain `RECONSTRUCTION_NOT_HISTORICAL_PARITY` status.

These source databases are deliberate sidecars with their own schema and read-only query CLIs. They are not silently folded into the existing 11-source federated attachment set, which is already at SQLite's attachment ceiling. Each source retains a hash-pinned manifest, source-native IDs, schema, queries and distinct scientific statuses. R42/R45 document the existing federation and its boundaries.

## MigrationBench to DUAL-X reuse boundary

MigrationBench and DUAL-X inventories can be joined by exact model-file SHA only. Current DUAL-X has a 23-model × 18-task **design** (414 cells) and 80 recorded model-run rows; that does not mean 414 measured outcomes. The submitted MigrationBench Figure 5 remains a 15 × 8 (120-cell) slice. Its R4 source catalog contains 41 models × 16 tasks and 110 sparse coverage rows, not a complete performance matrix. DUAL-X's 23-row model crosswalk matches 10 model files by exact SHA and has 13 unmatched checkpoint identities. These are usable reuse pointers, not evidence that missing MigrationBench outcomes exist or that active learning improves performance.

The legacy private DUAL-X Git tree's three unique `data_Multi_T` splits are already present byte-for-byte in Scratch16 archives, so no raw XYZ is required in Git:

| Split | Bytes | SHA-256 | Primary archive path relative to `/scratch16/pclancy3/yi/` |
|---|---:|---|---|
| train | 27,685,263 | `1c411743fd7c1bd761660db410686fad3cf2c30fe0f8c591a007eb8f61c3ef5f` | `X-FORCE_data_archive/xforce_paper_package_20261130/packages/xforce/data/data_Multi_T/train.xyz` |
| valid | 3,454,000 | `d42a20b5c3f2cf31f4a7655d915d4b6dc8f2530aaa12218f86e82c946d997a49` | `X-FORCE_data_archive/xforce_paper_package_20261130/packages/xforce/data/data_Multi_T/valid.xyz` |
| test | 3,468,730 | `4f5b5ce693eecdf9cdb91123693c543a2e124bca759cfcdd645bec013bd935c9` | `X-FORCE_data_archive/xforce_paper_package_20261130/packages/xforce/data/data_Multi_T/test.xyz` |

Combined size is **34,607,993 bytes**. On 2026-12-01, all three primary package files were rechecked on Scratch16 with `stat` and SHA-256; all three also match the dated Rockfish main snapshot, and `test.xyz` has one additional matching Paper 1 archive copy. The X-FORCE main repository does not contain these raw files at their old Git paths. The next X-FORCE PR should add pointer metadata and read-only SQL rows, not duplicate the raw data.

## Root-level inventory and storage interpretation

Use R44 for detailed `/data`/`/scratch4` rollups and R42/R45 for deeper file and campaign evidence. The exact-owner R4 SQLite snapshot counted 673,601 regular-file paths under `/data/pclancy3/yi` and 2,875 under `/scratch4/pclancy3/yi`, with no traversal errors; this is metadata inventory, not a live scan or quota reading. `/data/flare-data/1-Cr-Sb2Te3` is about 186.34 logical GB. Under it, NEB is 52.26 GB, PWrelax 50.25 GB, fine-tuning 30.63 GB, bands 20.31 GB, LAMMPS 13.97 GB, AIMD 11.59 GB and MD 4.86 GB. These are navigation strata only; names and logical sizes do not establish safe deletion or unique allocated storage.

Scratch16 also contains 104 previously indexed loose root files (36,844,706 logical bytes); six mapped, 50 partial, five classified but unresolved, and 43 conservative holds in the prior inventory. `qe_222.in`, version/install output files `=0.4.0`/`=3.1.0`, and `.Rhistory`/`.RData` remain unmoved until owner/source is established. The 330 immediate Scratch16 children in R4 are campaign folders, not Git branches.

## Cleanup and consolidation progress

- The previously authorized Revision 1 WFC/mixing cleanup removed 4,298 files (3,817 WFC + 481 mixing restart) with 1,036,297,176,856 recorded bytes, verified receipts, and no nonempty files in the latest accessible personal-root scan. A separate stale 1.97 GB partial transfer was removed with receipt. These are earlier completed actions, not new R46 deletions.
- MigrationBench PR #76 merged at `52fdba7d0e7ce3e620384d683f73c72f17b829c6`; #77 merged at `bc2070f887865ee191d7a5aeda122f302f3f0863`. Both passed `test-and-audit`; their remote topic branches were deleted. PR #78 now carries this R46 map and is awaiting CI/review.
- Scratch16 MigrationBench is currently still at `dc6c10a...`; sync is pending. No branch ref or checkout has been deleted on Rockfish yet.
- No `/data`, `/scratch4`, NEB, WFC, checkpoint, MD trajectory, model-weight or other scientific payload was deleted in this round.

## Decisions and remaining work

The following are the concrete decisions that cannot be safely inferred from names or timestamps:

1. Whether to remove 2,997 unhashed intermediate MACE checkpoints (~889.5 GB), eight intercalation WFC restarts (~38.9 GB), and three grouped-A2 source paths (~1.78 GB), after current-use and exact-source mapping.
2. Whether the submitted Figure 5 value/label should be defined as `Forward peak` or `Barrier`; this is a scientific definition decision, not a folder cleanup choice.
3. Whether to retire the dirty old desktop copy and detached PR #49 worktree; the latter contains ignored `.venv` (~483 MB), PDFs and caches not covered by a commit.
4. `neb_data_infra` still has a README 48-row count versus three 45-row JSON variants; preserve all versions pending source-owner resolution.

Independent work continues: finish the R46 hierarchy report, add the X-FORCE archive pointers and correct its current MigrationBench source pins without changing frozen R4/v2 snapshots, synchronize both canonical mains to Scratch16 with verified incremental bundles, and only then retire any confirmed redundant Git topic checkouts. Raw scientific files with ambiguous provenance remain held.
