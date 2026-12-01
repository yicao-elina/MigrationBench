# Rockfish project hierarchy and evidence map — R36

**Captured:** 2026-12-01 05:37 UTC. This is the current consolidation map for the user's exact Rockfish roots. It updates the Git heads, DUAL-X workspace index, and Revision 1 claim-source SQL layer. The `/data` and `/scratch4` figures below are the latest exact-owner metadata snapshots captured earlier on Dec 1, not a new live scan.

## Project and folder hierarchy

```text
/scratch16/pclancy3/yi/                         personal project workspace
├── MigrationBench/                             sole canonical MB Git checkout, main
│   ├── paper/                                   submitted paper, SI, figure sources
│   ├── analysis/                                audits, source maps, reusable SQL/importers
│   ├── reproducibility/                         campaign contracts and review bundles
│   └── data/raw_compact/                        selected small/raw inputs only; large outputs stay archived
├── MigrationBench_data_archive/                MB scientific payload and immutable evidence archive
│   ├── provenance_catalog_snapshots/            R17 catalog (immutable, ~4.04 GB)
│   ├── revision1_lineage_overlays/              R4 run/result summaries
│   ├── revision1_claim_matrix_snapshots/        input matrix R2 + source-link overlays R1/R2
│   ├── training_checkpoint_inventory_snapshots/ checkpoint metadata; large payloads remain held
│   └── storage_audits/                           exact-root scans, transfer and Git sync receipts
├── X-FORCE/                                    sole canonical DUAL-X Git checkout, main
│   ├── xforce/                                  code, contracts, query packs, compact workspace index
│   └── reproducibility/                         reuse maps and evidence interfaces
├── X-FORCE_data_archive/                       DUAL-X model/run payloads and SQLite snapshots
│   ├── sqlite_sources/revision1_dualx_20261125_v14/
│   └── storage_audits/                           bundle sync and archive receipts
├── dualx_al_20261129/                            seven observed workspace directories; mapped in X-FORCE
├── revision1_migrationbench_runs/                MB Revision 1 campaign outputs, linked by source IDs/hashes
├── cross_element_generalization_*/               shared model/checkpoint campaigns and evaluations
├── NEB/, DFT/, grouped-A2/, Scratch-Lmax1/, MD/   separate scientific campaigns; preserve source identity
├── intercalation_r0r1_20261130/                   active campaign; preserve in place
├── intercalation_switch_audit_20261130/           dated audit and pilot records
├── 1-Cr-Sb2Te3/DATA_ASSETS/                       shared material-data portal
├── PolymerNetwork/, FLARE/, Smoke-Tests/          independent project/tool areas
└── 108 direct-root loose files                    includes audit helpers/manifests; held pending reference mapping

/data/pclancy3/yi/                                owned durable-storage tree; metadata inventory only
/scratch4/pclancy3/yi/                            owned fast-scratch tree; metadata inventory only
```

The two Git repositories are the only canonical code roots. Their data archives are separate, non-Git roots. Campaign workspaces are not duplicate repositories: preserve them in place and connect them to code, models, jobs, results, manuscript objects, and SQL using source IDs, hashes, and manifests. A SQL pointer does not mean that a payload has been physically moved into an archive.
The current direct-child scan found 108 regular files at the Scratch16 project root. The older R2 snapshot counted 106 there; two later audit artifacts account for the increase: `.retirement_audit_md_path_search.py` (2,062 B) and `.retirement_audit_md_path_search_manifest.tsv` (340,084 B; 2,563 expected path/size/SHA rows). They form a one-off exact-SHA audit pair for `/data/pclancy3/yi/flare-data/1-Cr-Sb2Te3/4.md/md_path_search` and historical R11 SQLite. The helper hard-codes the manifest's current path, and [R31](PROJECT_AND_FOLDER_STATUS_20261201_R31.md) records a completed Dec 1 run: 1,750 present rows were hash-compared and 797 expected paths were absent, so no deletions were inferred. Keep the pair together until that pointer and result record can be updated. Exact-name searches found only status-report references beyond the helper itself. No payload contents were read for the root-file count.

At category level, the remaining direct-root files include X-FORCE evidence/control bundles; organization, dashboard and audit tools; MB/DFT/MD/NEB/MACE/Scratch-Lmax1 scripts and Slurm launchers; seven MSD/VACF CSV outputs with logs; and standalone payload/config items. Examples include `.migrationbench_unified_main_20261123.bundle` (256,342,449 B), `r-base_4.4.2.sif` (343,195,648 B), a PDOS output (32,978,300 B), and a basin-switch tar (925,806 B). File-by-file owner and campaign-reference reconciliation is still in progress. Dated launch scripts and source outputs stay held until their canonical campaign manifests and exact-path job/process references are checked; current Rockfish scheduler status for these root files was not established by the prior Slurm-config-limited check.

## Current canonical Git state

| Root | GitHub main | GitHub branches / open PRs | Scratch16 checkout |
|---|---|---|---|
| `MigrationBench/` | `746246d2f78c37ef92fee65d63e333e626f4f26b` (PR #64) | only `main`; 0 open PRs | clean `main...origin/main`; R9 verified fast-forward |
| `X-FORCE/` | `04e9a5088c669c00054653a19acd136d2012de03` (PR #22; workspace index entered in #21) | only `main`; 0 open PRs after merged branch cleanup | clean `main...origin/main`; R8 verified fast-forward |

The respective Git bundle SHA-256 values are `c189b45c5dfb01dc4abc859111b8e5e4b37467b906214a91cc07596ceb1d1bfb` (MB R9) and `1aff3b4c518efb602cec9d5524ef599a04e841c5d42cfc1b7e96e6bf0ee90c1d` (X-FORCE R8). GitHub branch inventories were checked after cleanup and contain only `main`; each Scratch16 checkout and local canonical worktree also contains only `main`. Merged topic branches and temporary local worktrees were removed after their changes were reachable from `main`. The remote X-FORCE branch removal is recorded in `X-FORCE_data_archive/storage_audits/canonical_mainline_sync_20261201_r7/BRANCH_CLEANUP_RECEIPT_PR21.json`. Full synchronization receipts are in each project's `data_archive/storage_audits/canonical_mainline_sync_20261201_r9|r8/ROCKFISH_SYNC_RECEIPT.json`. X-FORCE PR #22 only advanced the MB source pin and map link; the substantive DUAL-X index was merged in #21.

## Database and SQL roles

| Layer | Current path / role | What it establishes | Boundary |
|---|---|---|---|
| Owned-root inventory | `MigrationBench_data_archive/storage_audits/owned_roots_metadata_refresh_20261201/final_20261201_r4/owned_yi_inventory_20261201_r4.sqlite` | Exact metadata paths for `/data/pclancy3/yi` and `/scratch4/pclancy3/yi`; 778,675 path rows; SQLite `quick_check=ok`, FK violations 0 | Filesystem metadata only; `content_hash_scope=NONE`; distinct from scientific catalog |
| Scientific provenance | `MigrationBench_data_archive/provenance_catalog_snapshots/20261130_legacy_delta_r17/provenance_catalog_20261130_r17.sqlite` | Immutable R17 scientific catalog, SHA-256 `58391ca6240ede9d7683e74053a48447c15714c6bcdd43a55367e109bdd610e1` | Keep immutable; not yet a complete manuscript claim graph |
| Revision 1 source inventory | `revision1_claim_matrix_snapshots/20261126_r2/claim_matrix_r2.sqlite` | 639 manuscript claim/panel/table inventory rows and existing Fig. 4 summary crosswalk | Existing status counts remain 313 `MISSING`, 313 `PARTIAL`, 13 `TRACEABLE`; most table cells/prose lack keyed source lineage |
| Corrected figure-source overlay | `revision1_claim_matrix_snapshots/20261201_r4/panel_source_links_r2.sqlite` | SQL QCE10–14: 13 `FIGURE_PANEL_REGISTRY_ROW` rows and 30 Fig. 4 group-summary slots; 145 links | Run/attempt linkage for claim-inventory rows is `NOT_LINKED`; summaries are `SUMMARY_ONLY`; scientific acceptance is `NOT_ASSESSED` |
| DUAL-X results | `X-FORCE_data_archive/sqlite_sources/revision1_dualx_20261125_v14/revision1_dualx_results.sqlite` | 23×18 design grid (414 cells) and 80 recorded runs | Design cells are not 414 completed results; MB model/task matches remain partial |

The corrected source overlay is intentionally isolated from the existing eleven-database federation to stay within SQLite's attachment limit. On the Scratch16 canonical checkout, QCE10–QCE14 return 43, 145, 6, 30, and 7 rows. QCE13 retains 29 `PRESENT` Fig. 4 summary slots and one `MISSING_OR_EXCLUDED` slot; it does not infer zero attempts.

## DUAL-X workspace map

The active root is `/scratch16/pclancy3/yi/dualx_al_20261129`. The X-FORCE index at `xforce/reproducibility/revision1_dualx_20261123/workspace_index_20261201/INDEX_R1.json` records `ws1`–`ws5`, `ws7`, and `ws8`; `ws6` is absent, so workspace coverage is `INCOMPLETE`. It has 65 metadata/history records: 62 under the seven workspace roots and three historical `stale_jobs` files. Sixty-one small JSON/TSV metadata files are hashed, one 11,067,304-byte manifest archive is stat-only, and no model, geometry, or trajectory payload is hashed. The Dec 1 re-scan found all 65 path records identical to the stored index. Historical Slurm snapshots contain 10 exact-owner `squeue` rows and 14 owner `scontrol` records (13 pending, 1 running); they are not current queue state.

The index keeps each workspace's native manifest and status labels separate. It does not flatten them into one campaign result table or upgrade `COMPLETED`/`VERIFIED` to scientific acceptance. The X-FORCE reuse guide now pins the current MB `main` and corrected MB sidecar while preserving the `NO_REVIEWED_CROSSWALK_YET` claim-link boundary.

## Owned `/data` and `/scratch4` inventory and cleanup

The latest exact-owner scan is archived in R4. It used `lstat`/`scandir`, did not follow symlinks, read payload contents, or hash payloads; no other-owner directories were traversed.

| Exact root | Files | Directories | Symlinks | Logical path-sum bytes | Allocated bytes | ≥100 MiB | Scan errors | Strict WFC/mix candidates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `/data/pclancy3/yi` | 673,601 | 79,149 | 22,992 | 257,588,816,651 | 270,846,348,800 | 575 | 0 | 0 |
| `/scratch4/pclancy3/yi` | 2,875 | 58 | 0 | 382,958,312 | 403,117,056 | 0 | 0 | 0 |

Earlier explicitly authorized Revision 1 cleanup removed 4,298 WFC/mixing files (1,036,297,176,856 logical bytes). A separate transfer cleanup removed duplicate/incomplete metadata bundles totaling 405,426,739 bytes and kept reconciliation receipts. These are historical completed removals and are not included in the current root size table. The current scans found no new evidence-cleared deletion candidates. No `/data` or `/scratch4` payload was removed in this hierarchy update.

## Research reuse logic and present coverage

The intended shared research path is: model/checkpoint identity → matched task/run/input → diagnostics and failure mode → proposed acquisition or retraining action → child run/configuration → measured outcome → manuscript figure/claim. Keep this path additive and keyed by exact hashes and run IDs. MigrationBench's existing Fig. 5 cross-project bridge is only a submitted 120-cell slice; 42 exact checkpoint-SHA matches provide model context, not task/result equivalence. X-FORCE's 7,668 static predictions also lack a reviewed claim/panel crosswalk. Existing learning-loop records are seven audit summaries, not event labels or measured gain. No stable failure-detection benefit or active-learning improvement is established yet.

The NEB/DFT residual issues and manuscript audit findings remain unchanged: QE NEB force residuals exceed the recorded gate, SI Fig. S2 caption/data mismatch remains open, and some MD terminal labels and result provenance remain incomplete. This hierarchy report adds no scientific conclusions.

## Cleanup, holds, and decisions

No new large scientific payloads were deleted or relocated. The previous 4,298 WFC/mixing deletion is complete with evidence; the current workspace/index work only added compact SQL/code/manifests and Git sync receipts.

The following exact candidate decisions still determine further storage retirement or manuscript reconciliation:

1. Retain or remove 2,997 unhashed intermediate cross-element MACE checkpoints (~889.5 GB logical).
2. Retain or remove eight intercalation WFC restarts (~38.9 GB logical).
3. Retain or retire three exact-duplicate grouped-A2 MD source paths (~1.78 GB); archive equality and current queue checks pass, but a job launched elsewhere could still open an exact source path.
4. Confirm the authoritative current Overleaf source; the submitted Nov 9 export is pinned, while the live tip is not verified.
5. Reconcile selectively or keep separate the dirty desktop `Wiley-MigrationBench` copy.
6. Map the 108 direct-root loose files, including the new audit helper and manifest, to their owners/references before moving or deleting them.

Keep the active intercalation workspace, legacy catalog snapshots, raw scientific payloads, and unresolved evidence in place until their path, reuse, job, and provenance relations are resolved. The owner can answer the six choices together; no other-owner scan or unverified payload deletion is needed to make this map reviewable.

## Source reports and receipts

- Prior exact-owner hierarchy and `/data`/`/scratch4` baseline: [R33](PROJECT_AND_FOLDER_STATUS_20261201_R33.md).
- Prior direct synchronization checkpoint: [R34](PROJECT_AND_FOLDER_STATUS_20261201_R34.md); its eight-workspace estimate is superseded by R35's workspace index, retained in this R36 map.
- Prior project map before the X-FORCE R8 source-pointer update: [R35](PROJECT_AND_FOLDER_STATUS_20261201_R35.md).
- DUAL-X index, schema, builder and recheck: `/scratch16/pclancy3/yi/X-FORCE/xforce/reproducibility/revision1_dualx_20261123/workspace_index_20261201/` in X-FORCE `main`.
- Corrected claim-source SQL: `analysis/revision1_evidence_bridge_20261126/claim_source_link_overlay_r2/`.
- MB R9 receipt: `/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/canonical_mainline_sync_20261201_r9/ROCKFISH_SYNC_RECEIPT.json`.
- X-FORCE R8 sync receipt: `/scratch16/pclancy3/yi/X-FORCE_data_archive/storage_audits/canonical_mainline_sync_20261201_r8/ROCKFISH_SYNC_RECEIPT.json`.
- X-FORCE PR #21 remote-branch cleanup: `/scratch16/pclancy3/yi/X-FORCE_data_archive/storage_audits/canonical_mainline_sync_20261201_r7/BRANCH_CLEANUP_RECEIPT_PR21.json`.
