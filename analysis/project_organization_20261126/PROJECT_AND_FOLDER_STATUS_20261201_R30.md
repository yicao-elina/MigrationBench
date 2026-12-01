# Rockfish project and storage map — R30

**Inventory baseline:** 2026-11-30 15:40:39–16:04:37 UTC (login03); R2 root totals remain an immutable snapshot. This R30 disposition includes separately hashed archive and Git follow-ups through 2026-12-01.  
**Scope:** only `/data/pclancy3/yi`, `/scratch4/pclancy3/yi`, and `/scratch16/pclancy3/yi`. No other users' directory trees were scanned.  
**Method:** sequential, metadata-only `lstat`; no file contents read and no symlinks followed. The walk is not an atomic filesystem snapshot.

## Executive status

- MigrationBench `main` and X-FORCE `main` are clean on Rockfish and GitHub at `2541dbf19c67089b6c172f074d3d1953e7c9bbd2` and `c617a6732ec1687a4c11042ffaa759a808613bfa`, respectively. Each GitHub repository exposes only `main` and has no open PR. MigrationBench PRs #46–#50 and X-FORCE PRs #12–#14 passed their required checks and merged. DUAL-X PR #1 was closed as superseded after its source disposition was recorded; its side branch was deleted.
- The Rockfish metadata snapshot records **1,039,236 rows** across the three authorized roots, zero traversal errors, `quick_check=ok`, and zero foreign-key violations. `/data` and `/scratch4` were unchanged from R1. Scratch16 grew by **74,501,878,755 logical bytes** at the R2 cutoff, mostly from the dated `dualx_al_20261129/` project directory.
- Exact QE restart basename query (`*.wfcN`, `wfc*.dat`, `*.mixN`) over R2 returned **0 candidates and 0 bytes**. No new restart files were deleted in this pass. Historic cleanup totals remain supported only by their dated receipts; no post-cleanup quota delta was measured.
- The focused QE mixing evidence package is in MigrationBench main (PR #45, merge `2e1931f`). The former `migrationbench-unified-20261121` checkout was removed only after all in-scope unique paths were mapped to Git or the R13–R17 Rockfish archive/catalog chain.
- The earlier 1,592-path QE/mixing candidate snapshot is reconciled in the Rockfish catalog: 1,584 nonempty files have `DELETE/VERIFIED` receipts, and 8 zero-byte placeholders have cleanup/hold records; all 1,592 paths are absent from the later scoped `/data/pclancy3/yi` inventory. The raw candidate TSV is not separately archived, but the SQL snapshot plus item-level receipts preserve the path decisions.
- X-FORCE PR #12 and PR #13 merged after guardrails passed. Paper 1 source, 186 ignored run files, SQL indexes, Safe-core evidence, and a full `xforce-paper` source kit are now represented in one canonical repo plus dated Rockfish archive roots. All 5,341 `results/` and `local/` scientific files are archived and indexed; local results/local files were removed after full source rehash and remote verification, freeing another 2,036,502,086 logical bytes. The earlier 2,658 data/model files were also archived and their local duplicates removed (~5.7 GiB).
- DUAL-X Safe-core is part of X-FORCE main. The two raw inputs, three checkpoint identities, 74 hidden-state arrays, and five raw evidence files have SHA-verified Rockfish pointers and a clean SQL snapshot. The standalone DUAL-X Safe-core checkout was retired after a 2,056-path disposition audit and history-bundle preservation.
- **Scientific coverage remains incomplete:** the DUAL-X v14 design has 414 planned cells (23×18) and 80 run rows; these are DUAL-X records, not MigrationBench results. MigrationBench R4 has 44 model identities, 16 task definitions, 110 sparse coverage rows, 229 mixed-grain result summaries, and 16 lineage-run rows. The submitted Revision 1 paper separately reports 15×8=120 finite records. These source grains must remain distinct.

## Canonical Git checkout synchronization

The two Scratch16 canonical checkouts were clean but stale at the R30 baseline. Their current synchronization and unreachable-object disposition are documented in the [Rockfish canonical Git sync receipt](ROCKFISH_CANONICAL_GIT_SYNC_20261201.md). Both were fast-forwarded to the recorded GitHub `main` heads using verified incremental Git bundles; native status is clean and each has only its `main` branch ref.

## Canonical Scratch16 layout

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                         canonical Git repo; R30 on main @ 0f6386b
│   ├── paper/revision1/                    frozen submitted source (Overleaf sync @ 334260c)
│   ├── paper/revision1_candidates/         separate, older candidate source @ 51cb06f
│   ├── analysis/.../yi_mix_repro_review_20261123/  65 scoped QE/mixing evidence files + hashes
│   ├── analysis/migrationbench_asset_registry_20261025/  compact chart/data/model registry + SQLite queries
│   ├── analysis/manuscript_claim_evidence_matrix_revision1_20261125/  paper claim/evidence matrix
│   └── analysis/project_organization_20261126/     versioned maps, schemas, and queries
│       ├── scratch16_top_level_r2/          all 329 Scratch16 direct children + R2 metadata
│       └── BRANCH_DISPOSITION_20261201.json superseded local branch path/blob audit
├── MigrationBench_data_archive/             raw runs, model payloads, SQL snapshots, audits
│   ├── provenance_catalog_snapshots/
│   ├── legacy_worktree_deltas_20261130/     preserved local-only manuscript/MD/NEB evidence
│   ├── revision1_migrationbench_runs/
│   ├── revision1_md_fig6_table_s8_20261124/
│   ├── revision1_git_large_assets_20261124/
│   └── storage_audits/scoped_personal_root_inventories/20261130_r2/
├── X-FORCE/                                 canonical Git repo, main @ c617a67
│   ├── xforce/paper1_active_patch/           Paper 1 code, compact manifests, SQL contract
│   └── xforce/dualx_safe_core/               merged Safe-core source, SQL interface, compact manifests
├── X-FORCE_data_archive/                    large inputs, models, run evidence, SQL databases
│   ├── paper1_active_patch_20261130/         verified inputs + 186 runs + SQL R1/R2
│   ├── xforce_paper_package_20261130/       2,658 archived data/model files (6.12 GB)
│   ├── xforce_paper_legacy_payload_20261130/  5,341 results/local payloads + manifest + SQLite index
│   └── dualx_safe_core_20261130/             74 arrays + 5 raw evidence payloads + SQL snapshot
├── dualx_safe_core_checkout_retirement_20261130/ source history + exact local recovery files
├── cross_element_generalization_seeds_20261004/  large shared model/checkpoint campaign
├── cross_element_generalization_final_20261004/  complementary campaign payloads
└── dualx_al_20261129/                       active-learning campaign, 74.23 GB
```

Git carries code, small manifests, schemas, SQL queries, reports, and reviewable figures. Large trajectories, checkpoint arrays, model weights, and full path inventories stay in the personal Scratch16 archive, with path/hash manifests. `/data` remains the user's source-data/software workspace; `/scratch4` remains a small active workspace. This pass did not move files out of either root.

## Scratch16 project-family rollup

The R2 direct-child map assigns all 329 direct children to a project family or an unresolved/utility bucket. This is a path-level planning view: the byte and file sums come from the R2 metadata snapshot, and 328 family labels were carried forward without reassessment. Do not read these rows as a fresh payload audit or scientific classification.

| R2 project family | Direct children | Files | Logical bytes (GB, decimal) |
|---|---:|---:|---:|
| Cross-element training and replicas | 4 | 3,107 | 892.24 |
| X-FORCE / DUAL-X active-learning campaign | 1 | 10,348 | 74.23 |
| Canonical repositories and archives | 4 | 25,285 | 68.45 |
| MLIP training and MD campaigns | 102 | 26,595 | 55.19 |
| MigrationBench NEB / DFT campaigns | 31 | 13,450 | 45.70 |
| FLARE project | 2 | 4,400 | 42.85 |
| MigrationBench Revision 1 / model evaluations | 34 | 13,625 | 31.25 |
| Lmax1 diagnostic campaigns | 55 | 47,963 | 25.97 |
| Shared tools and HPC environment | 16 | 24,724 | 15.54 |
| PolymerNetwork / generative projects | 25 | 40,683 | 10.80 |
| Project governance / archives / smoke tests | 9 | 2,032 | 1.49 |
| X-FORCE / DUAL-X experiments | 17 | 8,544 | 0.60 |
| Other small, utility, or unresolved families | 29 | 29 | 0.63 |

The major canonical pattern is code in `MigrationBench/` and `X-FORCE/`, with large payloads and SQL catalogs in the matching `*_data_archive/` roots. The cross-element campaigns, `dualx_al_20261129/`, `FLARE/`, and `revision1_migrationbench_runs/` remain separate sibling campaign directories; they are mapped but not yet consolidated under one archive taxonomy.

## R2 inventory totals

The root rows include the root directory; directory counts include each root. “Logical bytes” sum file sizes. Allocation figures are filesystem metadata and are not a quota reading or a promise of reclaimable space.

| Authorized root | Entries | Files | Directories | Symlinks | Errors | Logical bytes |
|---|---:|---:|---:|---:|---:|---:|
| `/data/pclancy3/yi` | 775,743 | 673,601 | 79,150 | 22,992 | 0 | 257,588,816,651 |
| `/scratch4/pclancy3/yi` | 2,934 | 2,875 | 59 | 0 | 0 | 382,958,312 |
| `/scratch16/pclancy3/yi` | 260,559 | 220,785 | 38,691 | 1,083 | 0 | 1,264,935,609,266 |
| **Total** | **1,039,236** | **897,261** | **117,900** | **24,075** | **0** | **1,522,907,384,229** |

Scratch16's largest project families at the scan cutoff were:

| Direct child | Files | Descendant directories | Logical bytes |
|---|---:|---:|---:|
| `cross_element_generalization_seeds_20261004` | 2,023 | 4 | 594,104,723,780 |
| `cross_element_generalization_final_20261004` | 1,013 | 3 | 297,052,346,839 |
| `dualx_al_20261129` | 10,348 | 1,410 | 74,228,501,098 |
| `MigrationBench_data_archive` | 2,985 | 1,401 | 54,075,770,830 |
| `FLARE` | 4,399 | 482 | 42,847,227,741 |
| `revision1_migrationbench_runs` | 8,597 | 1,940 | 24,990,085,914 |
| `X-FORCE_data_archive` | 2,446 | 1,010 | 10,758,646,443 |

The R2 database is at:

`/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/scoped_personal_root_inventories/20261130_r2/scoped_personal_root_inventory_r2.sqlite`

It is 502,190,080 bytes, mode `0600`, SHA-256 `741e163e5995c4ea72b199c40c857ae5de6f4654f1fe887bd1760aa27a6c0b7e`. The snapshot manifest, checksums, queryable Scratch16 top-level rollup, and exact restart-name recheck are beside it. R2 excludes the older R1 inventory archive path. MigrationBench PR #45 merged during the scan, so its paths are not in the R2 walk. A later folder rollup after PR #45, measured at 16:10 UTC, counted 15,965 files / 4,870 descendant directories / 2,764,051,536 logical bytes; this includes PR #45's 68-file, 1,451,255-byte evidence package and Git checkout metadata. This measurement predates PR #46 and is not presented as the post-PR46 total. Later X-FORCE and DUAL-X archive roots each have separate per-file manifests.

The [R2 direct-child map](scratch16_top_level_r2/README.md) contains 330 rows (the root plus 329 direct children) and the accompanying TSV, query, and builder. It carries 328 prior family classifications forward without representing them as new audits and separately reviews the 30 entries previously unclassified. Two version-like root files remain fully unresolved; several other entries have purpose hints but no reliable project/run link. The map has exact metadata and does not read payloads.

R2 is an immutable scan snapshot, not a claim that every path added after 16:04 UTC is in its SQLite rows. The following excluded and post-capture paths were metadata-checked separately:

| Path or known exclusion | Files | Directory entries | Logical bytes | Notes |
|---|---:|---:|---:|---|
| Excluded prior R1 inventory package `.../20261126_r1/` | 18 | 1 | 496,125,465 | Existing personal-root inventory; excluded to avoid recursive self-capture |
| New R2 inventory package `.../20261130_r2/` | 6 | 1 | 502,211,196 | Stored after the scan; checksums cover database and sidecars |
| MigrationBench checkout delta after PR #45 | 138 | 41 | 1,763,476 | Folder rollup at 16:10 UTC vs R2; includes PR #45's 68 evidence files and Git metadata; predates PR #46 |
| `X-FORCE_data_archive/xforce_paper_package_20261130/` | 2,662 | 284 | 6,117,463,521 | 2,658 payloads + 4 archive metadata files; all payload hashes verified |
| `X-FORCE_data_archive/dualx_safe_core_20261130/` | 78 | 47 | 519,867,714 | 74 arrays + 4 archive metadata files; all payload hashes verified |
| `X-FORCE_data_archive/xforce_paper_legacy_payload_20261130/` | 5,341 payloads | nested source hierarchy | 2,036,474,890 payload | 5,350-row source inventory; 5,348 SHA checks passed; separate SQLite index `quick_check=ok`, FK=0; Q01–Q06 execute |
| `MigrationBench_data_archive/legacy_worktree_deltas_20261130/` | 597 source/review paths + 2 R06 derivatives | nested source paths preserved | date-stamped payload roots | Indexed through immutable catalog R17; archive map in PR #49/#50 records the unverified manuscript variant and R06 outputs |

These records are deltas, not a second atomic whole-root scan. The full root R2 totals above remain tied to the 15:40–16:04 capture window.

### Database and provenance layers

The infrastructure has three complementary SQL layers rather than one overloaded database:

1. **Personal-root inventory and cleanup catalog:** the MigrationBench provenance catalog stores path metadata, inventory snapshots, cleanup batches/receipts, workflow records, and run-artifact links. The R11 source snapshot records 15 cleanup batches; the 2026-11-24 Scratch16 partial-snapshot cleanup is `COMPLETED` with its exact 1,966,440,448-byte file marked `DELETE/VERIFIED`. R2 is the newer metadata-only current-state snapshot for the three authorized roots.
2. **MigrationBench scientific evidence:** `analysis/migrationbench_asset_registry_20261025/` supplies the chart/data/model registry and SQLite queries; `analysis/manuscript_claim_evidence_matrix_revision1_20261125/` maps submitted claims to evidence/status. Rockfish R4 lineage/results overlay adds 44 model identities, 16 task definitions, sparse coverage/status rows, mixed-grain result summaries, and lineage-run records. Coverage rows are metadata, not metric observations; no attempt-linked 23×18 MigrationBench result matrix is complete. The separate 414-cell/80-run design is DUAL-X v14.
3. **X-FORCE Paper 1 evidence DB:** the immutable Rockfish R2 SQLite database links claims, runs, artifacts, figure panels, and panel sources. Q01–Q09 run with clean SQLite/FK checks. Direct claim-to-figure links still need a claim mapping pass; Q09 provides panel-level source paths now.

The stable join keys are repository/commit, campaign/run ID, model/checkpoint SHA-256, input/output SHA-256, and figure/table/claim IDs. Large payloads remain in the archive; SQL holds metadata, evidence links, and exact archive paths. This makes the split queryable while avoiding multi-gigabyte binaries inside Git or the small publication database.

## Project evidence and SQL status

### MigrationBench

- Submitted Revision 1 main/SI sources are frozen at Overleaf sync commit `334260c` (2026-11-09); no Revision 1 Git tag pins them. The checked GitHub candidate copy comes from older commit `51cb06f` (2026-10-14), is not the submitted release, and does not establish the live Overleaf state. The retired local `8fd83b6` tree has a 41-file manuscript snapshot (main/SI 524/495 lines) that differs from both sources; it is archived as `UNVERIFIED_LOCAL_VARIANT`, not compiled or elevated as the submission. Live Overleaf was not accessible in this pass.
- The submitted source reports **15 models × 8 tasks = 120** finite records. Separately, DUAL-X v14 has **23 models × 18 tasks = 414** design cells and **80 run rows** (40 inference and 40 Grad-CAM); those are DUAL-X records and do not complete MigrationBench coverage. MigrationBench R4's 110 sparse coverage rows and 229 summaries have different grains. Do not substitute one scope for another.
- The submitted manuscript cites a 1.52 eV canonical 81-atom/10-image QE NEB result while the recorded maximum force residuals are 0.38–3.2 eV/Å against a 0.03 eV/Å gate and the ledger says `EXCLUDE_FROM_PUBLICATION` / SCF warnings. Submitted MD labels also conflict: 11/15 runs are `SCIENTIFIC_FAILURE`, foundation runs are `TARGET_REACHED_PROVISIONAL`, and Table S8 / response Table R7 do not use aligned terminal wording. Submitted Fig. S2 caption describes a legacy panel while its image is the canonical in-gap panel. These are preserved audit findings, not rewritten conclusions.
- The six-group MD package remains a subset of the 15-model queue. The 2,997 intermediate checkpoints remain held pending content hashes, lineage, and a reviewed retention rule.

### X-FORCE / DUAL-X

- X-FORCE PRs #10–#14 merged the Paper 1 and Safe-core evidence, the MigrationBench reuse map, and the legacy package SQL contract. The Rockfish Paper 1 R2 database is `/scratch16/pclancy3/yi/X-FORCE_data_archive/paper1_active_patch_20261130/paper1_evidence_r2.sqlite` (491,520 bytes, mode `0600`, SHA-256 `328d56d151619d5a75394674bd3ffad562451d447e7b8b155104f92c35ac5175`). It indexes 16 runs, 294 artifacts, 20 claims, 35 claim-file links, 7 figure panels, and 9 panel-source links; `quick_check=ok`, FK violations 0, and Q01–Q09 execute. Eight panel sources resolve to exact paths; the one unresolved source is a not-yet-run controlled-fault campaign. Q04 returns zero direct claim-to-figure links because current claim rows name data files; panel sources remain queryable via Q09. The separate legacy source index is `/scratch16/pclancy3/yi/X-FORCE_data_archive/xforce_paper_legacy_payload_20261130/sql/source_inventory.sqlite` (SHA-256 `4cf6c1810a40f259c3f3df664a4cd596f9b1ca6172227028c968726179306dea`); it indexes 5,341 scientific files with Q01–Q06. These databases preserve prototype, failure, partial-lineage, and placeholder states; they do not promote them to accepted science.
- DUAL-X Safe-core PR #12 is a distinct correlational M1–M6 study. Its 435 input rows reduce to two unique structures already SHA-matched to Rockfish; its three checkpoints are in MigrationBench/X-FORCE archive paths. One checkpoint labelled “foundation” is actually fine-tuned OMAT-FT. PR #13 adds the pinned MigrationBench reuse map and read-only query interface. Its 74 hidden-state arrays and five raw M1/M3 evidence files stay outside Git and are SHA-mapped in the archive. The Rockfish SQL snapshot `/scratch16/pclancy3/yi/X-FORCE_data_archive/dualx_safe_core_20261130/provenance/dualx_safe_core_provenance_20261130.sqlite` is 1,847,296 bytes, mode `0600`, SHA-256 `05a58e3cd8bc35abed931331ace7b3f22dc6d317ac6eb2516a269c3036332ab0`; `quick_check=ok`, foreign-key violations 0. Four Safe-core tests passed in a clean checkout. Keep the findings diagnostic/associational, not causal.
- The separate `pclancy-lab/DUAL-X` PR #1 was closed as superseded after its 224-path source manifest, five input/checkpoint assets, 74 arrays, and five raw evidence files were mapped into the canonical X-FORCE repo/archive. Its source branch was deleted; the source PR/head `175039d3b92f42f1ab05c24b2a4ce59130371120` remains available as history. The DUAL-X repository exposes only `main`.

## Cleanup, retention, and worktree disposition

- Prior authorized Revision 1 cleanup removed 3,817 WFC and 481 mixing-restart files (4,298 paths; 1,036,297,176,856 recorded logical bytes). R2 finds zero exact restart basenames in the scanned roots. No other-user paths were scanned.
- The historic cleanup ledger cannot reconcile a separate aggregate of 574 formerly large files (535 WFC + 39 mixing; 1,536,705,954,176 bytes) because no per-file path list survived. A scoped later `/scratch16/pclancy3/yi/revision1_migrationbench_runs` recheck found no current files over 500 MB, but cannot establish whether historic files were removed, moved, renamed, or repacked. This remains a provenance gap; no deletion was attributed to this effort. Two warm-up WFC lineage discrepancies are separately documented.
- No new `/data` or `/scratch4` deletion was made. No quota delta is available; inventory allocated bytes must not be reported as reclaimed space.
- `/Users/alina/Project/xforce-active-patch` was retired after its 90 tracked files/11 commits were verified in X-FORCE main and all 186 ignored run files were hash-verified in Rockfish; its remaining 43 ignored files were caches. This released about 218 MB locally.
- `/Users/alina/Project/xforce-paper` scientific payloads are fully mapped and removed locally. `data/` and `models/` (2,658 files / 6,116,060,927 bytes) point to `xforce_paper_package_20261130/`; `results/` and `local/` (5,341 archived files / 2,036,474,890 bytes plus 9 classified cache/metadata entries) point to `xforce_paper_legacy_payload_20261130/`. Exact source SHA checks passed before deletion and after archive transfer. The source directories contain only archive-pointer READMEs; two local `.claude` settings were retained separately.
- `/Users/alina/Project/DUAL-X-safe-core` was retired after a 2,056-path audit; its history bundle and a verified recovery tar are in `X-FORCE_data_archive/dualx_safe_core_checkout_retirement_20261130/`. The 166-file tar is 90,686,864 bytes; all normalized text and the M3 OOF variant matched the verified Git/archive content. The checkout removal freed 1,949,786,112 bytes on the first filesystem check.
- `/Users/alina/.codex/worktrees/migrationbench-unified-20261121` was retired after the scoped R11–R17 catalog/archive reconciliation; allocated directory usage before removal was 6,283,841,536 bytes. The separate R1-consolidation worktree was retired after its 525 unique blobs were confirmed in Rockfish archives, freeing about 762,769,408 bytes. The canonical-consolidation worktree was retired after mapping all source files and the unique Fig. 1 rerun PDF/SVG, freeing about 1,858,150,400 bytes. The three superseded local figure/ablation/NEB branches were removed after path/blob comparison; their disposition is in `BRANCH_DISPOSITION_20261201.json`.
- The 41-file local manuscript variant is archived separately and labeled `UNVERIFIED_LOCAL_VARIANT`; it is not used to overwrite the submitted paper. The R13–R17 evidence archive includes the 529 unique MD outputs, scoped manifests/scripts, compact NEB/SHAP files, seven large-file review reports, and two Fig. 1 rerun derivatives. Broad mixed-owner scans, stale SQLite copies, transport packs and reproducible caches were explicitly excluded from import.
- The active desktop workspace `/Users/alina/Documents/ChatGPT/Wiley-MigrationBench` remains untouched on `master@ffa168c`. It has 20 tracked modifications, 12,719 untracked files (~17.17 GB), 23 ignored files (~599 MB), no configured remote, and two tracked paths that cannot be read at their indexed paths. Its five branch-only model/figure assets have exact Rockfish archive matches; the rest remains a working-tree review set, not a canonical PR.

## Remaining gates and author decisions

1. **Manuscript authority:** the submitted 2026-11-09 source (`334260c`), older 2026-10-14 candidate (`51cb06f`), and archived local variant (`8fd83b6`; 524/495-line main/SI sources) differ. The local variant is preserved as `UNVERIFIED_LOCAL_VARIANT`; none proves today's live Overleaf state. Please provide/export the current Overleaf version or identify the authoritative snapshot before any manuscript replacement.
2. **Active desktop working set:** choose whether the 17.17 GB dirty `master` workspace should remain a separate working copy or be curated into selected Rockfish archives/PRs. It is currently untouched; I did not stage, delete, or rewrite its untracked or modified files.
3. **Checkpoint retention:** 2,997 intermediate checkpoints remain held pending lineage and duplicate mapping. Choose a keep-best/keep-final rule only after that map is complete; no checkpoints were removed in this pass.
4. **DUAL-X active-learning gate:** use MigrationBench signals only as diagnostic/proposal inputs until a predeclared matched held-out experiment demonstrates gain. Keep the signal → failure mode → next-round decision → new checkpoint → comparable evaluation chain explicit, with negative/failed runs in the denominator.
5. **Historical 574-large-file gap:** the aggregate 535 WFC + 39 mixing count has no preserved path list; the exact file-by-file disposition cannot be reconstructed from current evidence. It is recorded as an unresolved historical provenance gap, not a current deletion candidate.
6. **Small root artifacts:** two version-like filenames (`=0.4.0`, `=3.1.0`) and several source/run links remain unresolved in the Scratch16 R2 direct-child map. They were preserved, not moved or deleted.

This report is a dated map, not a claim that the MigrationBench matrix is complete, the live Overleaf source is reconciled, the historical 574-file gap is closed, or DUAL-X has demonstrated active-learning gain.
