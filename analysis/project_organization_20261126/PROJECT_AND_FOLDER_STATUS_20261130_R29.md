# Rockfish personal-root project and folder status — R29

**Snapshot window:** 2026-11-30 15:40:39–16:04:37 UTC (login03); targeted follow-up checks through 16:10 UTC.  
**Scope:** only `/data/pclancy3/yi`, `/scratch4/pclancy3/yi`, and `/scratch16/pclancy3/yi`. No other users' directory trees were scanned.  
**Method:** sequential, metadata-only `lstat`; no file contents read and no symlinks followed. The walk is not an atomic filesystem snapshot.

## Executive status

- MigrationBench `main` and X-FORCE `main` are clean on Rockfish and GitHub at `abea62717ac1f43fa56e3ca7968010525bd50a5b` and `075b6824c857b65342cd9b6e1c174ef0b38d480d`, respectively. Each repository exposes only `main` and has no open PR. MigrationBench PR #46 and X-FORCE PR #12 passed checks and merged; their local feature branches were removed. The separate `pclancy-lab/DUAL-X` PR #1 remains open.
- The Rockfish metadata snapshot records **1,039,236 rows** across the three authorized roots, zero traversal errors, `quick_check=ok`, and zero foreign-key violations. `/data` and `/scratch4` were unchanged from R1. Scratch16 grew by **74,501,878,755 logical bytes** at the R2 cutoff, mostly from the dated `dualx_al_20261129/` project directory.
- Exact QE restart basename query (`*.wfcN`, `wfc*.dat`, `*.mixN`) over R2 returned **0 candidates and 0 bytes**. No new restart files were deleted in this pass. Historic cleanup totals remain supported only by their dated receipts; no post-cleanup quota delta was measured.
- The focused QE mixing evidence package is now in MigrationBench main (PR #45, merge `2e1931f`). The complete old local checkout remains on hold because many other historical paths there are not mapped.
- The earlier 1,592-path QE/mixing candidate snapshot is reconciled in the Rockfish catalog: 1,584 nonempty files have `DELETE/VERIFIED` receipts, and 8 zero-byte placeholders have cleanup/hold records; all 1,592 paths are absent from the later scoped `/data/pclancy3/yi` inventory. The raw candidate TSV is not separately archived, but the SQL snapshot plus item-level receipts preserve the path decisions.
- X-FORCE PR #12 and PR #13 merged after guardrails passed. Paper 1 source, 186 ignored run files, SQL indexes, Safe-core evidence, and a full `xforce-paper` source kit are now represented in one canonical repo plus dated Rockfish archive roots. All 5,341 `results/` and `local/` scientific files are archived and indexed; local results/local files were removed after full source rehash and remote verification, freeing another 2,036,502,086 logical bytes. The earlier 2,658 data/model files were also archived and their local duplicates removed (~5.7 GiB).
- DUAL-X Safe-core remains a separate, pending subtree integration. Its two unique raw inputs and three checkpoint hashes already resolve to Rockfish archives. Its 74 hidden-state arrays are archived at `/scratch16/pclancy3/yi/X-FORCE_data_archive/dualx_safe_core_20261130/` (519,816,891 bytes; all SHA-256 checks pass; root mode `0700`).
- **Scientific coverage remains incomplete:** the DUAL-X v14 design has 414 planned cells (23×18) and 80 run rows; these are DUAL-X records, not MigrationBench results. MigrationBench R4 has 44 model identities, 16 task definitions, 110 sparse coverage rows, 229 mixed-grain result summaries, and 16 lineage-run rows. The submitted Revision 1 paper separately reports 15×8=120 finite records. These source grains must remain distinct.

## Canonical Scratch16 layout

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                         canonical Git repo, main @ abea627
│   ├── paper/revision1/                    frozen submitted source (Overleaf sync @ 334260c)
│   ├── paper/revision1_candidates/         separate, older candidate source @ 51cb06f
│   ├── analysis/.../yi_mix_repro_review_20261123/  65 scoped QE/mixing evidence files + hashes
│   ├── analysis/migrationbench_asset_registry_20261025/  compact chart/data/model registry + SQLite queries
│   ├── analysis/manuscript_claim_evidence_matrix_revision1_20261125/  paper claim/evidence matrix
│   └── analysis/project_organization_20261126/     versioned maps, schemas, and queries
├── MigrationBench_data_archive/             raw runs, model payloads, SQL snapshots, audits
│   ├── provenance_catalog_snapshots/
│   ├── revision1_migrationbench_runs/
│   ├── revision1_md_fig6_table_s8_20261124/
│   ├── revision1_git_large_assets_20261124/
│   └── storage_audits/scoped_personal_root_inventories/20261130_r2/
├── X-FORCE/                                 canonical Git repo, main @ 0db31cf
│   ├── xforce/paper1_active_patch/           Paper 1 code, compact manifests, SQL contract
│   └── xforce/dualx_safe_core/               merged Safe-core source, SQL interface, compact manifests
├── X-FORCE_data_archive/                    large inputs, models, run evidence, SQL databases
│   ├── paper1_active_patch_20261130/         verified inputs + 186 runs + SQL R1/R2
│   ├── xforce_paper_package_20261130/       2,658 archived data/model files (6.12 GB)
│   ├── xforce_paper_legacy_payload_20261130/  5,341 results/local payloads + manifest + SQLite index
│   └── dualx_safe_core_20261130/             74 arrays + 5 raw evidence payloads + SQL snapshot
├── cross_element_generalization_seeds_20261004/  large shared model/checkpoint campaign
├── cross_element_generalization_final_20261004/  complementary campaign payloads
└── dualx_al_20261129/                       active-learning campaign, 74.23 GB
```

Git carries code, small manifests, schemas, SQL queries, reports, and reviewable figures. Large trajectories, checkpoint arrays, model weights, and full path inventories stay in the personal Scratch16 archive, with path/hash manifests. `/data` remains the user's source-data/software workspace; `/scratch4` remains a small active workspace. This pass did not move files out of either root.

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

R2 is an immutable scan snapshot, not a claim that every path added after 16:04 UTC is in its SQLite rows. The following excluded and post-capture paths were metadata-checked separately:

| Path or known exclusion | Files | Directory entries | Logical bytes | Notes |
|---|---:|---:|---:|---|
| Excluded prior R1 inventory package `.../20261126_r1/` | 18 | 1 | 496,125,465 | Existing personal-root inventory; excluded to avoid recursive self-capture |
| New R2 inventory package `.../20261130_r2/` | 6 | 1 | 502,211,196 | Stored after the scan; checksums cover database and sidecars |
| MigrationBench checkout delta after PR #45 | 138 | 41 | 1,763,476 | Folder rollup at 16:10 UTC vs R2; includes PR #45's 68 evidence files and Git metadata; predates PR #46 |
| `X-FORCE_data_archive/xforce_paper_package_20261130/` | 2,662 | 284 | 6,117,463,521 | 2,658 payloads + 4 archive metadata files; all payload hashes verified |
| `X-FORCE_data_archive/dualx_safe_core_20261130/` | 78 | 47 | 519,867,714 | 74 arrays + 4 archive metadata files; all payload hashes verified |
| `X-FORCE_data_archive/xforce_paper_legacy_payload_20261130/` | 5,341 payloads | nested source hierarchy | 2,036,474,890 payload | 5,350-row source inventory; 5,348 SHA checks passed; separate SQLite index `quick_check=ok`, FK=0; Q01–Q06 execute |

These records are deltas, not a second atomic whole-root scan. The full root R2 totals above remain tied to the 15:40–16:04 capture window.

### Database and provenance layers

The infrastructure has three complementary SQL layers rather than one overloaded database:

1. **Personal-root inventory and cleanup catalog:** the MigrationBench provenance catalog stores path metadata, inventory snapshots, cleanup batches/receipts, workflow records, and run-artifact links. The R11 source snapshot records 15 cleanup batches; the 2026-11-24 Scratch16 partial-snapshot cleanup is `COMPLETED` with its exact 1,966,440,448-byte file marked `DELETE/VERIFIED`. R2 is the newer metadata-only current-state snapshot for the three authorized roots.
2. **MigrationBench scientific evidence:** `analysis/migrationbench_asset_registry_20261025/` supplies the chart/data/model registry and SQLite queries; `analysis/manuscript_claim_evidence_matrix_revision1_20261125/` maps submitted claims to evidence/status. Rockfish R4 lineage/results overlay adds 44 model identities, 16 task definitions, sparse coverage/status rows, mixed-grain result summaries, and lineage-run records. Coverage rows are metadata, not metric observations; no attempt-linked 23×18 MigrationBench result matrix is complete. The separate 414-cell/80-run design is DUAL-X v14.
3. **X-FORCE Paper 1 evidence DB:** the immutable Rockfish R2 SQLite database links claims, runs, artifacts, figure panels, and panel sources. Q01–Q09 run with clean SQLite/FK checks. Direct claim-to-figure links still need a claim mapping pass; Q09 provides panel-level source paths now.

The stable join keys are repository/commit, campaign/run ID, model/checkpoint SHA-256, input/output SHA-256, and figure/table/claim IDs. Large payloads remain in the archive; SQL holds metadata, evidence links, and exact archive paths. This makes the split queryable while avoiding multi-gigabyte binaries inside Git or the small publication database.

## Project evidence and SQL status

### MigrationBench

- Submitted Revision 1 main/SI sources are frozen at Overleaf sync commit `334260c` (2026-11-09); no Revision 1 Git tag pins them. The checked GitHub candidate copy comes from older commit `51cb06f` (2026-10-14), is not the submitted release, was not compiled as a standalone tree, and does not establish the current live Overleaf state. Live Overleaf was not accessible in this pass.
- The submitted source reports **15 models × 8 tasks = 120** finite records. Separately, DUAL-X v14 has **23 models × 18 tasks = 414** design cells and **80 run rows** (40 inference and 40 Grad-CAM); those are DUAL-X records and do not complete MigrationBench coverage. MigrationBench R4's 110 sparse coverage rows and 229 summaries have different grains. Do not substitute one scope for another.
- The submitted manuscript cites a 1.52 eV canonical 81-atom/10-image QE NEB result while the recorded maximum force residuals are 0.38–3.2 eV/Å against a 0.03 eV/Å gate and the ledger says `EXCLUDE_FROM_PUBLICATION` / SCF warnings. Submitted MD labels also conflict: 11/15 runs are `SCIENTIFIC_FAILURE`, foundation runs are `TARGET_REACHED_PROVISIONAL`, and Table S8 / response Table R7 do not use aligned terminal wording. Submitted Fig. S2 caption describes a legacy panel while its image is the canonical in-gap panel. These are preserved audit findings, not rewritten conclusions.
- The six-group MD package remains a subset of the 15-model queue. The 2,997 intermediate checkpoints remain held pending content hashes, lineage, and a reviewed retention rule.

### X-FORCE / DUAL-X

- X-FORCE PR #10 merged the Paper 1 active-patch code/evidence; PR #11 added panel-level source mapping to SQL. The Rockfish SQL R2 database is `.../X-FORCE_data_archive/paper1_active_patch_20261130/paper1_evidence_r2.sqlite` (491,520 bytes, mode `0600`, SHA-256 `328d56d151619d5a75394674bd3ffad562451d447e7b8b155104f92c35ac5175`). It indexes 16 runs, 294 artifacts, 20 claims, 35 claim-file links, 7 figure panels, and 9 panel-source links; `quick_check=ok`, FK violations 0, and Q01–Q09 execute. Eight panel sources resolve to exact paths; the one unresolved source is a not-yet-run controlled-fault campaign. Q04 returns zero direct claim-to-figure links because current claim rows name data files; figure-panel sources remain queryable via Q09. The database does not promote prototype, failure, partial-lineage, or placeholder records to accepted science.
- DUAL-X Safe-core PR #1 is a distinct correlational M1–M6 study. Its 435 input rows reduce to two unique structures already SHA-matched to Rockfish; its three checkpoints are in MigrationBench/X-FORCE archive paths. One checkpoint labelled “foundation” is actually fine-tuned OMAT-FT. The source was curated into X-FORCE PR #12 and merged at `075b682`. Its 74 hidden-state arrays and five raw M1/M3 evidence files stay outside Git and are SHA-mapped in the archive. The Rockfish SQL snapshot `.../dualx_safe_core_20261130/provenance/dualx_safe_core_provenance_20261130.sqlite` is 1,847,296 bytes, mode `0600`, SHA-256 `05a58e3cd8bc35abed931331ace7b3f22dc6d317ac6eb2516a269c3036332ab0`; `quick_check=ok`, foreign-key violations 0. Four Safe-core tests passed in a clean checkout. Keep the findings diagnostic/associational, not causal.
- DUAL-X Safe-core PR #1 is a distinct correlational M1–M6 study. Its 435 input rows reduce to two unique structures already SHA-matched to Rockfish; its three checkpoints are in MigrationBench/X-FORCE archive paths. One checkpoint labelled “foundation” is actually fine-tuned OMAT-FT. The source was curated into X-FORCE PR #12 and merged at `075b682`; PR #13 adds the pinned MigrationBench reuse map and read-only query interface and merged at `0db31cf`. Its 74 hidden-state arrays and five raw M1/M3 evidence files stay outside Git and are SHA-mapped in the archive. The Rockfish SQL snapshot `.../dualx_safe_core_20261130/provenance/dualx_safe_core_provenance_20261130.sqlite` is 1,847,296 bytes, mode `0600`, SHA-256 `05a58e3cd8bc35abed931331ace7b3f22dc6d317ac6eb2516a269c3036332ab0`; `quick_check=ok`, foreign-key violations 0. Four Safe-core tests passed in a clean checkout. Keep the findings diagnostic/associational, not causal.
- The separate `pclancy-lab/DUAL-X` PR #1 was closed as superseded after its 224-path source manifest, five input/checkpoint assets, 74 arrays, and five raw evidence files were mapped into the canonical X-FORCE repo/archive. Its source branch was deleted; the source PR/head `175039d3b92f42f1ab05c24b2a4ce59130371120` remains available as history. The DUAL-X repository exposes only `main`.

## Cleanup, retention, and worktree disposition

- Prior authorized Revision 1 cleanup removed 3,817 WFC and 481 mixing-restart files (4,298 paths; 1,036,297,176,856 recorded logical bytes). R2 finds zero exact restart basenames in the scanned roots. No other-user paths were scanned.
- No new `/data` or `/scratch4` deletion was made. No quota delta is available; inventory allocated bytes must not be reported as reclaimed space.
- `/Users/alina/Project/xforce-active-patch` was retired after its 90 tracked files/11 commits were verified in X-FORCE main and all 186 ignored run files were hash-verified in Rockfish; its remaining 43 ignored files were caches. This released about 218 MB locally.
- `/Users/alina/Project/xforce-paper` scientific payloads are now fully mapped and removed locally. `data/` and `models/` (2,658 files / 6,116,060,927 bytes) point to `xforce_paper_package_20261130/`; `results/` and `local/` (5,341 archived files / 2,036,474,890 bytes plus 9 classified cache/metadata entries) point to `xforce_paper_legacy_payload_20261130/`. Exact source SHA checks passed before deletion and after archive transfer. Each source directory now contains only its archive-pointer README. Two local `.claude` settings were retained in a separate recovery folder.
- The old `migrationbench-unified-20261121` checkout remains held. Its 65-file QE/mixing evidence subtree is now in canonical MigrationBench main. The scoped QE cleanup candidate list and the 2026-11-24 SQLite partial-file cleanup are SQL-reconciled; PR #46 added the missing source receipts and safe importer to main. Remaining local-only run capture and historical audit artifacts are being checked for exact archive/Git mappings or documented supersession; out-of-scope mixed-owner scans remain excluded. Do not remove the whole checkout until that mapping is complete.

## Remaining gates and author decisions

1. **Live manuscript source:** the submitted 2026-11-09 source and the older 2026-10-14 GitHub candidate are both pinned, but neither proves today's live Overleaf state. To reconcile the current Overleaf paper, we need its current Git export/version or an authorized connected source.
2. **Checkpoint retention:** keep the 2,997 intermediate checkpoints until lineage/duplicate mapping is complete; later select keep-best/keep-final only with a reviewed retention rule.
3. **DUAL-X active-learning gate:** use MigrationBench signals as diagnostic/proposal inputs until a predeclared matched held-out experiment demonstrates gain. Report the signal → failure mode → next-round action chain and keep negative/failed runs in the denominator.
4. **Legacy workspace cleanup:** retain the old checkout until each remaining unique path is either merged/archived with hashes or explicitly marked superseded/out-of-scope. Global/mixed-owner inventories are not to be re-scanned or imported wholesale.

This report is a dated map, not a claim that the full matrix, live Overleaf reconciliation, all large-file mapping, or DUAL-X transfer experiment is complete.
