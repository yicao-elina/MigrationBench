# Rockfish project and folder map — R31 delta

**Baseline:** the scoped R2 metadata snapshot on 2026-11-30 15:40:39–16:04:37 UTC, summarized in [R30](PROJECT_AND_FOLDER_STATUS_20261201_R30.md).  
**Scope:** `/data/pclancy3/yi`, `/scratch4/pclancy3/yi`, and `/scratch16/pclancy3/yi` only. No other users' directory trees were scanned.  
**R31 method:** targeted post-R2 path checks and a read-only retirement-audit replay; not a recursive replacement for R2 and not a live or atomic inventory.

## Canonical repository refresh

MigrationBench PR [#55](https://github.com/yicao-elina/MigrationBench/pull/55) merged at `5dc899f4b5b5a5617fca55c2d81b463f71f5d694`; its `test-and-audit` check passed. X-FORCE PR [#15](https://github.com/yicao-elina/X-FORCE/pull/15) merged at `47fa8fd825a426daf75c906059644803cce0275e`; GitHub reported no checks for that documentation-only PR. Both existing Rockfish checkouts were clean before applying verified incremental Git bundles and are now clean on only `main`, synchronized to those same heads. The [R2 sync receipt](ROCKFISH_CANONICAL_GIT_SYNC_20261201_R2.md) records bundle hashes, fast-forward method, and removal of the temporary Git build.

## What changed in the visible map

R2 captured 329 direct children under Scratch16. A later `os.listdir` comparison found exactly three additional direct children. The two loose files and the new dated audit directory are now mapped below; R2's database and family totals remain unchanged and must not be treated as containing them.

| New direct child | Current role | Evidence / disposition |
|---|---|---|
| `.retirement_audit_md_path_search.py` (2,062 B) | Read-only exact-SHA comparison of the personal Cr–Sb₂Te₃ `md_path_search` tree against the historic R11 catalog | Ran once on 2026-12-01; outcome summarized below. Keep the script with its input manifest and result record. |
| `.retirement_audit_md_path_search_manifest.tsv` (340,084 B) | 2,563 expected paths, byte counts, and SHA-256 values | Input to the audit; keep. The script currently hard-codes this root path. |
| `intercalation_switch_audit_20261130/` | Separate dated Cr–Sb₂Te₃ intercalation project audit and pilot evidence | 1,768 files, 228 directories, 44 symlinks, 79,891,919,058 logical bytes at the targeted metadata walk. No move or deletion was made. |

## Intercalation project hierarchy

This is a project/evidence package, not a Git checkout and not a branch of MigrationBench or X-FORCE. Its canonical material source is `/scratch16/pclancy3/yi/1-Cr-Sb2Te3/DATA_ASSETS/`; the dated audit is registered there as the append-only source `intercalation_audit_v2`. Portal receipts preserve earlier snapshots. Its independent hierarchy is:

```text
/scratch16/pclancy3/yi/intercalation_switch_audit_20261130/
├── evidence/                 earlier audit snapshot; retain as history
├── evidence_v2/              frozen final audit/report/inventory/registry version
│   ├── CURRENT_STATE.json     status and dated scheduler observation
│   ├── registry/output/       intercalation_evidence.sqlite + build receipt
│   ├── queries/               project-specific evidence queries
│   ├── inventory/             input, figure, AIMD, model, and catalog manifests
│   ├── pilots/                receipts, logs, and physical-run outputs
│   └── receipts/              append-only portal and transfer receipts
├── inventory/                 prior inventory snapshot and v2
├── pilots/                    large QE/NEB/AIMD working outputs and restarts
├── pointers/L0..L5/           symlink navigation with provenance companions
├── receipts/                  filesystem/transfer receipts
├── scripts/                   audit, validation, registration and reproduction
└── transfer/                  portable, checksummed evidence transfer bundle
```

Targeted metadata shows 1,768 files / 228 directories / 44 symlinks, totaling 79.89 GB logical; `pilots/` accounts for 79.63 GB. Major pilot groups are QE NEB adaptive (29.4 GB), QE NEB WFC (29.4 GB), endpoint continuation (9.80 GB), endpoint high-memory (5.87 GB), and NEB continuation (5.13 GB). Eight `.wfc1.dat` files are each 4,859,111,436 B. These are restart-bearing pilot outputs and were **not** part of the prior 4,298-file WFC/mixing cleanup. They remain held.

`evidence_v2/CURRENT_STATE.json` records `DELIVERED_AUDIT_AND_ROADMAP_PHYSICAL_PILOTS_HOLD`, no accepted physical KMC events, no human scientific signoff, and an empty active-job list captured at 2026-11-30 23:12 UTC. The current Rockfish login does not have `squeue`, so that captured queue state was not refreshed during R31. The last recorded NEB job 33370202 was intentionally cancelled incomplete; its barrier is not accepted. The v2 database has 45 legacy NEB index rows, 32 retained events, and 320 event-gate records. None are promoted to accepted physical KMC events. The registry snapshot is reported as `quick_check=ok`, zero foreign-key violations, and retains separate claim, gap, figure, NEB, AIMD, and pilot lineage tables.

**Recommended boundary:** keep this audit self-contained on Scratch16, use `evidence_v2/` as immutable delivered evidence, and connect its material/model/source IDs through the shared portal and read-only SQL federation. Do not merge its pilot payloads or project report into either code repository. When pilots are continued, write a new dated run version rather than editing the frozen v2 evidence.

## Cross-element training and model storage

The two existing Scratch16 roots form a three-seed campaign, outside the 15-model submitted Revision 1 paper matrix:

```text
/scratch16/pclancy3/yi/
├── cross_element_generalization_final_20261004/
│   └── broad_roster_ft_seed123_final_epoch/       seed 123; 1,000 epochs
└── cross_element_generalization_seeds_20261004/
    ├── broad_roster_ft_seed456_final_epoch/       seed 456; 1,000 epochs
    └── broad_roster_ft_seed789_final_epoch/       seed 789; 1,000 epochs
```

The inventory contains 3,000 epoch files, with no missing epoch numbers observed. The 3 final epoch-999 checkpoints are distinguished from 2,997 intermediate checkpoints (epochs 0–998), totaling 889,524,761,151 logical bytes. The intermediate checkpoint payload hashes have not been computed. Keep them held; equal names, sizes, neighboring epochs, or timestamps do not establish duplicates. The three final checkpoint/model/compiled-output groups and four shared inputs have recorded and rechecked hashes. Test RMSE rows (seed 123: 27.8/492.5; 456: 25.8/310.8; 789: 31.8/1069.7 meV/atom and meV/Å) now have exact Rockfish log locators at lines 1079–1084, with 767 test configurations per log; they remain log-reported rather than independently recomputed. R1 contains historical Slurm rows (`COMPLETED`, exit `0:0`, captured 2026-11-25) for seed 123 and array tasks 456/789; this is not live scheduler state and does not establish scientific acceptance. Seed 456 also has a conflicting job token (`31585681`) in a prior source-log record versus R1's array task `31585322_456`; it remains unresolved. Known configuration/data-key warnings remain.

The existing `cross_element_checkpoint_r1` SQL is an immutable file inventory and scheduler snapshot, not a complete run/result database. The additive `cross_element_checkpoint_r2` package now adds first-class run, model-lineage, input/output, metric, warning, and source-hash relations. Its Rockfish SQLite snapshot is `/scratch16/pclancy3/yi/MigrationBench_data_archive/training_checkpoint_inventory_snapshots/20261130_r2/cross_element_campaign_r2.sqlite` (151,552 B; SHA-256 `1907acdcf68b5eea62994d5e1275b7ef6e933369a9193d0d682618d70cf3be97`; `quick_check=ok`; FK violations 0). An itemized transfer receipt records the remote SHA comparison and row counts. The overlay preserves `NOT_COMPUTED` for the 2,997 intermediate payload hashes and does not rewrite the frozen model registry or R1 snapshot. Read-only queries QXE01–QXE07 are in the source repo's `analysis/revision1_evidence_bridge_20261126/cross_element_checkpoint_r2/queries.sql`; they are run directly against the compact snapshot so the existing 11-source SQLite federation stays within its attachment limit.

## Completed read-only audit for the loose Cr–Sb₂Te₃ inputs

The paired root files were not deleted or moved. The script stat-checked 2,563 manifest paths; the manifest's expected sizes sum to 146,557,611 B. It opened and hashed only the 1,750 present rows with matching sizes (13,705,876 B), then made exact-hash lookups for the non-exact data rows in the read-only R11 catalog:

| Outcome | Paths | Listed bytes |
|---|---:|---:|
| Exact path/size/SHA match | 1,750 | 13,705,876 |
| Size mismatch | 16 | 99,196,231 |
| Missing from the current personal subtree | 797 | 33,655,504 |

Among 581 non-exact data/trajectory rows (132,122,367 listed bytes), the R11 artifact table returned zero exact SHA matches. The largest current size mismatch is `phase2_smd/results/phase2_smd/trajectories/unique_010__to__unique_232/forward/replica_02.traj`: manifest size 99,186,961 B, current size 321,887,566 B. The 797 absent paths are not assumed deleted; they may have moved, been renamed, or never existed at the inspected path. This audit establishes neither safe deletion nor an archive match. Preserve all current data and the input pair until missing/mismatch paths are mapped or explicitly dispositioned.

The audit's exact command was `python3 /scratch16/pclancy3/yi/.retirement_audit_md_path_search.py`. The script SHA-256 is `bdb065d39efbbec1473042597ac6c59704c7fcd5368682abb7d8aacfb7f21980`; the manifest SHA-256 is `df17ad49b092322a4aee30ad603fb29e92b32d0228febcbcd87009b1296e9ed9`. Its outcome is summarized here; the script and manifest remain at their original paths so the current hard-coded manifest path keeps working. The old R11 snapshot is an input to the audit, not a new unified project database.

## SQL and evidence architecture — current map

| Layer | Canonical location | Role / current boundary |
|---|---|---|
| MigrationBench source | `MigrationBench/` | One clean Git `main` for code, compact manifests, schemas, queries, reports and review figures. |
| MigrationBench payload archive | `MigrationBench_data_archive/` | Large trajectories, models, run outputs and immutable source-specific SQLite snapshots. |
| X-FORCE source | `X-FORCE/` | One clean Git `main` for Paper 1, DUAL-X Safe-core, bridges and SQL contracts. |
| X-FORCE payload archive | `X-FORCE_data_archive/` | Large model/input/output payloads, checksummed manifests and domain-specific SQLite snapshots. |
| Cr–Sb₂Te₃ shared material portal | `1-Cr-Sb2Te3/DATA_ASSETS/` | Append-only source registry; connects material, files, model membership and audit source IDs. |
| DUAL-X campaign workspaces | `dualx_al_20261129/` | Versioned active-learning diagnostics and sparse v14 runs; not a completed 414-result matrix. |
| Intercalation switch audit | `intercalation_switch_audit_20261130/` | Frozen v2 audit plus separate restart-bearing pilots; linked to portal, not folded into code repos. |
| Cross-element MACE runs | `cross_element_generalization_*_20261004/` | Shared three-seed training/evaluation payloads; large intermediate weights remain held. |

The resulting infrastructure is layered rather than one copied mega-database: source-specific immutable registries keep their native grain; Git stores compact schemas/importers/query contracts; archives store the large bytes and manifests; read-only federation joins claims, figures, runs and source IDs without flattening incompatible result definitions. The cross-project reuse contract should identify each record by source snapshot, campaign/task, structure or split, protocol, model family plus exact checkpoint SHA, seed, run, metric grain/units, QC or failure mode, and claim/figure links. Reuse into DUAL-X should be a pointer to a MigrationBench observation with its original status, not a copied row promoted to a new result. A proposed active-learning cycle can then link `diagnostic → observed failure mode → decision/rationale → selected labels → new checkpoint → matched evaluation`, while leaving the cycle unproven until the matched evaluation demonstrates gain. MigrationBench's submitted 120 finite records, its sparse R4 coverage, and DUAL-X's 414 planned / 80 observed rows remain separately queryable.

Completion still requires the R2 run/metric overlay, direct claim-to-figure linkage repair where absent (X-FORCE Paper 1 Q04 currently finds zero direct claim-to-figure links), unified source manifests, and independent science/status gates. CI success or SQL integrity does not imply a complete scientific matrix.

## Decisions and blockers for the owner

No decision is needed to preserve the current hierarchy or continue building read-only mappings. The following choices remain genuinely owner-level:

1. Whether the separate GitHub `pclancy-lab/DUAL-X` repository should be archived. Its Safe-core content is mapped to X-FORCE, but the standalone repository still exists.
2. Whether the dirty desktop `Wiley-MigrationBench` tree (20 tracked modifications, 12,719 untracked paths, about 17.17 GB) remains a working copy or is selectively reconciled. It has no remote and was left untouched.
3. Which of the three manuscript snapshots is authoritative (submitted source, older candidate, or local unverified variant) and what current Overleaf export should be used.
4. Retention policy for 2,997 un-hashed intermediate MACE checkpoints and the eight intercalation QE WFC restarts. No cleanup is supported until exact lineage/restart need and hashes are resolved.

The historic 574-file aggregate cleanup gap and 797 missing `md_path_search` paths cannot be reconstructed from available item-level deletion receipts. They are recorded as provenance gaps and are not presented as work completed by this pass.
