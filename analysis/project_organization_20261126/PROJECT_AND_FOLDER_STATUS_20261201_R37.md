# Rockfish project hierarchy and direct-root inventory — R37

**Captured:** 2026-12-01 UTC. This delta updates R36 with the current GitHub/Scratch16 mainline checkpoint and a row-level, queryable inventory of the 108 regular files directly under `/scratch16/pclancy3/yi`. It does not rescan `/data` or `/scratch4`; their latest exact-owner metadata is in R36/R33.

## Project-level layout

The canonical work area contains two code repositories and their separate data archives, alongside independent dated campaign roots:

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                    canonical MB code + paper/evidence tooling (Git main)
├── MigrationBench_data_archive/       MB runs, checkpoints, SQL snapshots, audit/sync receipts
├── X-FORCE/                           canonical DUAL-X code + reuse/evidence interfaces (Git main)
├── X-FORCE_data_archive/              DUAL-X run/model payloads, SQLite and archive receipts
├── dualx_al_20261129/                 seven indexed workspace roots; ws6 missing/incomplete
├── revision1_migrationbench_runs/     Revision 1 campaign outputs and source lineage
├── cross_element_generalization_*/    shared three-seed training/evaluation campaign
├── NEB/, DFT/, grouped-A2/, MD/, Scratch-Lmax1/
│                                      independent scientific campaigns; preserve run identity
├── intercalation_r0r1_20261130/       active intercalation campaign
├── intercalation_switch_audit_20261130/
│                                      frozen audit plus physical pilot holds
├── 1-Cr-Sb2Te3/DATA_ASSETS/           shared material-data portal
├── PolymerNetwork/, FLARE/, Smoke-Tests/
│                                      separate project/tool areas
└── 108 direct-root regular files       now individually inventoried; unresolved candidates held
```

This hierarchy is navigable and the two repositories are the only canonical code roots. The payload archive is not a Git repository, and campaign directories are not duplicate checkouts. Cross-project reuse must link exact model/checkpoint, task/run/input, diagnostic/failure, acquisition or retraining action, outcome, and manuscript object; current records establish partial reuse context, not measured active-learning gain. R36 contains the broader folder-level, SQL-layer, cleanup and science-status map.

## Canonical Git checkpoint

| Repository | GitHub and Scratch16 `main` | Remote branches / open PRs | Verification |
|---|---|---|---|
| MigrationBench | `6e298923f5a0b708deaa1643cbd029565f71f65c` | only `main`; 0 open PRs | local canonical worktree and Scratch16 checkout clean; R10 bundle fast-forward receipt |
| X-FORCE | `04e9a5088c669c00054653a19acd136d2012de03` | only `main`; 0 open PRs | local canonical worktree and Scratch16 checkout clean; R8 bundle fast-forward receipt; PR #21 branch cleanup receipt |

The earlier R36 report's MigrationBench `746246d2`/R9 table is superseded by this checkpoint. MigrationBench R10 receipt and bundle are under `/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/canonical_mainline_sync_20261201_r10/`; X-FORCE R8 is under `/scratch16/pclancy3/yi/X-FORCE_data_archive/storage_audits/canonical_mainline_sync_20261201_r8/`. Bundle/receipt hashes and report hash are recorded in the corresponding receipt, and GitHub remote branch listings were checked after cleanup.

## Direct-root file inventory

The direct-child-only `os.scandir`/`stat` observation captured `2026-12-01T05:46:45.290101Z` found **108 regular files / 636,384,960 logical bytes**, all owned by `ycao73`. No recursion or payload reads/hashes were performed for this observation; bytes are path logical sizes, not allocated quota. One row per basename is in [`SCRATCH16_ROOT_FILES_R1.tsv`](scratch16_root_files_r1/SCRATCH16_ROOT_FILES_R1.tsv); the read-only query index, schema, importer and package boundaries are in [`scratch16_root_files_r1/`](scratch16_root_files_r1/README.md).

| Mapping status | Rows | Logical bytes | Meaning |
|---|---:|---:|---|
| Mapped | 6 | 621,446 | Role/reference sufficiently supported; not a science-acceptance judgment |
| Partial | 52 | 635,578,082 | Project-family likely, exact source/run or safe destination incomplete |
| Unmapped | 7 | 13,172 | Exact campaign/source unknown |
| Possible active use | 43 | 172,260 | Workflow/script hold pending references; not a confirmed running job |

Current exact-owner Slurm query returned 34 jobs. None used this root as working directory or invoked the checked root launchers. This is only current-state evidence and does not rule out historical paths or external processes.

Four files have exact-SHA duplicate evidence in the existing R2 record: `MANIFEST.tsv`, `SHA256SUMS.txt`, and `archive_verification.json` match X-FORCE archive sidecars; `compute_soap_pca.py` matches the tracked MigrationBench analysis script. They remain at the root until path-reference closure and an explicit archive-retirement receipt are prepared. The current root inventory package does not itself hash any file.

High-impact unresolved items remain held: `.migrationbench_unified_main_20261123.bundle` (256,342,449 B; refs/reachability unchecked), `r-base_4.4.2.sif` (343,195,648 B; project association unclear), the 32,978,300 B QE PDOS output (run unknown), and the 925,806 B basin-switch input tar (contents not inspected). Six MSD/VACF outputs have a model/date correspondence to a canonical figure manifest but lack root-file SHA/attempt linkage. Launchers with same-basename tracked copies have not been byte-compared. The potentially destructive `0-rm_r.sh` and `clean_up.sh` were neither read nor executed. **No file was moved or deleted in this inventory update.**

## SQL and provenance boundary

R1 SQLite is intentionally a compact metadata index for root-folder cleanup decisions. It has one snapshot and 108 file observations, keeps mapping status separate from job/science status, and exposes summary/hold queries. It is not the scientific provenance catalog, not the full 778,675-row `/data` + `/scratch4` owned-root inventory, and not a complete manuscript claim graph. The shared research database layers and current missing-claim counts remain as documented in R36. No SQL row upgrades a model run, trajectory, figure or manuscript claim to scientific acceptance.

## Remaining decision and cleanup queue

No new owner-level choice is required to keep the current hierarchy. The next reversible work is to verify the bundle's refs, compare root scripts to their tracked copies by SHA, identify the R/SIF and QE/PDOS source runs, inspect the compact basin-switch archive, and reconcile the six MD exports to attempt/source IDs. The four exact duplicates can then be archived with a new receipt once direct-path references are closed. Do not clean up workflow scripts or raw scientific candidates based only on names or age.

The decisions inherited from R36 remain: retention for 2,997 un-hashed intermediate MACE checkpoints and eight intercalation WFC restarts; retirement of three exact-duplicate grouped-A2 MD paths (only after any jobs/processes are ruled out); which Overleaf snapshot is authoritative; whether/how to reconcile the dirty desktop `Wiley-MigrationBench` copy; and whether to archive the separate `pclancy-lab/DUAL-X` repository. R36 explains the evidence and status boundary for each.
