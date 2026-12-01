# Personal research-root deep inventory and archive candidates — R44

**Captured:** 2026-12-01 UTC. **Scope:** `/data/pclancy3/yi`, `/scratch4/pclancy3/yi`, and `/scratch16/pclancy3/yi` only. This report queries the archived exact-owner R4 SQLite snapshot and the local dirty-worktree metadata reviewed this session; it does not perform another filesystem crawl or delete/move any payload.

## Current Scratch16 mainline context

At the time of this snapshot, MigrationBench GitHub/Scratch16 `main` is `70d239e7701450222af843c938286e11935c2bf2` (R18 receipt) and X-FORCE GitHub/Scratch16 `main` is `a532d9a1338dac85ad48215ffae5efe68cd36e43` (R10 receipt). Both canonical checkouts contain only `main`; tracking refs were aligned from the validated incremental bundles and both trees report clean. R42 is the overall hierarchy, paper-source and cleanup report; R43 is the preceding dual-head receipt map.

## `/data` and `/scratch4` folder-level view

All sizes below are logical regular-file path sums from `owned_yi_inventory_20261201_r4.sqlite`, not allocated quota or unique inode storage. The R4 snapshot has no content hashes, does not follow symlinks, and had zero scan errors.

### Durable personal data root

| First-level folder | Files | Logical GB | Interpretation from the existing tree |
|---|---:|---:|---|
| `flare-data` | 48,025 | 202.55 | Largest science-data area; subproject folders include Cr–Sb₂Te₃, WSe₂ growth and PbS quantum dots |
| `.conda` | 598,792 | 45.72 | 34.01 GB under `envs/` and 11.71 GB under `pkgs/`; environments and package cache, not presumed stale |
| `cyqe` | 2,786 | 2.22 | Personal Quantum ESPRESSO source/work tree |
| `26ICLR` | 2,512 | 1.60 | Dated ML/research project tree |
| `LLM` | 1,589 | 1.48 | Model/software area |
| `mylammps` | 16,230 | 1.47 | Source and build tree |
| `other` | 465 | 1.33 | Mixed remaining content; needs classification by its own manifest |
| `ONCVPseudoPack` | 905 | 0.50 | Pseudopotential source/package collection |
| `ycao-pip` | 606 | 0.45 | Python package/source tree |
| `25npj_CM`, `tools`, `phonopy`, `26npj2D`, `archive`, `matlab-yi`, and other roots |  | <0.40 each | Smaller project/tool/history roots |

Within `flare-data`, the largest first-level project roots are `1-Cr-Sb2Te3` (186.34 GB), `sb2te3-cr` (8.25 GB), `2-WSe2-growth` (6.00 GB), `3.PbS_QD` (1.65 GB), and `example` (0.32 GB). The Cr–Sb₂Te₃ subtree divides by folder label as follows:

| Cr–Sb₂Te₃ folder | Files | Symlinks | Logical GB |
|---|---:|---:|---:|
| `3.neb` | 4,316 | 769 | 52.26 |
| `1.pwrelax` | 13,122 | 130 | 50.25 |
| `3.fine-tuning` | 9,059 | 33 | 30.63 |
| `1.2_bands` | 2,022 | 21 | 20.31 |
| `4.lmp` | 510 | 57 | 13.97 |
| `2.aimd` | 1,783 | 73 | 11.59 |
| `4.md` | 1,892 | 0 | 4.86 |
| `2-2.cpmd` | 73 | 0 | 0.87 |
| `doc` | 6,796 | 0 | 0.62 |
| remaining folders/files |  |  | 0.98 |

These names reveal useful campaign strata for navigation; they do not prove that an output is current, publishable, or safe to remove. In particular, the 769 symlinks under `3.neb` are counted but their targets are not traversed by this table. The active next step is manifest-to-run mapping, not broad relocation of this 186 GB tree.

### Fast scratch root

`/scratch4/pclancy3/yi` is a small distinct tree: `2.Cr-Sb2Te3` has 2,843 files / 378.59 MB, `3.WSe2` has 31 files / 4.37 MB, and `cluster_recipes` has one tiny file. Keep it separate from `/data`; its purpose is fast-scratch work and reusable cluster setup.

## Dirty desktop copy: high-value untracked groups

The separate old desktop worktree remains a noncanonical, no-remote `master` copy with 20 modified tracked paths plus 12,719 untracked files / 17.17 GB. No content was merged or deleted. Only metadata, manifests and files at or below the documented size threshold were compared; large trajectory/render payloads were not reread or hashed.

| Local group | Files / logical size | Relation to canonical / Rockfish | Evidence status and treatment |
|---|---:|---|---|
| `analysis/task3_endpoint_only_neb` | 3,355 / 4.87 GB | Local Oct 19 folder has 2,751 files absent at that exact canonical Git path. Its `neb_fixed_vs_self_matrix_20261019` has 2,199 files / 4.83 GB; the Rockfish counterpart has 2,681 / 6.00 GB. Only 236 relative paths overlap; basename+size matches 2,140 paths, which does not prove equality. Release manifest SHA matches; local and Rockfish data indexes differ. | Keep both payloads until exact path/hash reconciliation. Fixed-path and endpoint-only self-relaxed results remain separate. Status retains a DFT `COMPLETED_BUT_SCF_WARNING` boundary and missing grouped-A2 overlap audit; no DFT-ground-truth upgrade. |
| `analysis/cr_sb2te3_nafsi_style_20261026` | 404 / 4.26 GB | All local paths absent from canonical main | README points to Cr@Sb₂Te₃ 81-atom fixed-path render, but source geometry currently references the untracked Task3 folder and local Downloads tooling. DFT status is `COMPLETED_BUT_SCF_WARNING`. Map dependencies before a compact evidence/code PR; keep renders out of Git. |
| `analysis/neb_blender_visual_refinement_20261025` | 219 / 2.34 GB | All local paths absent from canonical main | R17 manifest, source/script hashes, QC, captions, and `CONDITIONAL PASS` review exist. Candidate is a compact manifest/code/caption/pointer PR; keep `.blend` and high-resolution renders in the archive. Caption conditions remain part of the status. |
| `artifacts/neb_blender_migration_20261024` | 164 / 1.05 GB | All local paths absent from canonical main | Has source/energy manifest, hash ledger and QC; independent visual review is pending. Do not promote the render status or commit all payloads. |
| `analysis/neb_cross_element_triptychs_20261024` | 1,124 / 109.83 MB | 775 new paths; 349 exact-path overlaps. The 61 apparent differences are TSV newline-style only (CRLF vs LF); values are byte-identical after newline normalization. | Unique files are mostly render history (219 PNG, 243 PDF, 215 SVG); 96 EXTXYZ are endpoint-input variants. R02 has 108 MACE rows/1,080 profiles/125 attempts and a 39-output visual review PASS; QE profiles remain provisional diagnostics. Do not merge the newline-only files or whole render bundle. The unique R02 final-review note is superseded by canonical `data_review_R03_final.md` (PASS) with R03 manifest hashes and the same SCF-warning/failed-SCF diagnostic boundary; it should not be imported. |

Other large untracked clusters include `artifacts/neb_blender_migration_20261024` and `analysis/task3_endpoint_only_neb`; these are not candidates for wholesale `git add`. In the triptych group, the 775 unique files are 219 PNG (66,055,961 B), 243 PDF (9,493,162 B), 215 SVG (8,363,949 B), 96 EXTXYZ (488,440 B), one R02 Markdown review (6,080 B), and one historical Slurm script (971 B). Keep source scripts, compact tables, manifests, SQL queries and scientific-status notes in code; keep `.blend`, trajectories, large images, checkpoints and outputs in campaign archives with exact path/hash pointers.

## Cleanup and merge progress

- R42/R43/R18/R10 receipts confirm two canonical Scratch16 repositories on `main`: MigrationBench and X-FORCE. PR #72/R17 updated the hierarchy and Overleaf comparison; PR #24/R10 refreshed DUAL-X's MB source pin; PR #73/R18 recorded the two current main heads.
- Local PR #49 and #50 topic branches were merged and removed after verifying their commits were reachable from main. The clean #50 worktree was removed. The #49 checkout has no topic branch but remains detached at current main because ignored `.venv` (483 MB), compiled manuscript PDFs and caches have not been retired.
- The old dirty desktop copy remains intact; it has no valid pushable branch and has missing tracked files. The archived divergent Git bundle remains a source for selective evidence only, not a tree replacement.
- The authorized 4,298-file WFC/mixing cleanup and 1.97 GB transfer cleanup remain evidenced. No new `/data`, `/scratch4`, or science-payload deletion was made in this update.

## Work queue and owner decisions

1. No triptych merge is indicated: the 61 differences are newline-only, the R02-only review is superseded by canonical R03, and the 96 endpoint variants need exact-execution manifest links before any archive import.
2. Reconcile the Task3 local/remote directory maps and exact hashes before retiring either copy; don't infer duplicate equality from a basename/size match.
3. Resolve the Fig. 5 `Forward peak` versus `Barrier` source/definition before changing the paper.
4. User policy remains needed for the 2,997 unhashed intermediate MACE checkpoints (~889.5 GB), eight intercalation WFC restarts (~38.9 GB), and three grouped-A2 duplicate paths (~1.78 GB).
5. Retain the dirty desktop source until its 9,857 absent-path files have been reviewed and destinations verified. Decide separately whether to retire the detached #49 checkout and its 483 MB environment/PDFs.

No operation in this report scans another user's path. The source snapshots and query definitions are in `analysis/owned_yi_inventory_20261201/queries.sql`; use the R4 sidecar in `MigrationBench_data_archive/storage_audits/owned_roots_metadata_refresh_20261201/final_20261201_r4/` for repeatable read-only first-level and large-file queries.
