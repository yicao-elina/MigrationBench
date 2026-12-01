# Personal Rockfish project hierarchy and evidence status — R42

**Updated:** 2026-12-01 UTC. **Scope:** only `/data/pclancy3/yi`, `/scratch4/pclancy3/yi`, and `/scratch16/pclancy3/yi`. No other owners' directories are included. This report consolidates the current exact-owner inventory snapshot, Scratch16 R41/R16 receipts, Overleaf live-source capture R4, and the read-only desktop-worktree map. It is a navigation and status map; it does not promote any scientific result.

## The three storage roots

| Root | Role in the project | Latest recorded inventory | Organization state |
|---|---|---|---|
| `/data/pclancy3/yi` | Durable personal research/software home, with source repos, model/data projects, and archived campaigns | 673,601 regular files; 79,149 directories; 22,992 symlinks; 257,588,816,651 logical bytes; 270,846,348,800 allocated regular-file bytes; 575 files ≥100 MiB and 31 >500 MiB; zero scan errors in the Dec 1 exact-owner snapshot | Mixed project history. Keep the exact-owner metadata catalog as the map; no payload hashing or new deletions are implied. A strict QE WFC/mix filename check found zero candidates. |
| `/scratch4/pclancy3/yi` | Small fast-scratch area for selected calculations and cluster recipes | 2,875 regular files; 58 directories; 382,958,312 logical bytes; 403,117,056 allocated bytes; zero scan errors in the Dec 1 exact-owner snapshot | Three shallow groups: Cr–Sb₂Te₃ (`2.Cr-Sb2Te3`), WSe₂ (`3.WSe2`), and LAMMPS/FLARE cluster recipes. No strict WFC/mix candidates. |
| `/scratch16/pclancy3/yi` | Canonical project workspace, SQL/evidence archive, and dated campaign outputs | 330 immediate children; the R4 direct-child file index contains 104 regular files / 36,844,706 logical bytes | Canonical code roots are clean and GitHub-synced. Most experiments remain separate dated folders; only evidence maps and selected payloads have been organized into named archives. |

The `/data` and `/scratch4` catalog is a metadata-only snapshot captured at 03:25–03:34 UTC on Dec 1, not a live view. It did not hash file contents or follow symlinks. Its queue receipt only checked work-directory overlap at 03:44 UTC; it did not establish open-file or external-process absence.

### First-level logical-size rollup

The following uses the archived SQLite snapshot's read-only directory rollup, not a new filesystem crawl. Bytes are logical regular-file path sums, so hardlinks/duplicate paths can be counted more than once and these values are not quota release estimates.

| `/data/pclancy3/yi` folder | Files | Logical GB | `/scratch4/pclancy3/yi` folder | Files | Logical MB |
|---|---:|---:|---|---:|---:|
| `flare-data` | 48,025 | 202.55 | `2.Cr-Sb2Te3` | 2,843 | 378.59 |
| `.conda` | 598,792 | 45.72 | `3.WSe2` | 31 | 4.37 |
| `cyqe` | 2,786 | 2.22 | `cluster_recipes` | 1 | 0.002 |
| `26ICLR` | 2,512 | 1.60 | | | |
| `LLM` | 1,589 | 1.48 | | | |
| `mylammps` | 16,230 | 1.47 | | | |
| `other` | 465 | 1.33 | | | |
| `ONCVPseudoPack` | 905 | 0.50 | | | |
| `ycao-pip` | 606 | 0.45 | | | |

Within `.conda`, the index attributes about 34.01 GB to `envs/` and 11.71 GB to `pkgs/`. These are environment/cache contents, not confirmed stale data; use Conda-aware dependency and active-job checks before any reclamation. `flare-data` dominates the durable research tree and needs campaign-level subfolder classification before any broad movement.

## Scratch16 project/folder map

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                     only canonical MB code/paper/evidence repo; main
├── MigrationBench_data_archive/        MB raw runs, model/checkpoint records, SQL snapshots, receipts
├── X-FORCE/                            only canonical DUAL-X code/evidence repo; main
├── X-FORCE_data_archive/               DUAL-X payloads, SQLite snapshots, workspace/archive receipts
├── revision1_migrationbench_runs/      Revision 1 model/task experiment outputs
├── cross_element_generalization_*/     shared MACE training, checkpoint, diagnostic and evaluation runs
├── NEB/ DFT/ grouped-A2/ MD/ Scratch-Lmax1/
│                                       distinct physics/workflow campaigns; keep run identities separate
├── intercalation_r0r1_20261130/        active physical campaign
├── intercalation_switch_audit_20261130/ frozen audit and held pilot evidence
├── dualx_al_20261129/                  DUAL-X workspaces ws1–5, ws7–8; ws6 is absent/incomplete
├── shared_infrastructure/              retained environment archive; unmapped R 4.4.2 SIF
├── 1-Cr-Sb2Te3/, PolymerNetwork/, FLARE/, Smoke-Tests/, other tools/material projects
└── loose root files                   104-row metadata index; 6 mapped, 50 partial,
                                        5 unmapped, 43 conservative possible-active-use holds
```

`MigrationBench/` and `X-FORCE/` are the two canonical checkouts. Their adjacent `_data_archive/` trees are non-Git data roots. Dated campaign directories are working/output roots, not competing repositories; they should be connected to code, exact model, input, job/attempt, output, figure and claim by IDs, hashes and manifests. The 330 immediate children show that the *physical* campaign hierarchy is still fragmented even though the logical categories and two Git mainlines are explicit.

### X-FORCE / DUAL-X archive detail

The X-FORCE code repository has a coherent application layout under `xforce/` (`src`, `configs`, `daily`, `docs`, `dualx_safe_core`, `paper1_active_patch`, `reproducibility`, `results`, `tests`, and `web`). Its separate data archive is versioned by project purpose and date: base DUAL-X, Safe-core, Paper 1, legacy checkout/payloads, SQLite sources, and storage receipts. A read-only metadata walk reports approximate allocated sizes of 5.69 GB for the base archive, 0.55 GB Safe-core, 0.23 GB Paper 1, 4.86 GB `sqlite_sources`, 6.21 GB X-FORCE package, and 2.22 GB legacy payload. These are different archive categories that can include linked/copy payloads; do not sum them as unique storage without hardlink/overlap accounting.

The DUAL-X results databases are preserved as versioned snapshots: v12 is 920,064,000 B; v13 and v14 are 960,086,016 B each. The v14 DB has `user_version=14`; the ws2 input manifest points to its exact SHA. The workspace index at `workspace_index_20261201/INDEX_R1.json` covers seven roots (`ws1`–`ws5`, `ws7`, `ws8`), omits ws6, and records 65 metadata/history paths without hashing model/geometry/trajectory payloads. This manifest-of-manifests is a useful locator, not an attempt-complete scientific matrix.

## Canonical Git state and cross-project bridge

| Repository | GitHub `main` / Scratch16 checkout | Remote branches / open PRs | Evidence |
|---|---|---|---|
| MigrationBench | `129b2c1e1ee9d293a46f3e59d7dd89dd4b5f8968` | one branch, `main`; zero open PRs | Scratch16 sync R16, clean `main` |
| X-FORCE | `dcf4d7a7567481347b6aac0106aceacf6dfee8bb` | one branch, `main`; zero open PRs | Scratch16 sync R9, clean `main` |

Rockfish login lacks Git; synchronization uses authenticated local Git bundles and fast-forward receipts. The current MB-to-DUAL-X reuse note still pins the earlier MB R11/R37 checkpoint and must be refreshed in a focused X-FORCE PR after this report merges. Its scientific boundary remains correct: the submitted MB Revision 1 table is 15 models × 8 submitted tasks (120 finite records), not the complete task matrix; the claim inventory is 639 rows (313 `MISSING`, 313 `PARTIAL`, 13 `TRACEABLE`); DUAL-X has a 23 × 18 design (414 cells) and 80 recorded runs. Cross-project rows require exact checkpoint hashes; they do not turn the 414 design cells into completed results or establish an active-learning gain.

## SQL and evidence layers

| Layer | Canonical location | What it represents | Current boundary |
|---|---|---|---|
| Owned-filesystem metadata | MB `analysis/owned_yi_inventory_20261201/`; full dated snapshot in `MigrationBench_data_archive/storage_audits/owned_roots_metadata_refresh_20261201/.../final_20261201_r4/` | Exact-owner `/data` and `/scratch4` paths, `stat`/`lstat` metadata | 778,675 rows; no file-content hashes; not a science-result catalog |
| Scratch16 loose-root inventory | MB `analysis/project_organization_20261126/scratch16_root_files_r4/` plus matching archive snapshot | One row per direct-root file and cleanup mapping status | 104 rows / 36,844,706 B; SQLite `quick_check=ok`, FK violations 0; remaining payloads are not all hashed |
| Scientific provenance catalog | MB archive `provenance_catalog_snapshots/20261130_legacy_delta_r17/` | Immutable campaign/model/result catalog | About 4 GB; prior receipt verifies SHA-256, `quick_check=ok`, FK violations 0; it is not yet a complete manuscript claim graph |
| Revision 1 claim inventory | MB archive `revision1_claim_matrix_snapshots/20261126_r2/` | 639 manuscript claims/panels/tables and source-status inventory | 313 missing, 313 partial, 13 traceable; run/attempt mapping remains incomplete |
| Figure-panel source overlay | MB archive `revision1_claim_matrix_snapshots/20261201_r4/` | 13 panel registry rows, 30 Fig. 4 summary slots, 145 links | Figure-summary links are not claim-row attempt provenance or scientific acceptance |
| Revision 1 manuscript source authority R4 | MB `analysis/revision1_evidence_bridge_20261126/claim_matrix_r4_overleaf_live/` | Submitted release vs latest live Overleaf tree by relative path and Git blob | 3,303 submitted paths vs 115 live; main/SI/response exact; one Fig. 5 PDF differs; no publication choice inferred |
| DUAL-X results | X-FORCE archive `sqlite_sources/revision1_dualx_20261125_v14/` | DUAL-X design, run, attribution and diagnostic rows | 80 recorded runs, 19 zero-positive-mass explainer failures; no accepted full-data SHAP ranking or measured loop gain |

These are related but not interchangeable databases. Keep the filesystem inventory, campaign provenance, claim matrix, figure-panel links, Overleaf source versions, and DUAL-X results as linked layers with explicit IDs and statuses. Large trajectories and weights remain outside Git with immutable archive paths/hashes; compact schemas, queries, manifests and paper-facing artifacts belong in the relevant main repository.

## Manuscript/source findings

The latest Overleaf `main` was read-only fetched as commit `de5adab0f53f0161878d12eb87a7b58b9196a8d4` (Dec 1 06:53 UTC). Against submitted Revision 1 commit `f924ca6c11236c4b75469e290a0abff884c56c02`, the tree comparison finds 114 identical relative paths, one changed PDF, 3,188 submitted-only paths, and no Overleaf-only path. Main text, SI and response to reviewers are byte-identical Git blobs. The changed Fig. 5 PDF retitles the panel group and changes its vertical metric label from “Forward peak (eV)” to “Barrier (eV)”; Overleaf also omits the footer statement that reference profiles retain SCF warnings. The underlying table/curve provenance was not reconciled here. See the queryable R4 comparison and file-level blob IDs. The latest Overleaf view is now pinned, but **which Fig. 5 definition/data rendering is intended for the publication still needs owner confirmation**.

The existing manuscript audit findings remain intact: QE NEB force residuals exceed the stated gate, SI Fig. S2 caption and plotted data are inconsistent, and some MD terminal labels/result-source links remain incomplete. Current Overleaf text equality does not resolve those findings or establish data completeness.

## Cleanup progress and retained evidence

| Action | Status | Storage accounting |
|---|---|---|
| Authorized Revision 1 WFC/mixing restart cleanup | 4,298 files deleted with receipts | 1,036,297,176,856 recorded logical bytes; latest prior exact-root scan found no nonempty WFC/mix files |
| Stale 1.97 GB partial database transfer | Deleted with receipt | Separate sibling partial disappeared without a matching receipt and was not credited to this cleanup |
| Scratch16 dangerous broad-delete scripts | Archived, never executed | Retained under `MigrationBench_data_archive/storage_audits/root_script_archive_20261201_r1/` |
| Divergent 256,342,449-byte Git bundle | Archived, not merged wholesale | It diverges from current main and its tip would remove thousands of current paths; preserve for selective evidence review |
| 343,195,648-byte R 4.4.2 SIF | Relocated, not deleted | Now under `shared_infrastructure/software_environments/unmapped_r1_20261201/`; hash retained, project use unresolved |
| Scratch16 direct-root entries | Reduced from 108 files / 636,384,960 B to 104 / 36,844,706 B | 599,540,254 B removed from the loose root by archival relocations; payloads remain on Scratch16, so quota release is not measured |
| `/data` and `/scratch4` | No new deletion | Exact-owner inventory shows no strict restart candidates and no evidence-cleared new deletion target |

This is not yet a physically consolidated experiment archive. Remaining exact-path mapping and retention holds include 2,997 unhashed intermediate MACE checkpoints (~889.5 GB logical), eight intercalation WFC restarts (~38.9 GB), three grouped-A2 duplicate source paths (~1.78 GB), and unresolved loose-root campaign files. Preserve them until the owner choices and exact run/process/path links are closed.

## Noncanonical local copy and branch reconciliation

The separate dirty desktop copy is a damaged historical working tree, not a valid branch to merge or push: it has no remotes, local `master` at `ffa168c7`, old local `main` at divergent `8fd83b65`, 0 commits ahead and 261 behind that old local ref, and two tracked paths missing from disk. It contains 20 modified tracked paths and 12,719 untracked paths (~17.17 GB logical). Of the untracked paths, 2,862 also exist at the same path on current canonical main but have not all been content-hash compared; 9,857 paths do not exist there and need campaign/provenance classification. Six of the 20 modified paths exactly match canonical content, 12 are present but differ, and two are missing. Do not merge this branch, run Git cleanup/repack, or delete the copy. Port coherent, reviewed campaign packages through fresh worktrees from canonical main; retain the old tree until each unique item has a verified destination/receipt.

Two recent local topic worktrees are also mapped: PR #49 (`codex/legacy-worktree-delta-archive-map-20261130`) and PR #50 (`codex/fig1-r06-rerun-archive-map-20261130`) are merged; their commits are reachable from current main and their remote branches are gone. The clean Fig. 1 worktree had no ignored files, so its worktree and local branch were removed. The PR #49 checkout had a 483 MiB ignored `.venv`, ignored compiled manuscript PDFs, and build caches; its local topic branch was removed and the checkout detached at current main, but the ignored environment/output files remain. Remove that duplicate checkout only after deciding whether those generated files are still useful or safely reproducible.

## Decisions to collect together

1. **Fig. 5 authority:** should the live Overleaf “Barrier” version supersede the submitted “Forward peak” rendering? Recommendation: keep both pinned until the panel source table, plot command, and NEB result definition are matched.
2. Retain or remove the 2,997 unhashed intermediate cross-element checkpoints.
3. Retain or remove the eight intercalation WFC restarts.
4. Retire the three exact-duplicate grouped-A2 MD source paths after process checks.
5. Reconcile the dirty desktop copy selectively (recommended), or keep it as an untouched historical source until a later audit; separately decide whether to remove the detached PR #49 checkout after reviewing its ignored environment and PDF outputs.
6. Archive the separate `pclancy-lab/DUAL-X` repository, if it is still needed; X-FORCE is the sole canonical Scratch16 code root.

Until those choices are resolved, the independent work can continue: refresh the X-FORCE MB source pin; repair the branch/worktree evidence map; complete campaign-level links for the full MigrationBench model matrix; and classify loose Scratch16 files into archive targets without moving unresolved science payloads.

## Sources

- [R41 Scratch16 root/file delta](PROJECT_AND_FOLDER_STATUS_20261201_R41.md) and [R4 direct-root SQL index](scratch16_root_files_r4/README.md).
- [R36 project, SQL, and exact-owner inventory baseline](PROJECT_AND_FOLDER_STATUS_20261201_R36.md).
- [Live Overleaf source capture R4](../revision1_evidence_bridge_20261126/claim_matrix_r4_overleaf_live/README.md).
- MigrationBench R16 and X-FORCE R9 receipts at their respective Scratch16 `*_data_archive/storage_audits/canonical_mainline_sync_20261201_r16|r9/` roots.
