# Rockfish project and folder map — R32 delta

**Baseline:** R31 project and folder map plus the R2 Scratch16 direct-child snapshot.
**Scope:** `/scratch16/pclancy3/yi` only for the fresh root-level check. Related `/data` and `/scratch4` statements below refer to earlier inventories of `/data/pclancy3/yi` and `/scratch4/pclancy3/yi` only; this update did not inspect other owners or rerun a mount-wide scan.
**Method:** direct-child `os.scandir`/`lstat` metadata; no recursive payload reads. Git status was checked with Rockfish `git/2.42.0`.

## Current direct-child overview

The current Scratch16 personal root has **333 direct children**: 225 directories, 108 regular files, and no symlinks. This is a current root listing, not a recursive size or project inventory. The R2 TSV had 330 rows including its synthetic `.` row, therefore 329 actual children. The exact current-minus-R2 delta is four entries:

| Current path | Role | Disposition |
|---|---|---|
| `.retirement_audit_md_path_search.py` | Read-only path/hash audit script | Keep with its manifest and result record. |
| `.retirement_audit_md_path_search_manifest.tsv` | Input path/size/hash manifest | Keep; the script uses its fixed path. |
| `intercalation_r0r1_20261130/` | Active R0/R1 intercalation campaign workspace | Retain in place; its run contract says not to move or delete source data. |
| `intercalation_switch_audit_20261130/` | Dated Cr–Sb₂Te₃ audit and physical-pilot evidence | Retain as a separate, versioned project; it is not a Git branch. |

`dualx_al_20261129/` was already present in R2. R31 reported only three post-R2 additions; the fourth was the R0/R1 active-campaign directory above. The 108 top-level regular files are sidecar scripts, logs, CSVs and inventory documents. They remain held until their references and project homes are mapped; no loose file was moved or deleted.

## Project-level layout

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                    canonical source repo: code, paper, schemas, SQL, compact evidence
├── MigrationBench_data_archive/       large runs/models, frozen SQLite snapshots, receipts and bundles
├── X-FORCE/                           canonical source repo: Paper 1, DUAL-X, query contracts
├── X-FORCE_data_archive/              large Paper 1/DUAL-X payloads and source-specific databases
├── 1-Cr-Sb2Te3/DATA_ASSETS/           shared material/source portal; append-only project links
├── revision1_migrationbench_runs/     Revision 1 working outputs and retained run evidence
├── cross_element_generalization_*/    three-seed MACE campaign and repair/evaluation evidence
├── dualx_al_20261129/                 versioned active-learning workspaces; map stale jobs before cleanup
├── intercalation_r0r1_20261130/       active R0/R1 QE campaign; retain in place
├── intercalation_switch_audit_20261130/ audit database, manifests, receipts and separately held pilots
├── NEB/DFT, Scratch-Lmax1 and MD campaign roots
├── PolymerNetwork/Xingfei, FLARE and Smoke-Tests independent project roots
└── 108 direct-child sidecar files       individually retained pending reference mapping
```

The four canonical repositories/archive roots are the organizing layer. The surrounding dated campaigns remain independent workspaces linked by catalog IDs, hashes, manifests and read-only SQL; avoid collapsing them into one directory tree or copying large payloads into Git. The depth-limited R1 hierarchy snapshot and read-only query interface are under [scratch16_hierarchy_r1](scratch16_hierarchy_r1/README.md). QH01–QH05 are navigation summaries, not scientific lineage.

The existing depth-limited project classification groups first-level campaign directories as follows: MLIP training/MD 86; Lmax1 diagnostics 36; MigrationBench Revision 1/model evaluation 32; PolymerNetwork/generative work 25; NEB/DFT 23; shared tools/HPC 6; canonical repos/archives 4; cross-element training 4; governance/archive/smoke tests 4; FLARE 1; and X-FORCE/DUAL-X 1. These counts come from the R1 classification snapshot and are not a fresh count of all nested campaign folders.

## Canonical Git roots and queryable evidence

| Root | Current synchronized main | Role |
|---|---|---|
| `MigrationBench/` | `bceb342aa538d557549f1409c00fb1cac60daecf` | Canonical code, manuscript evidence maps, schemas, query interfaces and compact artifacts. |
| `X-FORCE/` | `8e7be2d461152a3c2bfcc7a6a2a3c86fd482f18b` | Canonical Paper 1/DUAL-X code, evidence interfaces and cross-project reuse contract. |
| `MigrationBench_data_archive/` | Not a Git repository | Immutable source-specific payloads, archives and SQLite catalogs. |
| `X-FORCE_data_archive/` | Not a Git repository | Large Paper 1 and DUAL-X payloads and frozen database sources. |

Both canonical checkouts were verified on Rockfish as clean `main...origin/main`, with only a local `main` branch. See the [R3 bundle receipt](ROCKFISH_CANONICAL_GIT_SYNC_20261201_R3.md) for old/new refs, prerequisites, bundle hashes and the fast-forward verification.

The latest MigrationBench provenance catalog is R17 at
`/scratch16/pclancy3/yi/MigrationBench_data_archive/provenance_catalog_snapshots/20261130_legacy_delta_r17/provenance_catalog_20261130_r17.sqlite` (4,037,926,912 bytes; SHA-256 `58391ca6240ede9d7683e74053a48447c15714c6bcdd43a55367e109bdd610e1`; `quick_check=ok`; foreign-key violations 0). It adds two artifact/location rows to R16 and its manifest declares `/scratch16/pclancy3/yi` as its scope.

The registered read-only `QMB08` query now exposes the submitted Figure 5 slice with DUAL-X context. On Rockfish it returned 120 unique cells, retaining 40 primary, 5 diagnostic-only and 75 supporting rows. Exact checkpoint identity joined 42 cells across six models; 24 rows have no Figure 5 model SHA and 54 had no exact DUAL-X checkpoint match. DUAL-X cells/runs are model-level context only; the query does not align task IDs or claim result equivalence. Current evidence still does not provide a complete attempt-linked MigrationBench model×task matrix; see [MATRIX_SCOPE_AUDIT.md](../revision1_evidence_bridge_20261126/MATRIX_SCOPE_AUDIT.md).

The X-FORCE paper-payload archive has project-specific manifests/receipts, but its legacy-source retirement receipt is internally inconsistent: one field says deletion was not started while later fields report 5,350 package-tree paths removed. Do not mark that source tree retired until the receipt is reconciled. The Safe-core retirement package is separately mapped and validated; the standalone `pclancy-lab/DUAL-X` checkout was retired previously.

## Cleanup progress and holds

| Group | Current finding | Action |
|---|---|---|
| Revision 1 WFC/mixing restarts | Prior authorized 4,298-file batch completed; recorded logical bytes 1,036,297,176,856; accessible personal scans found no non-empty WFC/mixing files in that pool. | Completed with itemized cleanup evidence. |
| Scratch16 `transfer2.partial` | Prior partial-transfer cleanup has its own receipt. | Completed; not counted again. |
| Three archived MD trajectory source copies | Catalog records exact size+SHA archive matches for 1,781,506,196 bytes total. Two correspond to scientific-threshold stops. Their manifests and catalog still point to source paths, and current project-specific use has not been cleared. | Hold. Before retiring a source copy, recheck its path metadata and job/workdir references, reconcile SQL locations to the verified archive path, then retain an item-level deletion receipt. |
| 2,997 intermediate cross-element MACE checkpoints (epochs 0–998) | 889,524,761,151 logical bytes; per-file payload hashes remain uncomputed; checkpoints are recovery/training history. | Hold pending retention policy; no duplicate inference from names/sizes. |
| Eight intercalation WFC restarts | Each 4,859,111,436 bytes; restart-bearing physical pilot outputs outside the prior cleanup batch. | Retain pending explicit retention decision and scientific restart review. |
| Versioned provenance SQLite snapshots | Approximately 3.97–4.04 GB each with distinct snapshot lineage; exact duplicate status not established. | Keep immutable; query in place. |
| X-FORCE paper legacy payloads | Existing receipt has conflicting deletion fields. | Hold and reconcile receipt/source paths before claiming retirement. |

No new payload was deleted, moved or rehashed in this update. The broad cleanup objective therefore remains in progress; current evidence supports no additional immediate deletion.

## Other personal storage roots and remaining scope

This R32 update did not rescan `/data` or `/scratch4`. The latest exact-personal-subtree records (captured 2026-11-25) are:

- `/scratch4/pclancy3/yi`: complete metadata walk with 2,875 files, 58 directories, zero symlinks/errors, 382,958,312 logical and 403,117,056 allocated bytes; no file at least 100 MiB and no WFC/mixing basename matches. Three incomplete/failed charge densities remain held. The [inventory report](../rockfish_skipjack_migration_audit_20261121/phase2_data/scratch4_yi_refresh_20261125/REPORT.md) did not have a live queue check, so it clears no new cleanup.
- `/data/pclancy3/yi`: complete non-atomic metadata composite of 673,601 regular-file paths, 79,149 directories and 22,992 symlinks (775,742 descendants), with 257,588,816,651 logical and 270,846,348,800 allocated path-sum bytes. It had 31 paths above 500 MiB (59,142,123,982 B), all matching the previous R04 path/metadata inventory; this refresh recomputed no payload hashes. The [inventory report](../rockfish_skipjack_migration_audit_20261121/phase2_data/data_yi_refresh_20261125/REPORT.md) records that 1,592 `.mixN` paths/9,236,905,920 logical bytes remained after the prior cleanup; candidate groups are restart-mode NEB or unresolved failed runs, and the historical queue preflight was unavailable.

Future inventory/cleanup work remains limited to these two personal paths; do not enumerate other owners or entire mounts. These November 25 records are stale relative to the current date and do not independently clear present-day cleanup candidates.

## Owner decisions still needed

1. Retention policy for the 2,997 unhashed intermediate MACE checkpoint files (about 889.5 GB logical).
2. Retention/restart policy for the eight intercalation WFC files (about 38.9 GB logical).
3. Whether to retire the three verified archive-duplicate MD source copies after a fresh run/workdir and provenance-reference preflight. Default remains hold until those checks pass.
4. Which submitted manuscript snapshot and current Overleaf export are authoritative; prior audit found the live Overleaf tip unverified.
5. Whether to reconcile the dirty local desktop `Wiley-MigrationBench` workspace selectively or keep it as a separate working copy; no local source files were changed.
