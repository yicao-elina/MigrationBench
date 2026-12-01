# Personal project hierarchy and provenance infrastructure — R50

**Captured:** 2026-12-01 UTC. **Scope:** the user's `/data/pclancy3/yi`, `/scratch4/pclancy3/yi`, and `/scratch16/pclancy3/yi` trees; the two canonical GitHub projects; and the named local MigrationBench workspace. No other user's directories were scanned. The fresh Rockfish inventory is metadata-only and sequential; it read no scientific file contents and followed no symlinks.

## Canonical repositories and synchronization

| Project | GitHub main | Scratch16 canonical checkout | Tree / state |
|---|---|---|---|
| MigrationBench | `a0818df51f14000bc3d1e0b6b416e11bf4ac24ca` | `/scratch16/pclancy3/yi/MigrationBench` at the same commit | `ac9faf0086046e6092aef40d733c0f15324c39e0`; clean, local `main` only |
| X-FORCE / DUAL-X | `8920e42694030a54b37a7782795f29bdf6db24d4` | `/scratch16/pclancy3/yi/X-FORCE` at the same commit | `bc2ac5d07712c5856ae5477e79c032fa6f1c609d`; clean, local `main` only |

MigrationBench PRs #81–#86 and X-FORCE PRs #28–#29 are merged; required workflows passed, remote branch refs are back to only `main`, and neither repository has an open PR. PR #85 added the cross-element three-seed SQL sidecar and merged as `1e3cf89b0837663ced0986c2ffe2bf3ec68c728a`; PR #86 merged this R50 inventory, hierarchy map and legacy path reconciliation as `a0818df51f14000bc3d1e0b6b416e11bf4ac24ca`. The R2 filesystem inventory was captured before PR #85/#86/#29; its recorded MigrationBench head was `967c440b`. The table reports the current, post-merge GitHub heads and Scratch16 checkouts. X-FORCE PR #29 merged as `8920e42694030a54b37a7782795f29bdf6db24d4`; its v5 reuse registry points at MB sidecar commit `1e3cf89b` and DB SHA `96240ca990f113d9f9b9e7393245bc9aa041fdcb150d45edcce28c84c37356e9`. It preserves historical v2/R4 pins and marks cross-element evidence as a three-seed subset, diagnostic-only. Both Scratch16 checkouts were fast-forwarded from their recorded prior heads using verified incremental bundles. A post-sync remote check confirmed both heads and trees match GitHub; each checkout is clean and has only local `main`, and connectivity `fsck` passed. The cross-element SQLite SHA matches the X-FORCE registry, `quick_check=ok`, foreign-key violations are zero, and table counts are 3 runs / 4 inputs / 3 checkpoints / 9 model artifacts / 27 metrics. Receipts and bundles are at:

- `/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/canonical_mainline_sync_20261201_r9/`
- `/scratch16/pclancy3/yi/X-FORCE_data_archive/storage_audits/canonical_mainline_sync_20261201_r8/`

MigrationBench full-tree `git fsck` under the temporary Git 2.45.2 build reports 26 `treeNotSorted` errors and 489 `zeroPaddedFilemode` warnings in the full object graph; the X-FORCE full-tree check is clean. Both checkouts pass `git fsck --connectivity-only --no-reflogs`, have the exact GitHub head/tree IDs, and are clean on `main`. The MB diagnostic did not report missing objects; no tree rewrite, reflog deletion, `gc`, or prune was run. The old desktop workspace also reports two missing tracked paths when Git indexes its dirty worktree; that workspace is preserved below.

Temporary Git builds used for both sync rounds were removed after verification (438,049,069 + 478,669,161 logical bytes). The 7,487,680-byte official source archive remains at `MigrationBench_data_archive/storage_audits/tool_sources/git-2.45.2/`; cleanup receipts are retained in the dated audit folders.

The MB object database also has historical dangling commits: `c413a47b` (four-file lineage overlay interface, content already represented on current main), and `8fd83b65` (early shared Scratch4 importer version; current main contains the later consolidated and personal-`yi`-restricted importer). X-FORCE has dangling `2072e430` (an older reuse note superseded by the current document). These have no live branch refs; they were mapped and left unpruned.

## Owner-only root inventory

The new complete snapshot is [documented here](scoped_personal_inventory_20261201_r2/README.md), with [query SQL](scoped_personal_inventory_20261201_r2/queries.sql), [summary](scoped_personal_inventory_20261201_r2/SNAPSHOT_SUMMARY_R2.json), and [manifest](scoped_personal_inventory_20261201_r2/SNAPSHOT_MANIFEST_R2.json). Its Rockfish database is 518,832,128 bytes, mode `0600`, SHA-256 `496a801ddb9b9b95af8198bede57ac3427abba9cc77ce258062eacbedc42eb4d`; `quick_check=ok`, foreign-key violations 0, traversal errors 0. It is a 25-minute sequential metadata capture, not an atomic snapshot or quota report.

| Personal root | Files | Directories | Symlinks | Logical bytes |
|---|---:|---:|---:|---:|
| `/data/pclancy3/yi` | 673,601 | 79,150 | 22,992 | 257,588,816,651 |
| `/scratch4/pclancy3/yi` | 2,875 | 59 | 0 | 382,958,312 |
| `/scratch16/pclancy3/yi` | 246,336 | 41,467 | 1,273 | 1,438,564,855,420 |

At scan capture, Scratch16 had 226 first-level directories and 104 loose files directly under the root. The table below preserves those pre-move inventory sizes; the two cross-element paths have since become compatibility symlinks to the same bytes under the archive. The largest project/archive and campaign strata are:

| Scratch16 first-level root | Files | Logical bytes | Current interpretation |
|---|---:|---:|---|
| `cross_element_generalization_seeds_20261004` | 2,023 | 594,104,723,780 | seeds 456/789; moved to MB archive `campaigns/` with original path preserved as a symlink |
| `cross_element_generalization_final_20261004` | 1,013 | 297,052,346,839 | seed 123; moved beside the other seeds, original path preserved as a symlink |
| `dualx_al_20261129` | 17,281 | 109,739,957,720 | DUAL-X active-learning workspaces `ws1`–`ws8`; `ws7` is 72.45 GB, `ws4` 20.14 GB, `ws1` 14.90 GB |
| `MigrationBench_data_archive` | 10,019 | 87,979,248,490 | shared archive root, including catalog snapshots and R1 MD evidence |
| `intercalation_switch_audit_20261130` | 1,768 | 79,891,919,058 | QE/NEB pilot evidence, receipts and 8 4.859-GB WFC files |
| `FLARE` | 4,399 | 42,847,227,741 | separate research/data tree |
| `revision1_migrationbench_runs` | 8,597 | 24,990,085,914 | dated Revision 1 run evidence |
| `X-FORCE_data_archive` | 10,579 | 20,466,039,251 | DUAL-X paper, model and source snapshots |
| `intercalation_r0r1_20261130` | 996 | 14,272,981,914 | recent intercalation runs and restarts |

More detailed archive strata include `MigrationBench_data_archive/provenance_catalog_snapshots` (72.56 GB), `storage_audits` (9.76 GB), `revision1_md_fig6_table_s8_20261124` (2.32 GB), and `campaigns` (1.82 GB). Within X-FORCE archives, the paper package is 6.12 GB, the Rockfish main snapshot 5.65 GB, and `sqlite_sources` 4.85 GB. These are logical path totals, not free-space/quota values; hard links can make path sums overstate unique allocation.

The other two authorized roots have much smaller project maps: `/data/pclancy3/yi` is led by `flare-data` (202.55 GB) and `.conda` (45.72 GB), followed by `cyqe` (2.22 GB), `26ICLR` (1.60 GB), `LLM` (1.48 GB), and `mylammps` (1.47 GB). `/scratch4/pclancy3/yi` is principally `2.Cr-Sb2Te3` (378.59 MB) plus `3.WSe2` (4.37 MB). The scan did not inspect sibling owners. All figures are logical bytes at capture; the scan is not a quota/free-space report.

### Recommended folder roles

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                  canonical MB paper, code, compact SQL, manifests, figures
├── MigrationBench_data_archive/     MB raw runs, model weights, trajectories, DB snapshots, receipts
├── X-FORCE/                         canonical DUAL-X code, claims, analysis, compact query tools
├── X-FORCE_data_archive/            DUAL-X inputs/outputs, weights, source snapshots, receipts
├── neb_data_infra/                  separate upstream/source dataset; linked by evidence pointers
├── Gen-COMPAS/ and Smoke-Tests/     distinct projects; keep separate from the two main repos
├── cross_element_generalization_*   compatibility symlinks to the centralized MB campaign archive
├── dualx_al_20261129/               DUAL-X active-learning workspaces; mapped, not yet relocated
├── intercalation_*_20261130/        active/recent QE/NEB trials and WFC payloads; hold in place
└── dated experiment roots/          campaign outputs; register exact manifests and stable links
```

This makes the two requested repositories the only canonical Git homes. The three completed cross-element seed trees now live under `MigrationBench_data_archive/campaigns/cross_element_generalization_20261004/`; both original top-level paths resolve there through relative symlinks. The move used same-filesystem directory renames (device 50), with no content copy, and post-move file counts and logical bytes match the inventory. Their 2026-10-04 logs show all three jobs completed, loaded epoch 999, exported models, evaluated train/validation/test, and ended `Done`. The three canonical `*_final_epoch.model` aliases match their recorded manifest SHA-256 values exactly; separately named `_run-{seed}.model` outputs are distinct artifacts with different sizes and hashes. This resolves the apparent discrepancy as a basename mix-up, not file corruption. PR #85 adds an additive SQL evidence sidecar (`cross_element_checkpoint_r3_20261201/`) with 3 runs, 4 shared inputs, 3 checkpoints, 9 model artifacts and 27 metrics; raw datasets, weights and trajectories remain in Rockfish. PR #85 merged after `test-and-audit` passed; the sidecar entered MigrationBench main at `1e3cf89b` and remains included in current main `a0818df5`. X-FORCE registry PR #29 also merged after guardrails passed, pinning the sidecar SHA and exact campaign/query path. `neb_data_infra` is source data, not a branch to merge. Recent DUAL-X and intercalation roots remain in place until their run/path-use checks are complete.

## Evidence and SQL architecture

Keep evidence sources versioned at their natural grain. The storage and query path should read as:

```mermaid
flowchart LR
  Paper[Submitted manuscript and Overleaf source] --> Claims[Claim / figure / table-cell SQL bridge]
  Claims --> Campaign[Campaign and run records]
  Campaign --> Inputs[Input and dataset hashes]
  Campaign --> Models[Model / checkpoint hashes]
  Campaign --> Outputs[Result and failure artifacts]
  Outputs --> Figures[Figure and table source data]
  Models --> DUALX[DUAL-X reuse pointers]
  Inputs --> Archive[Rockfish project data archives]
  Models --> Archive
  Outputs --> Archive
  Claims --> SQL[Read-only query packs and SQLite sidecars]
  Campaign --> SQL
  SQL --> Figures
```

The Git repositories hold code, schemas, compact evidence tables, query packs and manifests. Rockfish archives hold large structures, trajectories, weights and run databases; SQL links both with stable identifiers, exact paths and hashes. The current evidence has partial coverage at several joins, so an unlinked artifact remains an unresolved source rather than silently becoming a claim input.

The current layers are:

1. **Manuscript/release layer:** `revision1_claim_evidence_sql_r1` holds 639 submitted-source claim rows and 120 Figure 5 task observations, with QCE01–QCE12 and exact correction/source links. R49 establishes that the included Figure 5 is the unchanged “Forward peak” PDF; the changed auxiliary PDF is not included by the manuscript TeX. The 639-row bridge is lineage coverage, not scientific acceptance.
2. **Campaign/run layer:** Task3 R01 stores 171 result rows and 1,590 image profiles for one campaign subset. It is not the whole model-by-task matrix. Attempt UUIDs, some trajectory/path hashes and some failures remain unlinked.
3. **Source-native NEB layer:** `neb_data_infra` keeps three competing 45-row source versions (135 versioned rows). The README's 48-row count remains unresolved; file equality does not establish DFT convergence.
4. **Cross-project DUAL-X layer:** PR #84 restored ten compact v14 TSV exports into `MigrationBench/analysis/revision1_evidence_bridge_20261126/dualx_exact_bridge_r1/`; per-file checksums pass on Scratch16. X-FORCE keeps its pointer SQLite. The 414 DUAL-X cells are design cells, with 80 recorded runs (79 complete, 1 partial), not 414 measurements.
5. **Diagnostic/retention layer:** PR #83 bundles a 36,864-byte SQLite summary reproducible from a pinned seven-row failure-mode TSV; QLR01–03 and integrity checks pass. It is summary-level evidence, not event-level proof of an active-learning gain. PR #82's grouped-A2 dry-run maps three source files to exact archived copies and remains `HOLD/NO_DELETE`.

MigrationBench's R4 catalog has 44 model IDs × 16 task definitions but only 110 sparse coverage rows. The complete measured MB model×task matrix is still absent. A full evidence loop from diagnostic event → acquisition decision → selected training data → retrained checkpoint → matched held-out outcome has not been established. Preserve separate schemas/sidecars; the existing federated SQLite already reaches its attachment ceiling. The next SQL layer should add exact attempt/result/artifact/figure-cell links without turning designed cells or summary labels into observations.

### DUAL-X active-learning campaign map and reuse contract

`dualx_al_20261129/` contains eight dated workspaces (`ws1`–`ws5`, `ws7`, `ws8`; `ws6` absent), 109.74 GB total. Keep the workspace identity and original paths in the archive index while each run is live or not fully reconciled. The workspaces map to: `ws1` AIMD pool / repair and dataset checks; `ws2` MB NEB-gradient and L1 diagnostics; `ws3` invariance and perturbation studies; `ws4` surrogate features, inference and repair; `ws5` FLARE/SGP feature surrogate; `ws7` DFT/QE audits and provisional repairs; `ws8` OMAT-0 seed-matrix gates. Stored logs and job snapshots are dated evidence, not a current queue check. Several repaired AIMD labels remain `PROVISIONAL`; the raw-QE evidence gate has not been cleared.

The X-FORCE v14 results database is integrity-clean (53 tables, `quick_check=ok`, FK=0) but records 8,498 source rows, 7,668 static rows, 120 NEB rows and 171 retry rows; it predates current canonical pins, registers none of `ws1`–`ws8`, and its 23×18=414 design cells must not be presented as 414 measurements. The MB R4 44×16 catalog has only 110 sparse coverage rows. These are complementary evidence sources, not yet a shared complete matrix. PR #84 added ten compact v14 TSV extracts and exact bridge pointers to MigrationBench; X-FORCE retains its source SQLite.

For reuse, DUAL-X should query the MigrationBench campaign/result registry by immutable campaign/run IDs and model/checkpoint hashes, with task/system/seed, training split hashes, input/output manifests, failure status and scientific acceptance level. Its next model-selection / active-learning round should point to those MB records, then record diagnostic event → proposed acquisition → decision/rationale → selected data → new checkpoint → matched held-out evaluation as its own linked chain. Current evidence demonstrates diagnostics and candidate failure modes; it does not yet establish acquisition-loop gain or a verified causal contribution to the next optimization. Keep compact code, schema, query definitions, figure sources and signed manifests in Git; keep raw structures, checkpoints, trajectories and large result DBs in the per-project data archives, addressed by URI/path plus hashes in SQL.


## Cleanup and data placement progress

- The earlier authorized 3,817 WFC + 481 mixing-restart cleanup (4,298 files; 1,036,297,176,856 recorded bytes) and the stale 1.97-GB partial transfer have receipts. They are separate completed batches.
- The three grouped-A2 source trajectories (1,781,506,196 logical bytes) now have exact archive counterparts and SHA-256 matches; PR #82 records the dry run. They remain held because the final exact-path delete/recovery decision and Scratch16-aware deletion receipt have not been applied.
- Eight intercalation pilot `wfc1.dat` files total 38,872,891,488 bytes and were still present in this fresh scan, with mtimes from 22:24 to 22:56 UTC on 2026-11-30. Rockfish login has no `squeue`/`sacct` client in this session, so current compute-node use cannot be ruled out; retain them pending an owner-side live-job check and explicit retention choice.
- The two broad-roster cross-element roots contain three seed model directories and total 891,157,070,619 bytes. Their Slurm scripts intentionally set `save_all_checkpoints` and `keep_checkpoints`; logs confirm epoch 999 was used for export. The complete trees now sit under the MB archive campaign root and remain reachable through original paths. We did not delete checkpoint history.
- `provenance_catalog_snapshots` contains historical multi-GB database versions. R17 is the latest reviewed snapshot, but older versions may be audit lineage. No snapshot was deleted in this update.
- The complete three-root snapshot superseded three interrupted/duplicate inventory outputs. Five generated partial/journal/subset files were removed with exact SHA-256 receipts, freeing 726,268,936 logical bytes. Together with the temporary Git build cleanup, generated-tool/inventory files removed in this round total 1,164,318,005 logical bytes. Allocation/quota change was not measured. The authoritative R2 database remains on Rockfish. No scientific payload was deleted in this round.

## Local workspace boundary and user decisions

`/Users/alina/Documents/ChatGPT/Wiley-MigrationBench` is a separate legacy clone on `master` at `ffa168c7`, with local `main` at `8fd83b65` and no configured Git remotes. Its visible status has 226 entries (20 modified tracked paths and 206 collapsed untracked roots); expanding those roots yields about 12,739 paths / 12,732 regular files and 17,172,997,704 logical bytes. Its `.git` is about 3.83 GB. Largest modified/untracked groups include `analysis` (15.43 GB), `artifacts` (1.43 GB), Task3 endpoint NEB (4.85 GB), Cr/Sb2Te3 Blender refinement (4.26 GB), NEB Blender refinement (2.34 GB), and `artifacts/neb_blender_migration` (1.05 GB). This mixes source scripts, evidence, models, trajectories, rendered figures, and Blender scenes; suffix alone is not a safe cleanup rule.

Git histories `master` vs the stored `github/main` ref have no merge base (10 commits unique on one side and 202 on the other by the legacy clone's own refs). A branch merge is therefore not a valid migration method. The repo's two `git status` read errors were for `analysis/figure1_context_method_result_20261002/figure1_nature.py` and `analysis/mace_endpoint_four_model/raw/scratch16/pclancy3/yi/crsb2te3_endpoint_mace_four_model_20260926/runs/FT-MultiT/epmlff_131_unique_200_perturb_a_dx020/attempt_31265125/mace_relaxed.extxyz`; subsequent `lstat` found both as regular files (10,310 B and 8,815 B), so they are not confirmed missing and should not be restored based on that transient status error. The clone remains unchanged. High-value content candidates for selective migration include Task3 NEB, phase1, SHAP, failure attribution, MatPES, Fig6, and Overleaf/camera-ready evidence; model/raw/trajectory/Blender payloads should be hashed and linked to the relevant run before archiving. The full cross-check against current canonical main is not yet complete.

The complete read-only comparison is saved in [the legacy workspace reconciliation package](legacy_workspace_reconciliation_r50/README.md). Of 12,739 expanded paths, 1,889 selected small text/source files are byte-identical at the same path, 934 text/source files have identical content under another main-tree path, 411 same-path text/source files differ, and 582 same-path overlaps were left unhashed because they are binary/raw or otherwise outside the size policy. A further 8,923 paths are absent at the same relative path; that does not prove their scientific content is unique. Image/PDF and large scientific content still needs targeted hashes and lineage checks.

Recommended selective migration order:

| Legacy group | Assessment | Handling |
|---|---|---|
| `analysis/task3_endpoint_only_neb/neb_fixed_vs_self_matrix_20261019` and exploratory audit | 2,199 paths / 4.83 GB; 466 raw payloads and 1,613 code/docs/data/manifest-like paths | Review current claims and manifests; PR only compact, supported code/ledgers; archive raw payloads with hashes and run links.
| `analysis/from_scratch_failure_attribution_20261011` | 1,540 paths / 436 MB, including 1,314 `.extxyz` raw structures | Promote failure taxonomy, manifests and summary tables after claim audit; archive structures with SQL pointers.
| `analysis/foundation_matpes_pbe_omat_ft_campaign_20261024` | 695 paths / 793 MB | Candidate for model/run registry, provenance and diagnostic summaries; keep raw outputs in archive.
| `analysis/task2_cross_element_broad_roster_20261003` | 85 paths / 276 MB | Review as provisional diagnostics; do not call it full matrix coverage.
| `analysis/legacy_fig6_phate_reproduction_20261101` | 101 paths / 351 MB | Retain crosswalk to accepted/current Figure 6 package; migrate only the needed reproducible source and status record.
| `output/revision1_camera_ready`, `output/overleaf_current_20261107` | 300 / 144 paths; dated manuscript snapshots | Compare against current Overleaf and the manuscript audit; retain version manifest/diff and attributed final assets, not blanket snapshots in Git.
| Blender/NEB/model/raw payloads | multi-GB figures/scenes/trajectories and checkpoints | Archive after full hashes and run/input/model/job lineage; file extension alone is not disposition evidence.

`results/plots`, the publication MD figure package, phase2 integrator sensitivity and most grouped interlayer outputs are substantially represented in canonical main. The 411 changed text paths cluster in figure/campaign outputs and ledgers; they must be reconciled by evidence status and accepted manuscript use before copying. Branch histories still have no merge base, so normal narrow PRs remain the appropriate migration path. The legacy checkout has not been modified or deleted.

The only remaining high-impact decisions are:

1. Approve or retain the exact three grouped-A2 source files after considering their exact archived duplicates and current-use check.
2. Retain or delete the eight recent intercalation WFC files after a fresh compute-side job/open-file check.
3. Decide whether to override the explicit `save_all_checkpoints/keep_checkpoints` policy and delete the 2,997 intermediate MACE epoch states (~889.5 GB). The final epoch-999 checkpoint/model, preflight input hashes, and run logs are retained; intermediate states preserve the full training trajectory.
4. Decide whether to centralize the DUAL-X AL workspaces (~109.74 GB) under `X-FORCE_data_archive/campaigns/`; the recent campaign remains at its top-level path because the login environment could not perform a current Slurm check.
5. Decide the retention policy for historical ~4-GB catalog snapshots. R17 is the latest reviewed snapshot, but older versions may be audit lineage.
6. Whether the two tree-format diagnostics in MB's full object graph should be left as inherited history or addressed through a deliberate repository-history repair. Both main branches are synchronized and clean; no automatic rewrite or `git gc` was run.
7. Selectively map the dirty legacy desktop clone's ~12.7K paths (~17.17 GB) into canonical Git versus Rockfish archives before removing that clone. Its state is preserved for now; migrate file/payload groups through normal PRs and archive manifests, not a branch merge.

R50 is a dated hierarchy and status addendum; R46 remains the earlier detailed project map, R47 the cleanup-candidate evidence, and R49 the manuscript/SQL correction record.
