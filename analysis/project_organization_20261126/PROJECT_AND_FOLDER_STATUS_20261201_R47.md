# Personal project hierarchy, cleanup evidence, and open decisions — R47

**Captured:** 2026-12-01 UTC. **Scope:** only `/data/pclancy3/yi`, `/scratch4/pclancy3/yi`, and `/scratch16/pclancy3/yi`, plus cited local manuscript/worktree records. No other users' paths were scanned. This report incorporates the live Scratch16 Git refresh, the merged R46 hierarchy/SQL work, and exact-path retention audits. No science payload was moved or deleted in this round.

For the full folder map, begin at [R46](PROJECT_AND_FOLDER_STATUS_20261201_R46.md). R44 has the nested `/data` and `/scratch4` rollups; R42/R45 preserve prior data-source, Overleaf and Task3 reconciliation context. This R47 adds the current Git/sync state and path-level retention findings.

## Canonical project layers

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                         canonical manuscript/code/SQL repo
├── MigrationBench_data_archive/            MB raw runs, weights, large traces, SQL snapshots, receipts
├── X-FORCE/                                 canonical DUAL-X/X-FORCE repo
├── X-FORCE_data_archive/                    DUAL-X raw data, model files, manifests, snapshots
├── neb_data_infra/                          separate legacy QE NEB source; three DB versions pinned in MB SQL
├── Gen-COMPAS/                              separate polymer project; not an MB/X-FORCE branch
├── Smoke-Tests/                             separate smoke/benchmark project
├── intercalation_switch_audit_20261130/     held diagnostic QE/NEB pilots
├── neb_fixed_vs_self_matrix_20261019/       Task3 R01 experiment payload; not a Git checkout
└── other dated campaign roots/              run outputs, mapped by manifests/job IDs

/data/pclancy3/yi/                           durable owner data and source calculations
└── flare-data/1-Cr-Sb2Te3/                   186.34 GB logical metadata rollup, with NEB/PWrelax/MD/MLIP strata

/scratch4/pclancy3/yi/                        distinct fast-scratch tree
├── 2.Cr-Sb2Te3/                              2,843 files / 378.59 MB
├── 3.WSe2/                                   31 files / 4.37 MB
└── cluster_recipes/                          small environment/setup material
```

MigrationBench and X-FORCE are the only canonical checkouts for these two projects. The legacy `pclancy-lab/DUAL-X` remote has only one old `main`; it is an archived source, not another branch to merge. `neb_data_infra`, Gen-COMPAS and Smoke-Tests are separate source/project roots. Campaign folders are not branches. Keep compact code, schemas, manifests and queryable summaries in Git; retain raw NEB/MD data and weights under the matching archive root with immutable path/hash pointers.

## Current repository state and sync

| Repository | GitHub `main` | Scratch16 live `main` | Branch status |
|---|---|---|---|
| MigrationBench | `ff1794ffcf804c99ac74a7a15e1456b4e77a36bb` | `ff1794ffcf804c99ac74a7a15e1456b4e77a36bb` | Clean; only `main`; PRs #76, #77, #78 merged, checks passed |
| X-FORCE | `4226a58d05200ec281dd1c05a0338f847238da88` | `4226a58d05200ec281dd1c05a0338f847238da88` | Clean; only `main`; PR #26 with MB pin and archive pointers is under review |

Scratch16 MigrationBench was observed at `dc6c10a` before the update. A verified 575 KB incremental bundle requiring exactly that commit advanced it by fast-forward to `ff1794ff`; remote bundle SHA-256 is `905fc8cacc6e3423dc2a68e6c15258b9c86a5dc3da134fa8860c19dcb0f99c3d`. The target is clean and has only the local `main` branch. The bundle and source bridge verification remain in `/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/canonical_mainline_sync_20261201_r4/`.

The X-FORCE update is an open review PR at capture. It adds a small SQLite source-pointer snapshot and corrects the current MigrationBench commit/tree fields; it leaves frozen R4/v2 source pins intact. After merge, fast-forward that Scratch16 checkout from `4226a58` and append its bundle/hash/verification to the same sync receipt set.

## SQL evidence layers now present

### Task3 R01

The merged `analysis/task3_r01_sql_bridge_20261201/` contains a hash-pinned SQLite snapshot and dedicated read-only queries `QTC01`–`QTC10`. It has 171 result rows across 19 models, 171 source-row job/run-root records, and 1,590 compact profile rows. FIXED, SELF/IDPP and SELF/MIC remain separate. On Scratch16, `QTC02` returns the observed status counts and `QTC06` surfaces missing provenance fields; `quick_check=ok`, foreign-key violations 0.

Coverage and scientific boundaries remain explicit: all 171 rows retain DFT `COMPLETED_BUT_SCF_WARNING`; no attempt UUID is recorded; 63 rows lack trajectory SHA and six lack path-geometry SHA; 12 failures have no row in the compact profile table; figure links are manifest-scope only; claim text is not imported. This is one campaign subset, not a full MigrationBench model-by-task result matrix.

### `neb_data_infra` R1

The merged `analysis/neb_data_infra_reconciliation_r1/` retains three distinct JSON states, each with 45 rows: committed HEAD, modified tracked file, and untracked updated file. Its README claims 48, so three rows are unresolved and no variant is selected canonical. The SQLite snapshot has 135 versioned calculation rows. The 15 exact QE-file bridges are verified for identity only, not DFT convergence or publication acceptance. On Scratch16, verification returned `quick_check=ok`, foreign-key violations 0, all three versions/135 rows, and all 15 MB QE-file hashes matched.

### DUAL-X reuse limits

The source crosswalk has 23 DUAL-X model identities against the MigrationBench unified registry; 10 have exact checkpoint-SHA matches and 13 do not. DUAL-X's 23 × 18 layout is a design, not 414 measured results. MigrationBench's 41 × 16 coverage catalog has 110 sparse rows, not a full measured matrix. The submitted Figure 5 is 15 × 8; the 639-row manuscript claim inventory remains 313 `MISSING`, 313 `PARTIAL`, 13 `TRACEABLE`. Cross-project evidence is available only when identity/protocol/row links exist; no active-learning gain is inferred from model overlap.

The old private DUAL-X Git paths for `data_Multi_T/{train,valid,test}.xyz` are absent from canonical X-FORCE Git but are present in two Rockfish archive sets; `test.xyz` has one more archive copy. All seven payload paths, three archive manifests, and the primary archive receipt were live `stat`/SHA-256 checked. Their compact pointer SQLite snapshot has three rows, total **34,607,993 B**, `quick_check=ok`, FK violations 0, and read-only queries Q1–Q3. No raw XYZ was copied into Git.

## Exact-path retention audits

### Intermediate MACE checkpoints

The existing owner-only inventory at `MigrationBench_data_archive/training_checkpoint_inventory_snapshots/20261125/cross_element_checkpoint_inventory_r1.sqlite` contains 2,997 `HOLD_PENDING_USER_POLICY` checkpoints: epochs 0–998, 999 per seed (123/456/789), across three run directories. Total logical path bytes are **889,524,761,151**; allocated bytes are **889,547,194,368**. Every SHA is `NOT_COMPUTED`; each path is a distinct inode with `nlink=1`. Exact-path `lstat` recheck found all 2,997 present with no size, allocation, inode, link-count, or mtime drift. Mtimes span 2026-10-04 07:22:56.552 UTC to 2026-10-05 00:39:18.641 UTC. The matching Slurm jobs have completed and the current queue has no matching active/pending work.

Jobs 31584299, 31585322 and 31585681 are in the recorded lineage; seed 456 has a job-ID/array-task conflict (`31585322_456` planned versus `31585681` reported). No hash-mapped archive replacement is recorded in these source snapshots. Final epoch-999 artifacts have exact hashes and remain `KEEP`. The intermediate content was not read or hashed. Status stays **HOLD**: finished jobs and no queue entries do not show that optimizer/restart states or best-epoch candidates are redundant. Policy decision needed: retain all 2,997, or verify final-artifact and model-selection requirements then explicitly authorize a “keep only epoch 999” retention rule.

### Intercalation WFC restart files

Eight files are under `/scratch16/pclancy3/yi/intercalation_switch_audit_20261130/pilots/`. Each is **4,859,111,436 B**; total **38,872,891,488 B**. They are distinct inodes (`nlink=1`), have no captured SHA-256 and no verified archive replacement. Their current Slurm queue check found no matching active job. Source job receipts are in `intercalation_switch_audit_20261130/evidence_v2/pilots/qe_results_receipt.json`.

| Relative path under `pilots/` | Job | Captured run outcome |
|---|---:|---|
| `qe_neb_adaptive/out/sb2te3_1/sb2te3.save/wfc1.dat` | 33370202 | 2026-11-30 22:51–23:08 UTC; cancelled early; only image 1 SCF converged; endpoint max force ≈0.368 eV/Å |
| `qe_neb_adaptive/out/sb2te3_2/sb2te3.save/wfc1.dat` | 33370202 | Same 22:51–23:08 UTC job; intermediate image SCF not converged |
| `qe_neb_adaptive/out/sb2te3_3/sb2te3.save/wfc1.dat` | 33370202 | Same 22:51–23:08 UTC job; did not reach NEB acceptance gate |
| `qe_neb_continuation/out/sb2te3_1/sb2te3.save/wfc1.dat` | 33369796 | Started 2026-11-30 22:24 UTC; cancelled by job 3901; `neb.x` failed; no SCF convergence |
| `qe_neb_wfc/out/sb2te3_1/sb2te3.save/wfc1.dat` | 33370148 | Started 2026-11-30 22:31 UTC; cancelled; `neb.x` failed |
| `qe_neb_wfc/out/sb2te3_2/sb2te3.save/wfc1.dat` | 33370148 | Same 22:31 UTC job; second image; not converged |
| `qe_neb_wfc/out/sb2te3_3/sb2te3.save/wfc1.dat` | 33370148 | Same 22:31 UTC job; third image; not converged |
| `qe_endpoint_continuation/out/sb2te3.save/wfc1.dat` | 33369761 | Started 2026-11-30 22:09 UTC; completed (elapsed 15:07); SCF converged, but max force ≈0.368 eV/Å; non-spin and missing magnetic/SOC acceptance gates |

None passed a scientifically accepted NEB or endpoint-minimum gate. The single endpoint WFC might support only the same non-spin diagnostic continuation; the others preserve failed/cancelled pilot restart state. Keep all eight on hold until the owner chooses whether to retain failed restart evidence or keep only the endpoint diagnostic. Before any eventual deletion, recheck current queue and whether a process has a path open. No operation tested open file descriptors in this audit.

### Grouped-A2 source paths

Prior R32/R33 reports summarize **1,781,506,196 B** across three exact-duplicate source paths and say their archive size/SHA matches, jobs completed, `required_for_reproduction=0`, references resolve to the archive, and queue `WorkDir` checks found no match. Two were scientific-threshold stops. However, those reports do not retain any of the three path strings, per-file sizes/SHA, job IDs, or archive target. They are absent from the current manifests and R4 database; the R4 metadata inventory did not cover Scratch16. Do not infer targets from `grouped_A2` directory names, size or nearby run folders. **No deletion is evidence-cleared** until the path-level audit/manifest is recovered or a bounded exact-path source/archive rehash is performed and registered.

## Figure 5 definition gap

The live Overleaf source is `de5adab0f53f0161878d12eb87a7b58b9196a8d4`; submitted Revision 1 is `f924ca6c11236c4b75469e290a0abff884c56c02`. The main text, SI and response are byte-identical. One Fig. 5 PDF differs: panel name/y-axis changed from **`Forward peak (eV)`** to **`Barrier (eV)`**, and the live version removed the footer warning that the DFT profiles still have SCF warnings. The submitted source has 3,303 paths; Overleaf has 115; 114 same-path files match and 3,188 submitted paths are absent from Overleaf.

The Figure 5 source profile/table, generating script/query row IDs and numerical definition have not been reconciled. These PDFs alone do not establish whether the plotted quantity is a forward directional peak or an initial-state-referenced barrier. Keep both source versions pinned, do not relabel the scientific result, and restore the DFT SCF caveat unless the underlying source and paper owner justify a change. Decision needed: which definition/table is authoritative and should the warning remain visible?

## Cleanup status and decisions

- Earlier authorized cleanup remains complete: 4,298 Revision 1 WFC/mixing files removed with receipts (3,817 WFC + 481 mixing restarts; 1,036,297,176,856 recorded bytes) and a stale 1.97 GB partial transfer removed. These do not include the eight intercalation restart files above.
- This round removed no scientific payload from `/data`, `/scratch4` or Scratch16. GitHub/MigrationBench branches #76–#78 were merged after checks and deleted. Scratch16 canonical MB is clean on only `main`; X-FORCE PR #26 remains under review, Scratch16 X-FORCE is clean on only `main` at capture.
- The exact-owner `/data` and `/scratch4` metadata snapshot remains the previous R4 capture (673,601 regular-file paths under `/data/pclancy3/yi`; 2,875 under `/scratch4/pclancy3/yi`, no traversal errors). It is a metadata inventory, not an atomic live scan or quota measurement.
- R44's five loose Scratch16 root files, old desktop copy, and detached local PR #49 worktree remain held pending source/ignored-file disposition. R44 records the local `.venv` (~483 MB) and document/cache artifacts in the detached checkout.

The unresolved decisions are narrow: checkpoint retention policy; whether to keep all eight intercalation WFC files or only the endpoint diagnostic; recovery/re-scan of the three grouped-A2 paths; authoritative Figure 5 quantity and warning; and whether to retire the dirty desktop copy/detached local worktree after verified preservation. No deletion of these held groups has been performed.
