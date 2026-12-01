# Project and folder status R61 — 2026-12-02

This is an additive status update to [R60](../project_organization_20261201/PROJECT_AND_FOLDER_STATUS_20261201_R60.md). It corrects the table-cell denominator, indexes the current S4/S5 and historical-path alias SQL sidecars, and records the latest focused provenance audits. It does not replace the R2 full-root inventory or claim a current quota reading.

## Authorized roots and roles

Only these personal subtrees are in scope: `/data/pclancy3/yi`, `/scratch4/pclancy3/yi`, and `/scratch16/pclancy3/yi`. No sibling-owner paths are part of this audit.

| Root | Project role | Organization rule / current boundary |
|---|---|---|
| `/data/pclancy3/yi` | Historical inputs, prior checkouts, run outputs, and cleanup candidates | Retain source-native records and unresolved candidates. A path alias to an archive does not rewrite the historical run input or make an entire old checkout deletable. |
| `/scratch4/pclancy3/yi` | Separate Cr–Sb₂Te₃ and WSe₂ project materials | Keep independent project ownership and provenance; no evidence supports merging these into either main Git repository. |
| `/scratch16/pclancy3/yi` | Canonical code, organized data archives, and active/revision workspaces | Two canonical GitHub main checkouts: `MigrationBench/` and `X-FORCE/`. Keep `MigrationBench_data_archive/`, `X-FORCE_data_archive/`, and independent campaign workspaces as separate, mapped layers. A live check also found `neb_data_infra/` is a separate, noncanonical local Git root with no remote and uncommitted work; map its code/data before deciding whether to import it into MigrationBench or retire its checkout. |

The latest complete metadata inventory is R2, captured sequentially on 2026-12-01 09:53–10:18 UTC: `/data` 673,601 files / 79,150 directories / 22,992 symlinks / 257,588,816,651 logical bytes; `/scratch4` 2,875 files / 59 directories / 382,958,312 logical bytes; `/scratch16` 246,336 files / 41,467 directories / 1,273 symlinks / 1,438,564,855,420 logical bytes. This snapshot is non-atomic and predates subsequent file operations. A later attempted `/data` scan did not produce a summary, so these values are not a current inventory, post-cleanup total, quota, or free-space measurement.

## Scratch16 hierarchy

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                 canonical main Git repository
├── X-FORCE/                        canonical main Git repository
├── MigrationBench_data_archive/    versioned scientific payloads, SQL snapshots, receipts, inventories
├── X-FORCE_data_archive/           X-FORCE-specific archived payloads and snapshots
├── revision1_migrationbench_runs/  paper/revision campaign workspace; mapped to MB evidence
├── dualx_al_20261129/              active DUAL-X campaign workspace; preserve active job inputs
├── intercalation_*/                independent task/workspace roots; map before any move
├── neb_data_infra/                 noncanonical local Git root; mapping/merge decision pending
├── FLARE*/, Gen-COMPAS/, Smoke-Tests/ independent project or test roots; retain separate provenance
└── cross_element_generalization_*  compatibility symlinks after archive mapping, not extra payload copies
```

The PR #103 mainline-sync receipts record the two canonical GitHub clones at MigrationBench `30e99406086aaec85a35ae9867f692e889986dce` and X-FORCE `935e04ea1811064ad5a6c6abc020a668ef307d3b`, both clean and aligned with GitHub main in a fresh read-only check on 2026-12-02. The older `neb_data_infra/` directory is a third local Git root, not an additional canonical mainline: branch `master` at `2c3e46a`, no remote, 23 tracked files, 5 modified tracked files and 16 untracked paths (21 status entries total). Its commit message indicates a database/tutorial/Hugging Face release, so it needs committed-versus-working database and exact artifact mapping before content is moved or the checkout removed. Recheck all Git state before future cleanup.

## Cleanup ledger and holds

| Area | Verified action | Retained / unresolved |
|---|---|---|
| Revision-1 WFC/mixing pool | 3,817 WFC + 481 mixing restart files deleted with receipt; 4,298 files / 1,036,297,176,856 logical bytes recorded | No non-empty WFC/mixing files in the accessible personal Rockfish paths at the recorded scan. |
| `/data` old X-FORCE E1 | 44 files / 678,929,792 logical bytes removed after exact archive hash matching; ledgered | Quota delta was not measured. |
| `/data` old X-FORCE E3 | None | 517 files / 1,945,876,707 bytes remain held; job/restart mapping unresolved. |
| Old X-FORCE staged WFC blobs | None | Two blobs, about 9.84 GB, remain held pending archive/keep/discard choice. |
| Intercalation campaign | None | Eight WFC files, about 38.87 GB, remain held pending keep-all/endpoints/delete choice and job mapping. |
| Old MigrationBench checkout | One 320,656,648-byte shared initial structure has a verified archive alias; historical source paths remain unchanged | Nineteen files over 10 MB remain un-hashed or lack exact archive identity; do not infer the whole checkout can be removed. Hardlinked names can share one inode, so unlinking one does not necessarily release payload space. |

R61 therefore records a mapped hierarchy, not a claim that all large-file cleanup or quota reduction is complete. The earlier R2 list and deletion receipts remain the authority for exact candidate identities.

## SQL and provenance coverage

The SQL layer remains versioned, source-native SQLite snapshots and sidecars. The 11-source federation is intentionally capped; independent databases stay separate and are indexed by [`AUXILIARY_SQL_SNAPSHOTS.json`](../revision1_evidence_bridge_20261126/AUXILIARY_SQL_SNAPSHOTS.json). This index now includes the S4/S5 containment database and a query-ready one-row legacy-path alias database. Each package has its own pinned size, SHA-256, query file, and validation boundary.

### Claim and table counts

The R1 claim inventory has 639 rows; 227 are `TABLE_CELL` rows, all with evidence status `PARTIAL`. Correct decomposition is **216 numeric-valued cells + 11 labels/text cells = 227 `TABLE_CELL` rows**. Of the numeric-valued cells, 24 S3 cells have an exact source crosswalk; the remaining inventory contains **192 numeric-valued rows plus 10 label/text rows**. One S3 model label, `FT-600K`, was tokenized as `600` by the numeric-token field and must not be counted as a numeric result. The 192 token-bearing remainder is S2 12, R1 9, R2 43, R3 19, R4 1 actual numerical result (plus 2 formula-label rows), R5 11, R6 5, R7 47, R8 7, R9 19, R10 5, and R11 12. Generators and input manifests expose exact query keys for these tables, but the existing claim database has no row/column-level links for them. R2 Scratch-5% test force RMSE (`342±15`) remains a source-precision gap; R10 has an input-hash discrepancy; R11 cites a stored check result, not a new recomputation. Keep all three limitations explicit in a future crosswalk.

The S4/S5 sidecar has 52 R4 table cells (28 S4 and 24 S5), linked to two parent `TABLE_OBJECT` claims by containment. It creates zero cell-level claim IDs and has zero run/attempt links. S5 has output artifact links for 12 cells across six files; 12 cells lack a linked output. These 52 are source-side crosswalk records, **not** additional rows to subtract from the 639-row claim inventory. R59's `24 + 52 + 151 = 227` expression is only a bookkeeping residual without proven set equivalence and is not a claim-level coverage partition.

### Figure and matrix boundaries

- Strict figure-panel E2E audit: **0 complete / 29 partial / 1 missing**. Previous `TRACEABLE` statuses only represented registry pointers. Fig. 5 keeps 24 checkpoint identity conflicts unresolved; do not infer model identity from labels or values.
- MigrationBench has a 44 × 16 = 704 design space, not 704 measured results. The audited R4 snapshot has 110 sparse coverage rows, 229 result summaries, and 16 run records; 652 design combinations lack coverage metadata. Preserve null and malformed checkpoint hashes as gaps.
- DUAL-X v14 has 23 registered checkpoint hashes matching the frozen MB R1 registry, but this establishes identity only. It does not convert MigrationBench results into DUAL-X runs or demonstrate cross-project evaluation gain.
- The diagnostic → acquisition decision → oracle label → retraining input/checkpoint → matched holdout chain is not closed. MigrationBench has limited diagnostics and isolated oracle/model evidence but no acquisition decision lineage or matched holdout pair. X-FORCE has no populated acquisition/label/retraining entities; its historical E2 analysis did not pass the time-split fidelity gate. No active-learning gain is established.

## Decision queue

Only two material storage choices remain grouped for owner direction; keep their evidence intact until resolved:

1. Intercalation's eight WFC files (~38.87 GB): keep all, retain endpoints only, or delete all after job/restart mapping.
2. Two staged X-FORCE WFC blobs (~9.84 GB): move into the central archive, keep in the old checkout, or discard after exact mapping.

The 19 old MigrationBench large-file candidates and X-FORCE E3 set are evidence-mapping holds, not yet cleanly framed delete choices. The previous `ws6` workspace remains unexplained. A live 2026-12-02 Slurm read found six running `ws7c` jobs and twelve dependent pending jobs, plus three running `ws8-omat0-ft` tasks and three dependent pending `model_gate` jobs under `/scratch16/pclancy3/yi/dualx_al_20261129`; a separate `xingfei-repair-launch` job is pending on dependencies. The `ws7c` jobs report `/home/ycao73` as Slurm `WorkDir` while their command scripts point into the Scratch16 workspace. Preserve all jobs and workspaces; reconcile their run/manifest path mapping before moving anything. This scheduler snapshot is point-in-time, not a completion claim.

## Validation boundary

The legacy alias package now contains a query-ready `legacy_path_alias.sqlite` (20,480 bytes, SHA-256 `eeb2131aa6c856653b2438a0a509af007f43765a22f43bbc4e1ebe8750084692`), `quick_check=ok`, zero foreign-key violations, and one row. It maps the historical `/data` name to an archive URI by content identity; it does not rewrite run records or confer scientific acceptance. The R60 project hierarchy and cleanup figures remain historical at their captured times; refresh the three-root inventory only when a complete personal-root pass can be archived with its receipt.
