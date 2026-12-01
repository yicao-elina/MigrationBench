# Project and folder status R62 — 2026-12-02

R62 refreshes the project hierarchy and canonical GitHub milestones after MigrationBench PRs #108/#109 and X-FORCE PR #42. It uses the complete, sequential, metadata-only R2 inventory captured 2026-12-01 09:53–10:18 UTC plus a read-only Scratch16 top-level listing at 2026-12-01 17:48 UTC. Counts and logical sizes below are inventory values, not a current quota reading; the root scan is non-atomic and predates the PR merges.

## Authorized scope and storage roll-up

Only these paths are in scope. Sibling owners are excluded.

| Root | Role | Files | Directories | Symlinks | Logical bytes |
|---|---|---:|---:|---:|---:|
| `/data/pclancy3/yi` | historical inputs, prior workspaces, run outputs, cleanup candidates | 673,601 | 79,150 | 22,992 | 257,588,816,651 |
| `/scratch4/pclancy3/yi` | separate Cr–Sb₂Te₃ and WSe₂ project material | 2,875 | 59 | 0 | 382,958,312 |
| `/scratch16/pclancy3/yi` | canonical repositories, central archives, active campaigns and research workspaces | 246,336 | 41,467 | 1,273 | 1,438,564,855,420 |

R2 completed with zero traversal errors. It uses `lstat` metadata only, reads no payload contents, and follows no symlinks. The SQLite inventory is 518,832,128 bytes, SHA-256 `496a801ddb9b9b95af8198bede57ac3427abba9cc77ce258062eacbedc42eb4d`, `quick_check=ok`, foreign-key violations 0. Its allocation totals are path sums, not filesystem quota or reclaimable-space measurements. `/data` and `/scratch4` scans reported no exact WFC/mixing basenames; a separate `/data` listing had 575 files at least 100 MiB (31 above 500 MiB), while `/scratch4` had none at least 100 MiB. These are inventory leads, not delete approvals.

## Project and folder hierarchy

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                     canonical GitHub repository; code, schemas, compact evidence, paper-facing artifacts
├── X-FORCE/                            canonical GitHub repository; DUAL-X code, protocol and evidence pointers
├── MigrationBench_data_archive/        large MB inputs/outputs, immutable snapshots, SQL databases, manifests and receipts
├── X-FORCE_data_archive/               large DUAL-X payloads, archived workspaces, snapshots and receipts
├── revision1_migrationbench_runs/      Revision-1 campaign payloads; map into MB evidence by hashes and run IDs
├── dualx_al_20261129/                  active DUAL-X workspace; preserve submitted/running jobs and inputs
├── cross_element_generalization_*/     large model campaign roots and compatibility symlinks; preserve until aliases/jobs reconcile
├── intercalation_*/                    independent task campaigns; keep separate until job/restart mapping is complete
├── neb_data_infra/                     third, noncanonical local Git root; data identities mapped, source code migration incomplete
├── FLARE/                              independent MLIP/active-learning project and assets
├── Gen-COMPAS/                         independent project root
├── Smoke-Tests/                        validation/smoke workspaces, not publication evidence by default
├── 1-Cr-Sb2Te3/, cr*/ and dft*/         separate materials/DFT/NEB studies; map per campaign, do not absorb by name alone
├── polymer*/xingfei*/                  polymer and Xingfei project workspaces, separate identity and campaign lineage
├── shared_infrastructure/, venv/, ...  environment/helpers; identify consumers before removal
└── loose scripts, logs, manifests      root-level legacy helpers; classify to a canonical source or dated archive before cleanup

/data/pclancy3/yi/       historical source/output root; retain original paths and use immutable aliases in catalogs
/scratch4/pclancy3/yi/   separate project-data root; do not blend into either canonical repository
```

### Which files belong where

| Layer | Canonical location | Content rule |
|---|---|---|
| Versioned source | `MigrationBench/`, `X-FORCE/` | schemas, compact queryable evidence, code, manifests, validation, paper-facing source/figures; keep two GitHub `main` repositories as the only canonical Git roots |
| Data archive | respective `*_data_archive/` | raw QE/DFT, model weights, large MD trajectories, immutable SQLite snapshots, checksums and transfer/cleanup receipts; use date- and campaign-scoped folders |
| Active campaign | its current Scratch16 workspace | retain scheduler input/output, restart files and environment while jobs or restart decisions remain live; do not reorganize active directories |
| Evidence index | MB revision-1 evidence bridge plus separate auxiliary SQLite snapshots | exact artifact and model hashes, source grain, SQL query packs, status vocabularies and repository-relative pointers; no silent promotion from inventory to scientific acceptance |
| Independent project | existing named project root | keep separate when objectives, ownership, protocols or paper lineages differ; link through explicit manifests rather than moving into MB/X-FORCE |

## Canonical Git status

GitHub main was verified after the current merges:

| Repository | GitHub `main` | Recent milestone | Rockfish Scratch16 checkout |
|---|---|---|---|
| MigrationBench | `706ec3eb391c78f547b238e5df3d29c51f002196`, tree `005fe697456c892c0723759f1c3e8cf8d1851687` | PR #108 R4 matrix and #109 portable NEB preview tools merged; both `test-and-audit` checks passed; remote topic branches removed | Synced by R36 from R35 base `7e540ccbe7c96b7e5dff6f9c89fd69bf4cd52b84`; main/origin-main refs, 21 tracked delta hashes, Git index, and matrix SQLite integrity/counts match. Rockfish has no Git CLI, so full remote `git status` remains unavailable. [R36 receipt](sync_receipts/migrationbench_canonical_sync_r36_20261202.json). |
| X-FORCE | `309946032e910eafaa416457cb25b77dcf56fb22`, tree `ddcccc6e0c369a85ccaf884db438ced042d94e55` | PR #42 adds MB matrix source pin; PR #43 updates and validates the pin contract; both `guardrails` passed and both are merged | Synced first by R23 after #42, then by R24 after #43 from base `83d75795957c1610f5af872928bee3c68dbf945a`; refs, 3 tracked delta hashes, and index match. X-FORCE package validator and checksums pass locally. Rockfish Python is 3.6.8 and cannot parse the validator's `from __future__ import annotations`; full remote `git status` is unavailable. [R23 receipt](sync_receipts/x_force_canonical_sync_r23_20261202.json) · [R24 receipt](sync_receipts/x_force_canonical_sync_r24_20261202.json). |

The two Scratch16 repository paths now contain the current GitHub main commits, with only `main` as the intended canonical branch and main/origin-main refs equal. Sync used the same audited technique as prior Rockfish receipts: local GitHub fetch, self-contained Git pack/index transfer, exact tracked-file delta and clean index update, and per-path SHA-256 verification. This was not a remote `git pull`; the Rockfish login environment still lacks Git. The dated receipts preserve pack/index and transfer metadata. The third `neb_data_infra/` Git root is still noncanonical and has modified/untracked files; only its database evidence and selected preview tools are mapped. Do not remove it until the remaining useful source is either migrated with hashes and owner/author attribution or explicitly excluded.

X-FORCE `validate_extension.py` was first run after PR #42 and exposed a stale assertion on the old MB main SHA `7e540cc`. PR #43 fixed the validator and added checks for the matrix path, size/hash, manifest, source hash, row counts and status boundaries; the full validator, all package checksums, and `guardrails` pass. The final current X-FORCE main is `3099460`.

## Revision-1 evidence and matrix status

MigrationBench PR #108 adds the queryable R4 model/task sidecar:

- 44 model records × 16 task records = 704 registered design cells.
- 110 coverage metadata rows, 229 result summaries, 16 run rows, and 3 explicit result/run links.
- 52 model-specific pairs have coverage metadata; 16 other coverage rows have no model ID.
- Only 3 design cells have exact result/run links; all are terminal failures excluded scientifically. 649 cells have no coverage metadata or result summary.
- 10/44 checkpoint hashes are valid; 33 are missing/empty and one malformed.
- SQLite is 626,688 bytes, SHA-256 `ae25c61a456d14943601053f737c0ab0062a0004325e17ee434f9e9be36b3e45`; its manifest pins source R4 SHA `d033f47913eaf33d61a2ce7b0b0281b90b385d23190890a97f477e2f901896d7`.

These are design and source-observation counts, **not 704 measured model results**. X-FORCE PR #42 pins this exact sidecar without copying it and requires exact checkpoint SHA plus task/protocol/split matching. Its pin does not create DUAL-X run rows or prove active-learning gain.

The existing table-cell inventory contains 202 non-S3 claim rows, all evidence `PARTIAL`. A read-only key audit found 152 with exact source-key/aggregate memberships, 17 blocked or check-only, and 33 labels/text. Principal gaps: 11 R3 grouped-NEB cells point to a hash-mismatched source version, one R2 source-precision gap, five R10 cells lack their NPZ input, and four R11 differences are stored checks rather than fresh reruns. The missing 12 generated TeX files block output-hash comparison but do not themselves block source membership. This classification is not yet a committed SQL sidecar.

Other boundaries remain: strict figure-panel E2E is 0 complete / 29 partial / 1 missing; the 11-source federation stays separate from indexed auxiliary SQLite snapshots; NEB source variants and 15 exact QE identity links are mapped but scientific convergence remains `NOT_ASSESSED`; the active-learning diagnostic→selection→oracle→retraining→matched-holdout chain remains open.

## Cleanup and organization progress

| Area | Current evidence/status |
|---|---|
| Revision-1 WFC/mixing pool | 3,817 WFC + 481 mixing restart files deleted with receipt: 4,298 files / 1,036,297,176,856 logical bytes recorded. At the recorded accessible-personal-path scan, no non-empty WFC/mixing files remained. |
| `/data` old X-FORCE E1 | 44 files / 678,929,792 logical bytes removed after exact archive hash matching; quota change not measured. |
| `/data` old X-FORCE E3 | 517 files / 1,945,876,707 bytes held pending job/restart mapping. |
| Staged X-FORCE WFC blobs | Two files, about 9.84 GB, held pending archive/keep/discard choice. |
| Intercalation | Eight WFC files, about 38.87 GB, held pending job/restart mapping and owner choice. |
| Old MigrationBench checkout | One 320,656,648-byte structure has a verified archive alias; 19 files over 10 MB remain identity-mapping holds. Do not infer the whole checkout is removable. |
| Scratch16 active studies | largest R2 roots: cross-element seeds 594.1 GB, cross-element final 297.1 GB, active DUAL-X 109.7 GB, MB archive 88.0 GB, intercalation switch audit 79.9 GB, FLARE 42.8 GB, Revision-1 runs 25.0 GB, X-FORCE archive 20.5 GB, intercalation R0/R1 14.3 GB. Preserve active jobs/workspaces. |

Logical byte size does not prove recoverable allocation, duplicate identity, staleness, or safe deletion. Existing files in `/data` and `/scratch4` remain untouched unless an exact candidate has owner/path, hash/lineage, scheduler/restart, and destination evidence. No current quota read is available.

## Decision queue

Two storage choices are ready to present as owner decisions; other holds still need evidence work:

1. **Intercalation eight WFC files (~38.87 GB):** retain all, retain endpoints only, or delete all after job/restart mapping.
2. **Two staged X-FORCE WFC blobs (~9.84 GB):** archive centrally, keep in the old checkout, or discard after exact mapping.

Do not ask the owner to choose on the 19 MigrationBench candidates, X-FORCE E3 set, or unexplained `ws6` workspace yet; those are not decision-ready until their exact jobs, consumers, and restart requirements are known. Keep the six `ws7c` running/twelve pending jobs and three running plus three pending `ws8-omat0-ft`/`model_gate` tasks from the last scheduler snapshot intact. Refresh that point-in-time list before any workspace action.

## Next controlled steps

1. Keep the two Scratch16 canonical checkouts pinned to their current GitHub main SHAs; rerun the pack/delta receipt procedure after future merges. Do not delete or overwrite source workspaces to simulate Git synchronization.
2. Merge the additive table-cell classification sidecar after its own builder/validator/CI passes; preserve all incomplete statuses and blocked reasons.
3. Fix and validate the X-FORCE #42 pin validator against the new MB SHA, matrix database hash, manifest hash, and status boundary.
4. Migrate any remaining valid `neb_data_infra/` source tools through a separate reviewable PR; keep upload/publish actions and unverified tutorial/notebook edits outside that migration.
5. Refresh the metadata-only three-root inventory and scheduler state after Git sync; keep deletion evidence and quota measurements separate.
6. Only after consumers and jobs resolve, map remaining campaign roots into central project archives. Do not perform bulk folder moves based solely on names or size.

R62 is a hierarchy and control report, not a declaration that full storage cleanup or scientific provenance closure is finished.

Small transfer pack/index/archive/index artifacts remain in the dated Rockfish sync-audit directories for reconstruction. A removal command for those temporary artifacts was rejected by the automatic review as an `rm -f` style cleanup; no alternative deletion was attempted. Their sizes are under 1 MB for the MB transfer delta and under 30 KB for each X-FORCE delta, apart from the transferred clean Git index files retained with the receipts.
