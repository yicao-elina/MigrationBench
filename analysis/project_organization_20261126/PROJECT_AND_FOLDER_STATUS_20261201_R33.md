# Rockfish project and folder map — R33

**Snapshot date:** 2026-12-01 UTC. This map combines the reconciled Scratch16 root listing (R32) with a fresh metadata-only scan of exactly `/data/pclancy3/yi` and `/scratch4/pclancy3/yi`. No other owners or mount-wide trees were scanned.

## Project layout and canonical homes

```text
/scratch16/pclancy3/yi/                         user project space
├── MigrationBench/                             canonical GitHub repo, main
│   └── code, manuscript/evidence maps, schemas, SQL, compact review artifacts
├── MigrationBench_data_archive/                MB raw/large archive + MB evidence catalog
│   ├── model weights, MD/NEB/DFT outputs, trajectories and immutable snapshots
│   └── storage_audits/                          dated inventories and transfer receipts
├── X-FORCE/                                    canonical GitHub repo, main
│   └── Paper 1/DUAL-X code, contracts, compact evidence, cross-project pointers
├── X-FORCE_data_archive/                       X-FORCE/DUAL-X large payload archive
├── 1-Cr-Sb2Te3/DATA_ASSETS/                    shared material data portal
├── revision1_migrationbench_runs/               historical/active MB campaign outputs
├── cross_element_generalization_*/              shared model training/evaluation campaigns
├── dualx_al_20261129/                           DUAL-X workspaces; root rollup still needed
├── intercalation_r0r1_20261130/                  active campaign; retain in place
├── intercalation_switch_audit_20261130/          dated audit and pilot evidence
├── NEB/DFT, grouped A2, Scratch-Lmax1 and MD roots
├── PolymerNetwork/Xingfei, FLARE and Smoke-Tests independent project roots
└── 108 top-level sidecar files                   held individually pending reference mapping

/data/pclancy3/yi/                               owned durable/storage tree; metadata inventory only
└── full scan archived + SQLite sidecar; no current deletion candidate cleared

/scratch4/pclancy3/yi/                            owned fast scratch tree; metadata inventory only
└── full scan archived + SQLite sidecar; no current deletion candidate cleared
```

There are two canonical Git source roots and two separate data-archive roots. The surrounding campaign workspaces remain separate and link to the canonical project through manifests, artifact IDs, hashes, and read-only SQL. A pointer or SQL row does not mean the payload has been physically moved into an archive. Keep large scientific payloads out of Git. Keep campaign ownership and scientific status explicit.

The R2 depth-limited classification still reports MLIP training/MD 86, Scratch-Lmax1 36, MB Revision 1/model evaluation 32, PolymerNetwork/generative 25, NEB/DFT 23, shared tools/HPC 6, canonical repos/archives 4, cross-element 4, governance/archive/smoke 4, FLARE 1 and X-FORCE/DUAL-X 1. These are first-level classification groups from that dated snapshot, not recursively refreshed counts.

## Canonical Git and evidence roots

| Root | Current synchronized main | State |
|---|---|---|
| `MigrationBench/` | `2e2bff586787e535c56405c239b006b4c07be1e0` | Clean `main...origin/main`; sole local branch `main`. |
| `X-FORCE/` | `d0820c1bdb3f3bc753ffab5a7ba360d34e1f76a2` | Clean `main...origin/main`; sole local branch `main`. |
| `MigrationBench_data_archive/` | Not a Git repository | Large MB payloads, frozen provenance snapshots and receipts. |
| `X-FORCE_data_archive/` | Not a Git repository | Large Paper 1/DUAL-X payloads and source-specific snapshots. |

All previously reviewed MigrationBench/X-FORCE PRs in the consolidation series are merged; the corresponding temporary source branches were deleted. The canonical Rockfish checkouts contain only `main`. R4 receipts are archived at `MigrationBench_data_archive/storage_audits/canonical_mainline_sync_20261201_r4/ROCKFISH_SYNC_RECEIPT.json` and `X-FORCE_data_archive/storage_audits/canonical_mainline_sync_20261201_r4/ROCKFISH_SYNC_RECEIPT.json`. Earlier R3/R32 hashes remain historical checkpoints.

The latest existing scientific provenance catalog remains MigrationBench R17 at `/scratch16/pclancy3/yi/MigrationBench_data_archive/provenance_catalog_snapshots/20261130_legacy_delta_r17/provenance_catalog_20261130_r17.sqlite`, 4,037,926,912 bytes, SHA-256 `58391ca6240ede9d7683e74053a48447c15714c6bcdd43a55367e109bdd610e1`, `quick_check=ok`, zero foreign-key violations. Do not mutate that immutable catalog to absorb a new filesystem snapshot.

The standalone Dec 1 metadata sidecar has 778,675 path entries in two snapshots and is separate from R17. The initial R1 upload was interrupted and marked incomplete; R2 is a complete valid transfer of the initial schema. A second attempt to upload the revised schema was interrupted in R3 and marked incomplete. The current authoritative bundle is under:

`/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/owned_roots_metadata_refresh_20261201/final_20261201_r4/`

The remote R4 SQLite SHA-256 is `7b02b8e3e64d67d40d4c21731d3317babbc7a4fef23af0dcd8bf7ed88738568a`; it is mode `0600`, passes `quick_check=ok`, has zero FK violations, contains two snapshots/778,675 entries, and records `content_hash_scope=NONE`. All 13 bundle members matched their manifest hashes. The Git sidecar loader/schema/queries are in [`analysis/owned_yi_inventory_20261201/`](../owned_yi_inventory_20261201/README.md). These are filesystem metadata records; no payload SHA was calculated. The owner queue snapshot reports 36 Slurm jobs and zero workdirs in these exact roots. It cannot rule out non-Slurm readers or jobs launched from another WorkDir.

The registered QMB08 federated query provides a reproducible bridge for the submitted Figure 5 slice and DUAL-X exact-checkpoint context; it returned 120 unique Figure 5 cells, 42 exact checkpoint-SHA matches, 24 cells without MB model SHA and 54 without an exact DUAL-X checkpoint match. It does not align task IDs or establish result equivalence. The full attempt-linked MigrationBench matrix remains incomplete; DUAL-X v14's 23×18/414 design cells do not imply that MigrationBench has 414 complete results.

## Fresh exact-root inventory and cleanup progress

| Exact root | Captured UTC | Regular files | Directories | Symlinks | Logical path-sum bytes | Allocated file bytes | >=100 MiB | >500 MiB | Errors | Current strict WFC/mix candidates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `/data/pclancy3/yi` | 2026-12-01 03:25:23 | 673,601 | 79,149 | 22,992 | 257,588,816,651 | 270,846,348,800 | 575 | 31 | 0 | 0 |
| `/scratch4/pclancy3/yi` | 2026-12-01 03:34:03 | 2,875 | 58 | 0 | 382,958,312 | 403,117,056 | 0 | 0 | 0 | 0 |

The complete `/data` scan took 1,062 seconds; both scans used `scandir` and `lstat`, did not follow symlinks, read file contents, or hash payloads. All regular-file paths reported uid 3901/gid 3001. `/data`'s 31 files above 500 MiB match the Nov 25 exact path and metadata list; the broad substring search had 712 WFC/mix-looking names, but strict QE `wfc<number>.dat`, `.wfc` and `.mix<number>` matching found zero in both roots. Eight zero-byte `.mix1`–`.mix4` paths recorded Nov 23 are absent now; this scan does not attribute their disappearance to this cleanup.

The owner-only queue snapshot (`squeue -u ycao73`, 2026-12-01 03:44:20 UTC) contained 36 rows and no WorkDir under either authorized root. No new deletion candidate was cleared. This check does not inspect open-file handles or non-Slurm processes. The two compressed full metadata inventories and selected review lists are archived beside the SQLite snapshot above; Git contains the compact report, hashes, loader, schema and queries, not the full 16 MiB JSONL stream.

Previously authorized Revision 1 cleanup remains recorded separately: 4,298 WFC/mixing files, 1,036,297,176,856 logical bytes. Earlier transfer partial cleanup also has its own receipt. Do not count either again in new totals.

| Candidate group | Evidence and disposition |
|---|---|
| Three duplicate grouped-A2 MD source trajectories | 1,781,506,196 B; exact source/archive size+SHA matches; runs complete; `required_for_reproduction=0`; current references resolve to archive; current queue WorkDir check has no match. **Retained pending exact-path retirement execution/receipt** because the WorkDir check cannot exclude a job launched elsewhere opening a source path. Historical source path must remain in provenance. |
| 2,997 cross-element intermediate MACE checkpoints | 889,524,761,151 logical B; payload hashes not computed; training/recovery history. Retained pending owner retention decision. |
| Eight intercalation WFC restarts | 8 × 4,859,111,436 B; restart-bearing pilot outputs. Retained pending owner retention/science decision. |
| Provenance SQLite snapshots | Distinct immutable snapshots around 3.97–4.04 GB. Retained; no duplicate equivalence established. |
| DUAL-X root manifest | Eight workspaces have fragmented manifests/stale job records; aggregate root rollup is missing. Retain; do not infer a complete campaign index. |
| Active `intercalation_r0r1_20261130/` | Active run contract says preserve sources in place. Retained. |
| Unmapped Scratch16 sidecars | 108 direct root files retained pending path/reference mapping. |

The X-FORCE legacy payload removal receipt discrepancy has been reconciled in merged PR #18 and is no longer an open receipt conflict. The three source duplicates above remain physically present. No new `/data` or `/scratch4` payload was deleted or moved in this update.

## Paper and science status

The submitted Revision 1 snapshot is pinned to source sync commit `334260cdda3869d55999081cd610b34bfba53257` and the 2026-11-09 Overleaf export. The live Overleaf tip remains unverified. The separate closed/unmerged PR #10 candidate is not the canonical paper source. The manuscript audit preserves its source text and flags, among other items, three canonical 81-atom QE NEB residuals of 0.38–3.2 eV/Å against a 0.03 eV/Å gate, SI Fig. S2 caption/data mismatch, MD terminal-label/status disagreement, and unsupported mechanism language from embeddings/SHAP. No scientific conclusions were rewritten in this organization update.

The MB→DUAL-X reuse channel makes the submitted Figure 5 exact-checkpoint subset queryable, but full MB model-matrix reuse is still partial. The full 15-model task queue has not been established as complete attempt-linked results, and complete manuscript claim→panel→source-row lineage is still pending. The shared MLIP diagnostics, failure-mode and active-learning decision logic should be connected additively through common run/failure/diagnostic identifiers; no active-learning improvement is claimed by the available evidence.

## Outstanding owner decisions

1. Keep or retire the 2,997 unhashed intermediate MACE checkpoints (889.5 GB logical).
2. Keep or retire the eight intercalation restart WFCs (~38.9 GB logical).
3. Confirm which submitted snapshot and provide/identify an exported current Overleaf version as the future paper authority; the live tip cannot be hashed from current evidence.
4. Decide whether the separate dirty desktop `Wiley-MigrationBench` working copy should be reconciled selectively or remain separate.
5. Decide whether to retire the three archive-duplicate MD source paths. The archive equality and current queue preflight are established, but the residual “job launched elsewhere reads exact path” gap remains. If you prefer conservative retention, keep them; otherwise retirement can proceed with an exact-path receipt and historical source-path preservation.

## Durable evidence paths

- Current project entrypoint: [README](README.md)
- Prior detailed root delta: [R32](PROJECT_AND_FOLDER_STATUS_20261201_R32.md)
- Previous Git sync checkpoint: [R3 sync record](ROCKFISH_CANONICAL_GIT_SYNC_20261201_R3.md)
- Fresh inventory source report: `analysis/rockfish_skipjack_migration_audit_20261121/phase2_data/data_yi_refresh_20261201/REPORT.md`
- Metadata SQL sidecar: `analysis/owned_yi_inventory_20261201/`
- Source manuscript authority audit: `analysis/revision1_evidence_bridge_20261126/claim_matrix_r3/MANUSCRIPT_SOURCE_AUTHORITY_AUDIT_R3.md`
- Matrix completeness audit: `analysis/revision1_evidence_bridge_20261126/MATRIX_SCOPE_AUDIT.md`
- Remote metadata archive and SQL snapshot: `/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/owned_roots_metadata_refresh_20261201/final_20261201_r4/`
