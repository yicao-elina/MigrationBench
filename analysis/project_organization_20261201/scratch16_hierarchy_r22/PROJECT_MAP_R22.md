# Scratch16 project and folder map — R22 (2026-12-01)

This map describes only `/scratch16/pclancy3/yi`. It preserves the historical R2 metadata-only snapshot captured 2026-12-01 09:53–10:18 UTC and adds a narrow, receipt-backed overlay for the two cross-element campaigns moved after capture. No R22 filesystem rescan, symlink following, payload inspection, or claim mapping was performed. Folder-family labels are navigation aids, not verified project/campaign identities or scientific provenance.

## Scratch16 hierarchy

```text
/scratch16/pclancy3/yi/  [scope root; 104 loose files; 36,844,706 logical bytes]
├── 224 current actual first-level directories + 2 compatibility symlink aliases
│   ├── 41,242 nested actual directories  [derived from R2 + move receipt]
│   ├── 246,336 regular files
│   └── 1,275 symlink entries  [R2 aliases + 2 post-snapshot compatibility aliases]
└── MigrationBench / X-FORCE repositories and their data archives plus independent projects/campaigns
```

R2 contains 41,467 actual directory rows including scope root `.`, 246,336 regular files, 1,273 symlinks, and zero special entries. At capture, total logical file bytes were **1,438,564,855,420**. The receipt-backed overlay preserves the moved directory payloads under the archive and replaces their two former root directories with 119-byte symlinks. Derived current-layout metadata totals are 41,467 actual directories, 246,336 files, and 1,275 symlinks; logical file bytes remain **1,438,564,855,420** because symlink entries contribute zero logical bytes. The two aliases have 238 bytes of `lstat` allocation, reported separately. These are metadata-derived path totals, not quota usage or reclaimable space.

## Verified post-snapshot layout delta

The archived move receipt records a same-filesystem directory rename after R2 capture. It verifies the two campaign subtrees at the archive destination, unchanged counts/bytes, and relative compatibility symlinks at the former root names. A targeted `lstat`/`readlink` check independently confirmed each current root alias is 119 bytes. The old 594.105 GB and 297.052 GB root entries are historical R2 directory totals; data is reattributed once under the MigrationBench archive family below. Receipt: `ARCHIVE_MOVE_RECEIPT_R1.json` in the private owner-scoped Rockfish campaign archive. Link mtimes are recorded in UTC: 2026-12-01T10:34:00.067599Z and 2026-12-01T10:34:00.067929Z.

| R2 first-level directory | R2 logical size | Current root entry | Target classification |
|---|---:|---|---|
| `cross_element_generalization_seeds_20261004` | 594.105 GB (historical) | 119-byte symlink; mtime `2026-12-01T10:34:00.067599Z` | Payload reattributed under archive family, once |
| `cross_element_generalization_final_20261004` | 297.052 GB (historical) | 119-byte symlink; mtime `2026-12-01T10:34:00.067929Z` | Payload reattributed under archive family, once |

The overlay changes family attribution only for the two receipt-identified subtrees; the two symlinks add 238 bytes of `lstat` allocation, separate from logical file bytes. It does not assert any other post-R2 directory has remained unchanged.

R21 labels for 222 existing directories are inherited unchanged and **not re-audited in R22**. R22 adds four explicit navigation-only labels using dated project-status context; those do not claim payload or run verification. All 226 rows remain `PATH_NAVIGATION_ONLY`; project identity, campaign identity, and scientific provenance are `NOT_ASSESSED`.

## Folder-family totals

| Navigation family (receipt-backed overlay) | First-level actual dirs | First-level symlink aliases | Nested real dirs | Regular files | Symlink aliases (all depths) | Logical GB | Non-directory allocated path bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Canonical repositories and archives | 4 | 0 | 9,641 | 44,128 | 9 | 1003.751 | 1,004,743,737,856 |
| X-FORCE / DUAL-X experiments | 2 | 0 | 3,291 | 25,809 | 137 | 110.345 | 111,484,270,080 |
| Intercalation campaigns | 2 | 0 | 302 | 2,764 | 44 | 94.165 | 94,230,450,176 |
| MLIP training and MD campaigns | 86 | 0 | 7,592 | 26,579 | 9 | 55.187 | 55,758,339,072 |
| MigrationBench NEB / DFT campaigns | 23 | 0 | 2,664 | 13,488 | 58 | 45.761 | 46,123,086,848 |
| FLARE project | 1 | 0 | 481 | 4,399 | 2 | 42.847 | 42,967,335,936 |
| MigrationBench Revision 1 / model evaluations | 32 | 0 | 3,684 | 13,623 | 6 | 31.247 | 31,608,750,592 |
| Lmax1 diagnostic campaigns | 36 | 0 | 6,980 | 47,944 | 0 | 25.973 | 27,010,109,440 |
| Shared tools and HPC environment | 7 | 0 | 2,028 | 24,717 | 990 | 15.887 | 16,465,253,888 |
| PolymerNetwork / generative projects | 25 | 0 | 4,268 | 40,683 | 18 | 10.802 | 11,728,676,352 |
| Project governance / archives / smoke tests | 4 | 0 | 299 | 2,027 | 0 | 1.484 | 1,573,792,256 |
| Cross-element training and replicas | 2 | 2 | 12 | 71 | 2 | 1.080 | 1,082,208,494 |

First-level counts distinguish actual directories from the two compatibility symlink aliases. Recursive symlink aliases include all depths. Family logical sums count the relocated payload once under the archive family; root loose files are listed separately above.

## Largest first-level directories

| Current first-level name | Navigation family | Nested real dirs | Regular files | Symlink aliases | Logical GB (overlay) | Status/evidence |
|---|---|---:|---:|---:|---:|---|
| `MigrationBench_data_archive` | Canonical repositories and archives | 2,207 | 13,055 | 1 | 979.136 | R2 baseline plus same-filesystem move receipt |
| `dualx_al_20261129` | X-FORCE / DUAL-X experiments | 2,240 | 17,281 | 133 | 109.740 | Not refreshed after R2 |
| `intercalation_switch_audit_20261130` | Intercalation campaigns | 228 | 1,768 | 44 | 79.892 | Not refreshed after R2 |
| `FLARE` | FLARE project | 481 | 4,399 | 2 | 42.847 | Not refreshed after R2 |
| `revision1_migrationbench_runs` | MigrationBench Revision 1 / model evaluations | 1,939 | 8,597 | 0 | 24.990 | Not refreshed after R2 |
| `X-FORCE_data_archive` | Canonical repositories and archives | 1,709 | 10,579 | 0 | 20.466 | Not refreshed after R2 |
| `intercalation_r0r1_20261130` | Intercalation campaigns | 74 | 996 | 0 | 14.273 | Not refreshed after R2 |
| `mace_neb_cr_historical_reconstructed_four_model_20261016` | MigrationBench NEB / DFT campaigns | 433 | 2,570 | 0 | 11.845 | Not refreshed after R2 |
| `defects_scripts` | Shared tools and HPC environment | 442 | 7,766 | 58 | 10.882 | Not refreshed after R2 |
| `foundation_self_relaxed_4x3_20261024_r02` | MLIP training and MD campaigns | 250 | 2,202 | 0 | 10.439 | Not refreshed after R2 |
| `scratch_lmax1_g3_tier1_retry_20261025_r01` | Lmax1 diagnostic campaigns | 44 | 380 | 0 | 9.729 | Not refreshed after R2 |
| `Gen-COMPAS` | PolymerNetwork / generative projects | 3,599 | 36,010 | 4 | 6.943 | Not refreshed after R2 |
| `neb_fixed_vs_self_matrix_20261019` | MigrationBench NEB / DFT campaigns | 453 | 2,681 | 0 | 6.003 | Not refreshed after R2 |
| `MigrationBench_rockfish_cr_neb_20261013` | MigrationBench NEB / DFT campaigns | 133 | 1,674 | 0 | 5.846 | Not refreshed after R2 |
| `mace_four_model_MD_continuation_20260930` | MLIP training and MD campaigns | 11 | 63 | 0 | 5.640 | Not refreshed after R2 |
| `mace_seedreplica_1ns_20261005_ft600k_multit` | MLIP training and MD campaigns | 10 | 68 | 0 | 5.157 | Not refreshed after R2 |
| `md_continuation_1ns_rockfish` | MLIP training and MD campaigns | 2 | 20 | 0 | 4.634 | Not refreshed after R2 |
| `mace_neb_cr_perturbed_repeats_retry2_20261016` | MigrationBench NEB / DFT campaigns | 296 | 1,436 | 0 | 4.484 | Not refreshed after R2 |
| `scratch_lmax1_g3_perturb_20261025_r01` | Lmax1 diagnostic campaigns | 32 | 320 | 0 | 4.265 | Not refreshed after R2 |
| `1-Cr-Sb2Te3` | MigrationBench NEB / DFT campaigns | 372 | 932 | 58 | 3.913 | Not refreshed after R2 |

Large directory size does not establish duplication, staleness, or safe cleanup. This map makes no move or deletion recommendation. Preserve active campaign workspaces and restart dependencies until their exact job/run, alias, and artifact identities are reconciled.

## Four R22 navigation additions

| First-level path | Navigation family | Basis |
|---|---|---|
| `dualx_al_20261129` | X-FORCE / DUAL-X experiments | R22 additive navigation label from the dated project-status map; no payload inspection |
| `intercalation_r0r1_20261130` | Intercalation campaigns | R22 additive navigation label from the dated project-status map; no payload inspection |
| `intercalation_switch_audit_20261130` | Intercalation campaigns | R22 additive navigation label from the dated project-status map; no payload inspection |
| `shared_infrastructure` | Shared tools and HPC environment | R22 additive navigation label from the dated project-status map; no payload inspection |

## Queryable private detail

The full nested directory TSV and SQLite remain in the private personal Rockfish archive. They contain 41,467 directory rows through depth 18. Query with `query_r22.py` and `QH22_01`–`QH22_06`; `QH22_04/05` expose nested names and remain private. The public repository includes the schema, query definitions, R22 generator, first-level navigation labels, aggregate table, and hashes/row-count pointers only.

The archive receipt is retained privately; its SHA-256 pointer is recorded in `PUBLIC_R22_STATUS_MANIFEST.json`.
