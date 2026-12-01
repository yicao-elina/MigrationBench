# Post-sync project and folder status — 2026-12-01 UTC

This is the post-merge sync update to the R63 hierarchy and inventory snapshot. R63 remains the detailed point-in-time inventory, size roll-up, cleanup ledger, and decision queue; its statements about Git state are superseded here. This update covers only Alina's authorized personal roots: `/data/pclancy3/yi`, `/scratch4/pclancy3/yi`, and `/scratch16/pclancy3/yi`.

## Current canonical repositories

| Canonical root | GitHub main | Scratch16 main / origin-main | State |
|---|---|---|---|
| `/scratch16/pclancy3/yi/MigrationBench` | `459aad13d6458e40eecd8b011b3ff01f0c221b40` (tree `fd4eca84cf917e9dec9d086ce4ea578b0e80353b`) | same / same; R37 from `706ec3eb391c78f547b238e5df3d29c51f002196` | PRs #108–#112 merged. Includes matrix registration, project hierarchy, and table-cell source-link package. |
| `/scratch16/pclancy3/yi/X-FORCE` | `4a5cf13d67ca4206e5efb8b3773eca3c3c409dd0` (tree `d6427d82b6adc9bedb5ec22f5e09fc26d6d56656`) | same / same; R25 from `309946032e910eafaa416457cb25b77dcf56fb22` | PRs #42–#44 merged. DUAL-X pins MigrationBench's immutable R4 matrix and separately indexes the R1 table-cell source map. |

Sync transferred self-contained pack/index files, exact tracked-file deltas, and clean tracked indexes. All 17 MigrationBench and 4 X-FORCE changed-file SHA-256 checks passed on Rockfish. The R4 matrix, R1 table-cell index, and R2 personal-root inventory each passed SQLite `quick_check`; foreign-key violations were zero. See `migrationbench_canonical_sync_r37_20261201.json` and `x_force_canonical_sync_r25_20261201.json` in this folder. Rockfish has no Git executable, so these receipts verify commit refs, tree IDs, index and tracked-file hashes, but do not claim a full remote `git status`.

The detailed MigrationBench R4 matrix is pinned by X-FORCE as the only cross-project model/performance/design source. Its `44×16=704` cells are a registered design space, not 704 completed measurements. There are 52 model/task coverage metadata pairs, 3 result/run-linked pairs (all terminal failures, scientifically excluded), and 649 pairs with no coverage/result summary. Checkpoint SHA-256 is valid for 10/44 model records. The separate 202-cell table source index has 152 exact-key/aggregate/stored-check mappings, 17 blocked/check-only, and 33 label/text; every evidence status remains `PARTIAL`, science `NOT_ASSESSED`, and run/attempt `NOT_LINKED`. It imports no DUAL-X outcomes.

## Project and folder map

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                 sole canonical MB Git checkout
├── X-FORCE/                        sole canonical DUAL-X Git checkout
├── MigrationBench_data_archive/    MB raw inputs, MD/NEB/DFT payloads, models, SQL snapshots, checksums, receipts
├── X-FORCE_data_archive/           DUAL-X raw/model/workspace payloads, SQL sources, checksums, receipts
├── revision1_migrationbench_runs/  Revision-1 campaign payloads; map by run IDs and hashes
├── dualx_al_20261129/              active DUAL-X workspace; preserve jobs and restart files
├── cross_element_* / intercalation_*
│                                  separate active/legacy campaign families; retain until job/restart/alias mapping
├── neb_data_infra/                 noncanonical source root; selected evidence mapped, remaining useful code migration open
├── FLARE/, Gen-COMPAS/, polymer*/  independent projects; cross-link by manifests, do not merge by naming similarity
├── 1-Cr-Sb2Te3/, cr*/, dft*/       separate materials and DFT/NEB studies
└── Smoke-Tests/, shared_infrastructure/, environments, loose scripts
                                   validation and shared infrastructure; identify consumers before cleanup

/data/pclancy3/yi/                  historical input/output and prior-work root; keep source paths immutable in catalogs
/scratch4/pclancy3/yi/              separate Cr-Sb2Te3 and WSe2 data/workspaces
```

Use four storage layers: (1) versioned source, schemas, compact queries, manifests, and paper-facing outputs in the two canonical repos; (2) immutable raw data, model weights, large trajectories, SQLite snapshots and transfer receipts in the corresponding `*_data_archive/`; (3) active scheduler workspaces stay in place until jobs/restarts are resolved; (4) independent projects stay in their own roots and link through explicit manifests. Campaign identity should be material/system → protocol/task → model/checkpoint hash → seed → job/run/attempt → output artifact; figures and table cells link to source rows/artifacts and then to manuscript claims. Never infer a result from a filename or a registered design cell.

## Scoped roots and cleanup status

R2's metadata-only scan (2026-12-01, no payload reads and no symlink following) reported `/data/pclancy3/yi`: 257.59 GB logical across 673,601 files; `/scratch4/pclancy3/yi`: 382.96 MB across 2,875 files; `/scratch16/pclancy3/yi`: 1.439 TB logical across 246,336 files. These are path-summed logical bytes, not current quota or reclaimable space, and predate the final sync. The SQL inventory is 518,832,128 bytes, SHA-256 `496a801ddb9b9b95af8198bede57ac3427abba9cc77ce258062eacbedc42eb4d`.

- The authorized Revision-1 cleanup removed 3,817 WFC and 481 mixing restart files (4,298 files; 1,036,297,176,856 logical bytes recorded). The scan then found no non-empty WFC/mixing files in accessible personal scope.
- `/scratch4` has no files at least 100 MiB in the R2 scan; its 2,875 files remain in their separate Cr-Sb2Te3/WSe2 project folders.
- `/data` has 575 files at least 100 MiB (31 above 500 MiB), concentrated in FLARE data and `.conda`; large QE/NEB outputs, model packs, hardlinks and shared environments remain preserved without payload hashes/consumer or job evidence sufficient for deletion.
- Scratch16's largest active/legacy campaign roots remain preserved. In particular, do not remove the 19 MigrationBench identity candidates, X-FORCE E3 set, `ws6`, running/pending `ws7c`/`ws8` jobs, or third `neb_data_infra` Git root until their exact provenance and consumers are resolved.

The existing two decision-ready WFC choices remain: (1) eight intercalation WFC files (~38.87 GB): retain all, retain endpoints, or delete after job/restart mapping; (2) two staged X-FORCE WFC blobs (~9.84 GB): archive centrally, keep, or discard after exact mapping. These choices do not authorize deletion of the unresolved holds above. Quota deltas are unavailable. Small transfer artifacts stay in the dated audit folders: automatic review rejected the `rm -f`-style removal command, so the recorded files were retained.

## Work still required for full provenance closure

- Reconcile all campaign payloads and shared model/checkpoint identities across Scratch16 roots; the R2 scan maps paths but does not prove full scientific provenance.
- Complete DFT/QE inputs, force/residual and per-step SCF lineage for the provisional NEB evidence; preserve the manuscript audit findings.
- Close the blocked table-cell sources and strict figure-panel E2E chain; current figure audit remains 0 complete / 29 partial / 1 missing.
- Map diagnostics → acquisition choice → oracle evaluation → retraining → matched holdout for active-learning gain. X-FORCE's schema extension is empty by design; there are no imported outcomes or accepted gain claims.
- Migrate only attributable and still-useful `neb_data_infra` code through a separate reviewable PR; do not absorb its modified/untracked workspace wholesale.
- Refresh scheduler and quota snapshots when Rockfish exposes those tools. Keep current cleanup holds until then.

This update establishes two synced canonical Git checkouts and queryable evidence pointers. It does not claim that storage cleanup, all experiment lineage, or scientific acceptance is complete.
