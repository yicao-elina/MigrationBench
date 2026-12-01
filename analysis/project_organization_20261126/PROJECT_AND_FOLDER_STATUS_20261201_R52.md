# Evidence coverage audit and target SQL architecture — R52

**Audit date:** 2026-12-01. **Basis:** the current canonical MigrationBench `main` at `d8838142c38f6803367d92530cd964daf93e915c`, X-FORCE `main` at `8920e42694030a54b37a7782795f29bdf6db24d4`, the owner-scoped Rockfish R2 inventory, the submitted Revision 1 snapshot, and captured live Overleaf main. The catalog and query layers were read-only in this audit. Numbers below describe different snapshot dates and grains; keep those source identities separate.

## Current project order and roles

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                  canonical paper/code/schemas/compact evidence/query packs
├── MigrationBench_data_archive/     MB campaigns, raw inputs, checkpoints, trajectories, SQLite snapshots, receipts
├── X-FORCE/                         canonical DUAL-X analysis/code/claims and cross-project pointers
├── X-FORCE_data_archive/            DUAL-X workspaces, models, source DBs and run payloads
├── neb_data_infra/                  source-native NEB data, versioned separately
├── Gen-COMPAS/ and Smoke-Tests/     separate projects
├── campaigns/ under each archive    large outputs grouped by project/campaign/date
└── intercalation / DUAL-X active roots   retain pending live-use/path checks
```

The top-level project layout and three-root file inventory are documented in [R50](PROJECT_AND_FOLDER_STATUS_20261201_R50.md); the path-by-path legacy desktop clone comparison is in [the R50 reconciliation bundle](legacy_workspace_reconciliation_r50/README.md). Keep the code repositories small and canonical. Put raw structures, model weights, large trajectories and runtime DBs in the matching archive; register immutable path/URI, hash, run identity and evidence status in a queryable catalog.

## What current databases actually cover

| Evidence layer | Recorded coverage | Grain and boundary |
|---|---|---|
| MB model/task R4 catalog | 44 models × 16 task definitions; 110 sparse coverage rows touching 32 non-null models × 12 tasks; 229 mixed-grain lineage results; 16 runs | A design/lineage overlay, not a measured 44×16 result matrix. `lineage_results`: 24 CELL rows `CONFLICT/PROVENANCE_PARTIAL`, 127 CELL `PARTIAL/PROVENANCE_PARTIAL`, 45 CELL `PARTIAL/PROVISIONAL`, one PROFILE `MISSING/NOT_ASSESSED`, 29 PROFILE `PARTIAL/PROVENANCE_PARTIAL`, and 3 SUMMARY rows `TRACEABLE/EXCLUDED`. Only 3 result-to-run links vs 906 result-to-artifact links. Preserve conflict/provisional/missing statuses. |
| Manuscript claim bridge R3/R4 | 639 claim/source rows; 30 Figure 4 summary crosswalk rows (29 present, one missing/excluded); 18 ledger deltas; 7 source file/version identities; 47 PR10 file reconciliations | Claim/file lineage index, not claim validation. It does not join numeric cells to evaluation attempts. Overall R4 lexical/artifact lineage counts are 13 traceable, 313 partial, 313 missing. |
| Figure 5 processed table | 120 task/model rows for 15 models × 8 tasks: 40 PRIMARY, 5 DIAGNOSTIC_ONLY, 75 SUPPORTING; 24 rows have no model SHA | A figure-specific processed slice, not the full campaign or full task matrix. |
| Task3 R01 result DB | 171 evaluation attempts/results, 19 checkpoints, 285 input hashes, 342 endpoint hashes, 342 figure-scope links, 513 result-claim links, 855 artifact pointers, 1,590 image profiles | Strong campaign-specific lineage, still one Task3 subset. It does not fill other model/task lanes. |
| MD15 status and attempt audits | 15 model status rows (1 `TARGET_REACHED`, 3 `TARGET_REACHED_PROVISIONAL`, 11 `SCIENTIFIC_FAILURE`); a separate attempt DB has 15 model audits, 20 trajectory segments, 107 artifacts, 38 missing links and 37 scheduler-job candidates | Status/trajectory coverage, not a performance matrix. Scheduler candidates are not exact job joins; preserve failures and provisional labels. |
| Static candidate scoring | 12 exact checkpoint hashes × 639 geometries = 7,668 predictions; only 2 hashes / 1,278 rows are linked into DUAL-X | Predictions at candidate-geometry grain; do not label as model×task evaluation outcomes. |
| NEB summaries | 18 model×path summaries over 6 checkpoint hashes (15 primary, 3 diagnostic) | Summary grain. Fixed-path, IDPP and MIC initializers/protocols must remain distinct. |
| MB cross-element R3 | 3 seeds (123/456/789), 4 shared inputs, 3 final checkpoints, 9 model artifacts, 27 log-reported train/valid/test metrics; SQLite `quick_check=ok`, FK=0 | One broad-roster task subset. This is reusable diagnostic benchmark evidence, not scientific acceptance or a complete matrix. Canonical `*_final_epoch.model` aliases match their earlier manifest hashes; `_run-{seed}.model` outputs are separate artifacts. |
| X-FORCE model/task design registry | 23 models × 18 task definitions = 414 design cells; zero run rows in that registry | Design universe only. Separate X-FORCE v14 result DB has 80 runs (79 complete, 1 partial) plus 8,498 MB source records; neither dataset represents 414 measured cells. |
| X-FORCE↔MB exact bridge | 41 MB model rows, 16 task rows, 110 coverage rows, 115 external model coverage rows, 18 NEB summaries, 6 MD status rows, 0 MB v2 claim crosswalk rows | Snapshot/pin-specific. The 41-row bridge predates R4's 44-model catalog; reconcile by exact source commit and model/checkpoint SHA, not row counts alone. |

The MB matrix, Figure 5, MD15, Task3, NEB and DUAL-X databases are complementary evidence layers. Do not combine their counts or fill blank cells by copying summary metrics. Some are separate versions of the same design/campaign and require immutable source commit/DB SHA pointers.

## Manuscript and Overleaf trace status

The submitted Revision 1 source is pinned to commit `f924ca6c` (submitted baseline `334260c`); captured live Overleaf main is `de5adab0`. The captured live tree has 115 files vs 3,303 submitted-prefix paths: 114 blobs match, and one auxiliary `figures/main/fig5_NEB_main_figure (2).pdf` differs. The main TeX, SI and response are unchanged across these snapshots. The included Figure 5 is `fig5_NEB_main_figure_new.pdf` and is the same blob in both versions; the auxiliary PDF difference does not change the included “Forward peak” label.

The 639-row claim inventory is mixed-grain: 338 prose segments (0 traceable, 32 partial, 306 missing), 30 figure-panel/file-group rows (13 traceable, 16 partial, 1 missing), 22 table-object rows (all partial), 227 numeric table-cell rows (all partial), and 22 reviewer questions (16 partial, 6 missing). Figure 1/4/6 and all five SI figures remain partial; the Graphical Abstract is missing as a source artifact and appears only in the submitted PDF. The Figure 5 bridge has 120 rows, of which 24 lack model SHA; the Figure 4 bridge remains summary-grain. These counts are lineage-index status, not scientific validity.

Existing source audits: [R49](PROJECT_AND_FOLDER_STATUS_20261201_R49.md), [R50 manuscript hierarchy](PROJECT_AND_FOLDER_STATUS_20261201_R50.md), `analysis/revision1_evidence_bridge_20261126/MATRIX_SCOPE_AUDIT.md`, `analysis/revision1_evidence_bridge_20261126/claim_matrix_r3/MANUSCRIPT_SOURCE_AUTHORITY_AUDIT_R3.md`, and `analysis/revision1_evidence_bridge_20261126/claim_matrix_r4_overleaf_live/README.md`.

## Active-learning signal evidence

The current diagnostic signals support investigation and QC within bounded audited sets. They do not establish future failure prediction or active-learning benefit.

- `instability_threshold` was observed across three audited from-scratch MD seeds (123/234/345). Broader calibration, false-positive checks and links to later retraining outcomes are absent.
- Reviewed QE force residuals of 0.38–3.2 eV/Å exceed the stated 0.03 eV/Å gate; some producer/input lineage is partial. This detects the reviewed residuals but does not show prospective failure prediction.
- Fixed-path, IDPP and MIC NEB outcomes have distinct protocol/initializer results; do not pool them into a single failure rate.
- Lmax=1 retry diagnostics have 10/30 missing retries and 90 pending leakage checks, so stable rates are not established.
- DUAL-X Grad-CAM, invariance, surrogate, AIMD and QE-repair workspaces provide diagnostic/repair evidence, but some AIMD/QE results remain provisional and captured scheduler states are dated.
- The seven-row MB failure register has SQLite integrity checks clean, but every row is `AUDIT_SUMMARY_NOT_FAILURE_EVENT` and each benefit status is `NOT_ESTABLISHED_IN_AUDIT`.

There is no joined record for `diagnostic event → acquisition proposal/decision → selected and labelled structures → retrained checkpoint → matched held-out evaluation`. DUAL-X workspaces `ws1`–`ws8` are not registered in v14. No validated active-learning gain or causal contribution to a later round is currently evidenced.

## Target SQL architecture and acceptance gates

Keep source-native DBs intact and add an additive federated catalog/sidecar layer. Do not force every database into one large attachment graph; the existing federated SQLite has reached its attachment ceiling. Each catalog row should identify `source_repo`, immutable `source_commit`, source DB path/URI and SHA-256, table/grain, campaign/run scope, units and status vocabulary.

1. **Design registry:** canonical `model_id`, exact checkpoint SHA, model lineage, `task_id`, exact protocol/evaluation definition, system/input split hashes, seed semantics and intended design status.
2. **Attempt/result facts:** unique evaluation-attempt ID, Slurm job/array task, start/stop, run manifest and exact input/model/code/environment links; one row per actual metric at its declared grain, preserving failures, non-convergence, missing attempts and provisional acceptance.
3. **Artifact lineage:** raw/derived/log/trajectory/figure-source/output hashes, parser/render script version, Rockfish archive URI/path, creation/modification and status. A path without a hash remains partial.
4. **Publication bridge:** versioned manuscript source/release ID, exact claim ID, figure/table object, panel/cell ID, processed data row/hash, render command and output hash. No claim or plotted cell should join through a filename or folder name alone.
5. **DUAL-X decision loop:** diagnostic event ID and detector/threshold version; proposed acquisition and explicit decision/rationale; selected structure IDs; label/source QC; retraining data/checkpoint/code hashes; paired leakage-controlled baseline vs new-checkpoint held-out outcome with uncertainty.

A measured matrix view must report separately: design cells, attempted runs, finite results, scientifically accepted results, failures, excluded/provisional outputs, and cells lacking evidence. Acceptance requires exact checkpoint SHA + task/protocol + attempt ID + input/output/log hashes + processing version + claim/panel/cell link. It must never turn `COMPLETED`, a finite file, a plotted artifact, or a design row into a scientifically accepted measurement.

## Decision boundary

The current evidence infrastructure and code/data folder order are materially cleaner: only the two canonical main repos remain on GitHub and Scratch16; large completed cross-element trees are centralized under the MB archive with old paths preserved as relative symlinks; R3 sidecar and X-FORCE pointer are linked and integrity-checked. **The full SOTA evidence DB and complete manuscript claim matrix are not complete.** Next work is to build the exact attempt-level joins above and selectively migrate only supported source/ledger assets from the dirty desktop clone. Raw trajectories, model weights and unresolved scientific artifacts remain on Rockfish until their lineage, live use and retention policy are clear.
