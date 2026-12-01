# Current Scratch16 repository map and NEB evidence bridge status — R45

**Captured:** 2026-12-01 07:53 UTC. **Scope:** only `/scratch16/pclancy3/yi` plus the already captured exact-owner `/data/pclancy3/yi` and `/scratch4/pclancy3/yi` metadata snapshots. This is a live Git/metadata follow-up to R42/R44, not a new recursive scan of all experiment payloads. No campaign payload was moved or deleted.

## Project hierarchy and repository identity

The Scratch16 root has many dated calculation directories and 330 immediate children in the prior R4 metadata capture. Those directories are campaign workspaces, not Git branches. The current depth-2 Git check found five repositories:

| Scratch16 path | Role | Current checkout | Remote/working-tree finding | Treatment |
|---|---|---|---|---|
| `/scratch16/pclancy3/yi/MigrationBench` | Canonical MigrationBench paper, code, schemas, and compact evidence | `main`, `dc6c10a190837cfc40fab59a51f9afcb7ec59226` | Clean; equals GitHub `main`; GitHub has only `main`, zero open PRs | Canonical MB repo |
| `/scratch16/pclancy3/yi/X-FORCE` | Canonical DUAL-X / X-FORCE code and reproducibility | `main`, `4226a58d05200ec281dd1c05a0338f847238da88` | Clean; equals GitHub `main`; GitHub has only `main`, zero open PRs | Canonical DUAL-X repo |
| `/scratch16/pclancy3/yi/Gen-COMPAS` | Independent polymer/COMPAS project | `main`, `06677030464fbd51889b9b1ac1bf205ba721708f` | Separate upstream; six untracked workflow/output items; remote also has `dev`, `dev-revision`, `mini`, and `riteweight` | Preserve and map under its own project; do not merge into MB/X-FORCE |
| `/scratch16/pclancy3/yi/Smoke-Tests` | Independent MLIP smoke/benchmark project | `yicao`, `904667f6a0ed1cdaaf05f5442217ebd009e86755` | Separate upstream; clean checkout tracks `origin/yicao`; `origin/main` is a different head and other project branches remain | Preserve as a separate project; do not merge its branches into MB/X-FORCE |
| `/scratch16/pclancy3/yi/neb_data_infra` | Legacy Cr–Sb₂Te₃ QE NEB database and tooling, relevant to MB evidence | `master`, `2c3e46adf17e3c17b0e7695dfbfb330809635827` | No remote; README describes 48 QE calculations, none fully converged; working tree has modified database/README/notebooks and untracked reconstructed inputs, pseudopotentials, and figures | Treat as a source dataset; compare committed and working database/schema and link by immutable snapshot. No blind merge or cleanup. |

The first two paths are the only canonical checkouts for the user's MigrationBench and DUAL-X projects. The other project roots are separate; do not apply MB/X-FORCE branch cleanup to them. `neb_data_infra` is a direct MB NEB source and needs its database variants represented separately. Its committed `neb_database.json` base, the current modified `neb_database.json`, the untracked `neb_database_updated.json`, and its README disagree: README declares 48 calculations (9 D3 + 19 no-corr + 14 2-layer + 6 dislocation), while each current JSON has 45 rows and the alternate declares a 46-source sum. The modified tracked JSON has 43 `is_converged=false`, 2 null, 30 `INCOMPLETE`, 8 `MAX_STEPS`, and 5 `SCF_FAILED` (all five retain SCF warnings); nine rows lack a final forward barrier, six have empty `dft_params`, six input triplets are incomplete, and two rows lack protocol fields. The untracked alternate says zero reconstructions while the modified tracked database marks five. Do not choose either file as a canonical 48-row result set or overwrite one from the other.

The two canonical code roots remain separate from their adjacent payload archives:

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                  code, manuscript records, SQL schemas/queries, compact evidence
├── MigrationBench_data_archive/     immutable runs, models, trajectories, SQL snapshots, receipts
├── X-FORCE/                         DUAL-X code, methods, result interfaces, reproducibility
├── X-FORCE_data_archive/            DUAL-X runs, weights, SQLite snapshots, receipts
├── neb_data_infra/                  independent but MB-relevant legacy QE NEB source
├── Gen-COMPAS/                      independent polymer/COMPAS project
├── Smoke-Tests/                     independent smoke-test project
└── dated campaign directories/      run outputs; map to exact repo/code/model IDs by manifests
```

GitHub and Scratch16 status are backed by PR #74/R19 and X-FORCE PR #25/R11 receipts. Rockfish has no Git executable in a plain login shell; both repositories were advanced with verified incremental bundles and fast-forward only.

## Folder-level view and retained payload boundaries

Use [R44](PROJECT_AND_FOLDER_STATUS_20261201_R44.md) for the exact-owner `/data` and `/scratch4` nested rollups and desktop campaign map, and [R42](PROJECT_AND_FOLDER_STATUS_20261201_R42.md) for the three-root SQL layers, paper source comparison, and cleanup receipts. The R4 exact-owner snapshot contains 673,601 files under `/data/pclancy3/yi` and 2,875 under `/scratch4/pclancy3/yi`; it had no traversal errors and is metadata-only. `/data/flare-data/1-Cr-Sb2Te3` accounts for about 186.34 GB logical, with NEB/PWrelax/fine-tuning/AIMD/MD separated by project folders; no broad relocation is justified by names or size alone.

The Scratch16 R4 loose-root index has 104 files / 36,844,706 bytes: six mapped, 50 partial, five previously unmapped, and 43 conservative active-use holds. A content spot-check classified the five former unmapped entries without moving them: `qe_222.in` is a 160-atom Pb/Cs/Br QE input with `None` pseudopotential placeholders and no confirmed project/run link; `=0.4.0` and `=3.1.0` are unclassified installer/version output files; `.Rhistory` and `.RData` are R session state. Preserve all five until the input origin or retention owner is clear. The R4 SQLite remains the immutable metadata snapshot; these notes are a later classification, not a retroactive mutation of R4.

## Task3 R01 fixed/self/MIC evidence reconciliation

The local historical campaign folder
`analysis/task3_endpoint_only_neb/neb_fixed_vs_self_matrix_20261019`
and Scratch16
`/scratch16/pclancy3/yi/neb_fixed_vs_self_matrix_20261019`
are divergent evidence trees, not duplicate copies. Local has 2,199 files / 4,826,128,765 bytes; Scratch16 has 2,681 / 6,003,473,491 bytes. Only 236 relative paths overlap (234 same-size; two JSON manifests differ in absolute local/Rockfish path fields). There are 1,963 local-only and 2,445 Rockfish-only paths. Do not merge directories, infer equality from names, or remove either tree.

The R01 campaign/release/smoke manifests and release-specific `DATA_INDEX_r01.tsv` have matching local/Rockfish SHA-256. The separate 28-row legacy `DATA_INDEX.tsv` exists only in the local folder and must not be confused with the R01 index or treated as Rockfish evidence. The release QA report records 57 fixed, 57 IDPP, and 57 MIC-linear records; 171 derived rows and profiles; no missing release artifacts; and explicit failed/nonconverged outcomes. R01 status remains `PROVISIONAL_REVIEW_WITH_EXPLICIT_FAILURES_AND_DFT_REFERENCE_WARNING`. The DFT reference is `COMPLETED_BUT_SCF_WARNING`, so passing release QA does not turn the proxy barriers into DFT-validated barriers.

The current asset registry already points to this campaign and records fixed `57/57 FINITE_DIAGNOSTIC` and self-relaxed `57/57 CONVERGED_PROXY`. MIC remains `NEEDS_AUDIT` / `PROVENANCE_PARTIAL` because its grouped-overlap/A2 audit is incomplete. The chart's source pointer is a stale curated status note, and `chart_provenance.output_sha256` is NULL with an empty input-hash object. The figure artifacts themselves are now hash-verified against the release files: PNG `339137e1ed6a7473efe40f9421b9b539eb7d8c6b7cba2d56805ed1f3b6439a69`, PDF `82442514eda59b87cb5e049f918691d7c593d32085cc95455e02494e0a58a1bf`, SVG `2f39e3a3f3fe2aaac7e728d6845d419c7bd52a4907c9fda03e05076e0060c3e0`. The Figure A1 manifest identifies the result matrix and image profiles by SHA-256; the outputs stay provisional pending the DFT reference gate.

A second, separate NEB source contains a verified row-level bridge: the five `neb_data_infra` records `2layer/2D_421_neb_1..5` each point to three small QE files (`neb.out`, `.dat`, `.xyz`) that are byte-identical to the 15 tracked MB Revision 1 files under `data/raw_compact/revision1/81_atom_2D_421_Diffusion_traj/neb_1..5/`; all 15 hashes already appear in `registry/artifacts.sha256`. This supports exact source-to-artifact identity for those 15 files, not validation of the 45-row database or its convergence claims. The current collaborator NEB SQLite belongs to another source owner and is not a destination for this dataset. Record these five source rows in a separate versioned sidecar with both JSON variants and status differences retained.

The canonical Git tree currently carries only two Task3 runner scripts, not this compact evidence package or the 171 result rows. Manuscript claim row `MBR1-MAIN-S0064` points to the R01 fixed/self evidence but remains `PARTIAL`; adjacent S0063/S0065 remain `MISSING`. The safe next step is a compact, portable, additive SQL bridge keyed to the R01 release manifest, preserving separate fixed/self/MIC rows, job IDs, model/input hashes, status, figure/claim references, and exact Scratch16 paths. Keep raw runs and trajectories in the archive; do not import the 5+ GB tree or overwrite aggregate coverage records.

## SQL federation and completion boundary

MigrationBench currently exposes separate source-pinned read-only databases through `analysis/revision1_evidence_bridge_20261126/query_federated.py`. The 11-source federation preserves distinct grains and hash pins. R4 includes 44 model identities, 16 tasks, 110 sparse coverage rows, 229 mixed-grain summaries, and 16 run rows; Figure 5 remains a submitted 15×8 slice, and the claim inventory remains 639 rows (313 MISSING, 313 PARTIAL, 13 TRACEABLE). DUAL-X remains its own 23×18 design with 80 recorded runs. Hash identity does not establish attempt provenance or active-learning benefit.

The next database layer must expose one row per source-native evaluation attempt and explicit links to checkpoint, protocol/task, input, output/log/profile artifacts, processing version, figure/table cell, manuscript claim, and acceptance/failure state. Preserve unknown IDs as NULL plus a reason and preserve failure, diagnostic, provisional, and not-run rows. Do not call the full model-by-task matrix complete until the matrix-wide completion gate in `MATRIX_SCOPE_AUDIT.md` is met.

## Decisions and work remaining

No new science payload was deleted or moved. Previously authorized WFC/mixing and stale transfer-file cleanup receipts remain intact. Keep owner decisions grouped in R42/R44: 2,997 unhashed intermediate MACE checkpoints (~889.5 GB), eight intercalation WFC restarts (~38.9 GB), three grouped-A2 source paths (~1.78 GB), Figure 5 Overleaf “Barrier” versus submitted “Forward peak”, and the old dirty desktop copy / detached PR #49 checkout. The dirty `neb_data_infra` source also needs the committed-versus-working database/schema audit before any import.

Independent work can proceed without these decisions: build the additive Task3 bridge; preserve all `neb_data_infra` database variants in a separate SQL source snapshot and exact-match sidecar; and continue mapping the remaining direct-root holds to exact run/job receipts. The `/data` and `/scratch4` scans remained restricted to the user's exact personal roots.
