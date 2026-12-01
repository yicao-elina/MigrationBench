# Revision 1 SQL bridge and manuscript-source correction — R49

**Captured:** 2026-12-01 UTC. **Scope:** the submitted Revision 1 manuscript/evidence files and the already authorized Rockfish personal project root. This addendum corrects the Figure 5 scope in R47 and adds an immutable SQL snapshot for claim-to-artifact indexing and included Figure 5 observations. It does not alter manuscript wording or scientific conclusions.

## Verified repository pins at capture

| Project | GitHub `main` | Scratch16 canonical checkout | State |
|---|---|---|---|
| MigrationBench | `6584a8331638593b3e72e9775224b95c47a29569` / tree `d8ed944d01c27304edd0196dbbe747cd9ecb0c75` | `/scratch16/pclancy3/yi/MigrationBench` at the same commit | clean `main` |
| X-FORCE / DUAL-X | `e0a5215e3dcd1dbdbf495e3c947fb5b12c3ffab2` / tree `d6788a2cd875c840da4de7205419281dc0d6320b` | `/scratch16/pclancy3/yi/X-FORCE` at the same commit | clean `main` |

X-FORCE PR #27 refreshed the current MigrationBench pin to PR #80's merged main; its `guardrails` check passed. The Scratch16 fast-forward bundle is under `/scratch16/pclancy3/yi/X-FORCE_data_archive/storage_audits/canonical_mainline_sync_20261201_r6/`, with SHA-256 `b4e1f9b6b800f1bf0fee752682244e9c7243464a9911f88844db38c0484e97d6`. The previous R5 sync bundle remains preserved.

## Figure 5 source correction

R47 described an Overleaf “Figure 5” label and warning difference as if it affected the manuscript's included figure and left the metric label undecided. The source comparison identifies the changed file more narrowly:

- `paper/revision1/sn-article-final.tex:118` includes `revision1/figures/main/fig5_NEB_main_figure_new.pdf`.
- That included PDF is **IDENTICAL** in submitted and live Overleaf trees (Git blob `f961557a1265d54f41b3d6321f5e9a627ad5f9db`, 2,235,048 bytes).
- The changed file is `figures/main/fig5_NEB_main_figure (2).pdf`, an auxiliary renderer/script page not included by the main TeX. Its submitted and live Git blobs are `63d9c8c3e0b412e5724498f7a20c1eff557d63d6` and `095bb5daec7ef11c2846c150842cf39ae552d0be`. This is where the y-axis/title changes from “Forward peak” to “Barrier” and the SCF-warning footer disappears.
- The SI defines the quantity as \(B_M^\rightarrow=\max_i[E_M(X_i)-E_M(X_0)]\). Thus **“forward peak” is the supported name for the included Figure 5 metric**; the auxiliary PDF does not create an author decision about the manuscript label.

The corrected Figure 5 evidence bundle pins `fig5_corrected_input.tsv` (120 rows; SHA-256 `ee9d43cbb4f6141fb50730a073b25d0a71f6963379ab54614ebe4b17a5019ead`) and its correction audit. It retains 75 `FINITE_DIAGNOSTIC`, 40 `CONVERGED`, and 5 `NONCONVERGED` rows. The audit links the 0 → 2.3507668938545976 eV correction to `SCRATCH600K-20261101-S-007` and the second nonconverged status to `SCRATCH600K-20261101-S-002`, with exact model SHA-256s. The renderer evidence reports its 120-row input checks as `PASS`; it does not independently pixel-verify the final Canva composition. Reference SCF warnings remain recorded.

This corrects R47's specific “which Figure 5 label?” decision. A separate paper-level issue remains: some manuscript prose describes DFT NEB references as “fully converged,” while related diagnostics retain SCF warnings and failed/nonconverged entries. R49 does not resolve that scientific wording discrepancy.

## Queryable manuscript and figure evidence

`analysis/revision1_claim_evidence_sql_r1/` adds a read-only SQLite snapshot, schema, QCE01–QCE12, rebuild/validation scripts, and a hash manifest. It imports the deterministic 639-row submitted-source claim matrix and all 120 corrected Figure 5 task observations. Queries `QCE09`–`QCE12` distinguish the included versus auxiliary Figure 5 files, list task-level observations/statuses, and join the two exact source-record corrections. The capture records submitted release `f924ca6c11236c4b75469e290a0abff884c56c02` and live Overleaf `de5adab0f53f0161878d12eb87a7b58b9196a8d4`; 114 shared paths are identical, one auxiliary PDF differs, and 3,188 submitted paths are absent from the live tree.

The SQL snapshot passed `quick_check=ok`, foreign-key check 0, and `user_version=1`; it contains 639 claim rows, 120 Figure 5 observations and two source-record correction rows. The matrix classifications remain 13 `TRACEABLE`, 313 `PARTIAL`, and 313 `MISSING`; this is artifact-lineage indexing, not scientific acceptance. It does not replace the central result catalog, turn DUAL-X's 414 designed cells into measured results, or fill missing attempt-level trajectory/QE evidence.

## Next evidence layer

The next additive integration should preserve separate data grains while joining exact model/checkpoint SHA to task/protocol, attempt, result artifact, figure/table cell and manuscript version where those exact links exist. Keep planned design cells, sparse coverage rows, measured observations, failures and manuscript assertions separate. Existing X-FORCE v4 remains a 3-split archive pointer index, not an import of all MigrationBench results. The cross-project reuse coverage and incomplete full model matrix are detailed in [R48](PROJECT_AND_FOLDER_STATUS_20261201_R48.md); no active-learning benefit is inferred from model overlap alone.
