# Live Overleaf source capture — Revision 1 (R4)

This additive metadata capture pins the live Overleaf `main` tree observed on 2026-12-01. It is separate from the submitted Revision 1 release and the closed PR #10 candidate. The capture indexes Git paths, modes, blob object IDs and sizes only; it does not modify/export Overleaf files or infer scientific validity.

## Captured sources

| Source | Commit | Tree prefix | Files |
|---|---|---|---:|
| Submitted Revision 1 source | `f924ca6c11236c4b75469e290a0abff884c56c02` | `paper/revision1/` | 3,303 |
| Live Overleaf `main` | `de5adab0f53f0161878d12eb87a7b58b9196a8d4` | `revision1/` | 115 |

Overleaf `main` was fetched read-only from the configured Overleaf remote. The same commit is the remote `HEAD`/`main` tip. The Overleaf remote URL is intentionally not copied into the GitHub repository.

## Exact tree comparison

| Comparison | Paths | Submitted bytes | Overleaf bytes |
|---|---:|---:|---:|
| Same Git blob | 114 | 26,447,681 | 26,447,681 |
| Same path, changed Git blob | 1 | 73,505 | 72,269 |
| Submitted-only paths | 3,188 | 142,568,078 | 0 |
| Overleaf-only paths | 0 | 0 | 0 |

The main manuscript, SI, and response to reviewers are blob-identical across the two path prefixes. The only changed shared path is `figures/main/fig5_NEB_main_figure (2).pdf`: submitted Git blob `63d9c8c3e0b412e5724498f7a20c1eff557d63d6` (73,505 bytes; SHA-256 `c6ed8c1818ee713a4b6e4fa2f46e750fa62d53c9fe9d5585e62796c7ac58a330`); Overleaf Git blob `095bb5daec7ef11c2846c150842cf39ae552d0be` (72,269 bytes; SHA-256 `0de6e32ede6a7ef47d5bba4a653fb26720d112198925f309552fba1bbc8a51fa`). Text extraction identifies title/panel wording changes from “Forward peaks and reference discrepancies” to “Predicted energy and barrier error”; the plotted vertical quantity label changes from “Forward peak (eV)” to “Barrier (eV)”, and the Overleaf footer no longer states that reference profiles retain SCF warnings. This is a changed shared PDF, but the later include-edge audit (QIA01–QIA04) shows that neither the main text nor SI references this `(2).pdf` path. Both source trees include `fig5_NEB_main_figure_new.pdf` instead, with the same Git blob and SHA-256. Therefore this tree difference does not change the PDF compiled at the main-text/SI Fig. 5 include path. The included asset still has an unresolved mismatch: its panels label activation energy while the matching TeX caption describes forward peaks and calls all 120 evaluations validated; the source audit counts 75 finite diagnostics, 40 converged, and 5 nonconverged. That separate conflict remains for author review; no redraw or manuscript edit is made here.

The 3,188 submitted-only paths include the submitted evidence index, source ledger, compact data tables, figure assets, scripts and other archived release content. Their absence from the live Overleaf tree is a repository-layout/completeness difference, not evidence that Overleaf changed those results or that files should be deleted. The submitted release remains a pinned historical snapshot.

## SQL interface and reproduction

- `overleaf_revision1_comparison.sqlite` is the compact queryable comparison index.
- `OVERLEAF_REVISION1_FILE_COMPARISON.tsv` preserves one row for each of the 3,303 union paths.
- `schema.sql` and `queries.sql` define tables and read-only queries QOL01–QOL05.
- `CAPTURE_MANIFEST.json` records source identities, counts, SQLite integrity and artifact SHA-256 values.
- `capture_overleaf_comparison.py` rebuilds the index from a local clone containing both commits; it refuses to overwrite existing outputs.

Run from a MigrationBench checkout after fetching the Overleaf commit:

```sh
python3 analysis/revision1_evidence_bridge_20261126/claim_matrix_r4_overleaf_live/capture_overleaf_comparison.py \
  --repo /path/to/migrationbench-paper-repro \
  --submitted-ref release/revision1-submitted-20261110 \
  --overleaf-ref de5adab0f53f0161878d12eb87a7b58b9196a8d4 \
  --output-dir /path/to/output
```

Git blob IDs provide exact file identity for this comparison; the capture deliberately does not read and SHA-256 every source file. The SHA-256s in the capture manifest protect the generated TSV, SQLite index, schema and query file.

## Interpretation boundary

This comparison identifies which source tree and figure version were observed. It does not decide which figure the author intends to publish, prove the NEB data or plotted values, or update the submitted manuscript. The changed Fig. 5 PDF must be reconciled against its source table, render command and scientific status before either version is treated as publication-ready.
