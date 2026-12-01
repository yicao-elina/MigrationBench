# Overleaf included-asset bridge R1

This additive, read-only package resolves manuscript `\\includegraphics` edges for the submitted Revision 1 Git tree and the live Overleaf `main` tree captured on 2026-12-01. It answers which PDF files the main text and SI actually include, separately from similarly named files that exist in both trees. It does not edit the manuscript, change a scientific result, or infer scientific acceptance.

## Finding

The sole changed shared PDF path in the tree comparison, `revision1/figures/main/fig5_NEB_main_figure (2).pdf`, is **not included** by either the main text or SI. The included Fig. 5 path in both TeX files is `revision1/figures/main/fig5_NEB_main_figure_new.pdf`; it has the same Git blob `f961557a1265d54f41b3d6321f5e9a627ad5f9db` and SHA-256 `ab123ea605e9974a290d0ccb9d552b4a3125a175f57745ddcbe8282891796fb1` in the submitted and Overleaf trees. The two manuscripts also have identical TeX blobs.

A separate content review found a real unresolved figure/caption/status conflict in the included Fig. 5: the rendered panels c–e label the y-axis “Activation Energy (eV)” while the manuscript describes forward peaks; the caption calls all 120 evaluations “validated,” while the pinned render audit classifies 75 as `FINITE_DIAGNOSTIC`, 40 as `CONVERGED`, and 5 as `NONCONVERGED`. The figure bridge records this as `AUTHOR_REVIEW_REQUIRED` and `NOT_ASSESSED`; it does not choose the intended scientific quantity or rewrite the paper.

## Contents and queries

- `overleaf_included_asset_audit_r1.sqlite`: exact source commits, manuscript file identities, 22 include edges (main/SI × two source versions), the changed non-included PDF, and Fig. 5 review findings.
- `queries.sql`: QIA01–QIA04 for source identity, include-edge equality, non-included drift and the Fig. 5 caption/label/status conflict.
- `build_audit.py`: deterministic builder using only Python standard library plus Git and Poppler `pdftotext`; requires a clone that contains the two pinned source commits.
- `snapshot_manifest.json`, `SHA256SUMS`: input/output identities, row counts and SQLite integrity.

Rebuild from a local clone containing both source commits:

```sh
python3 analysis/revision1_evidence_bridge_20261126/overleaf_included_asset_audit_r1/build_audit.py \
  --source-repo /path/to/clone-with-submitted-and-overleaf-commits \
  --current-repo /path/to/current-MigrationBench-checkout \
  --output-dir /path/to/fresh-output
```

The live Overleaf capture itself remains read-only and is pinned at commit `de5adab0f53f0161878d12eb87a7b58b9196a8d4`. The comparison indexes Git blob identities; the include bridge additionally SHA-256 hashes each referenced TeX/PDF blob. The R4 comparison index's changed file was checked against the source commit blobs. The current `fig5_render_audit.json` is pinned separately as the status-count source.

## Boundary

The included-asset match proves which PDF each source tree compiles from the referenced path; it does not prove that the PDF's labels, caption, numeric interpretation or physical observable are correct. The discrepancy requires author intent and a separate scientific/render audit before publication wording is changed.
