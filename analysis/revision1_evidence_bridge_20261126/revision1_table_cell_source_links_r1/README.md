# Revision 1 table-cell source links R1

This additive SQLite sidecar classifies all **202 non-S3 `TABLE_CELL` claims** in the pinned Revision 1 claim matrix and materializes source-file row references or aggregate query keys where evidence permits. It preserves the claim inventory's evidence status `PARTIAL` for every row. Science remains `NOT_ASSESSED`; run/attempt linkage remains `NOT_LINKED`.

## Exact denominator

| Mapping class | Cells | Meaning |
|---|---:|---|
| Resolved keyed rows, aggregate sets, or pinned stored-check records | 152 | Exact source paths and keys/membership are materialized. Four R11 maximum-difference claims resolve to stored check JSON fields; they are not new reproductions. |
| Blocked or check-only | 17 | 11 R3 aggregate sets are blocked by a source hash mismatch; five R10 cells lack the pinned feature NPZ and retain JSON check-only references; one R2 Scratch-5% force RMSE has a source precision gap. |
| Label/text | 33 | Header, row labels, formula text, or table text preserved as claim coordinates without numerical source joins. |

The 11 R3 cell coordinates have exact intended key rules (`path_registry.name → audit_id`, then `grouped_neb_barrier_summary.pathway + model_id prefix`, aggregating three seeds), but **no source rows are linked** because the current grouped-NEB CSV SHA differs from its archived evidence pin. S2 uses the matching grouped-seed CSV as the primary source for its four G1 values; the changed NEB CSV appears only as a failed secondary cross-check.

## Preserved limitations

- R2 Scratch-5% test force RMSE, claim-table row 4/column 6 (third displayed data row), is `342±15`; the archived per-seed values are rounded to 0.1 meV/A and the generator evidence records 341. The sidecar links the exact seed rows but marks the cell `SOURCE_PRECISION_GAP`; it does not substitute 341.
- R4 formula digits in `Sb$_2$Te$_3$` are labels, not numeric results.
- R10's pinned `fig6_current_input.npz` is missing. The pinned `current_analysis_audit.json` is kept as a check-only source, with the known input hash boundary preserved.
- R11's four `max_abs_numeric_difference` fields link to exact `shap_reproduction_check.json` records and remain stored checks; rerun CSVs are not stored.
- Thirteen source paths are absent from this checkout: twelve generated TeX outputs plus the R10 NPZ. Two occurrences of `grouped_neb_barrier_summary.csv` differ from the archived SHA `2961a604…` (observed `b6bc4105…`). Full expected/observed hashes and byte sizes are in `source_pin` and `snapshot_manifest.json`.
- No join uses submitted result values. Exact source row references contain source line numbers and selected natural-key fields only; result payload values are not copied into the sidecar.

## Queries

```sh
sqlite3 -readonly analysis/revision1_evidence_bridge_20261126/revision1_table_cell_source_links_r1/revision1_table_cell_source_links_r1.sqlite \
  < analysis/revision1_evidence_bridge_20261126/revision1_table_cell_source_links_r1/queries.sql
```

Q1 lists claim cells, references, and SHA pins; Q1b lists exact row numbers and natural keys; Q2 confirms the 152/17/33 denominator; Q3 lists blocked cells and reasons; Q3b exposes the four R11 stored checks; Q4 lists all 73 input/generator/output pins; Q5 confirms unchanged evidence/science/attempt statuses; Q6 lists generator and evidence-manifest pins.

## Rebuild and validate

```sh
python3 analysis/revision1_evidence_bridge_20261126/revision1_table_cell_source_links_r1/build_links.py
python3 analysis/revision1_evidence_bridge_20261126/revision1_table_cell_source_links_r1/validate_links.py
shasum -a 256 -c analysis/revision1_evidence_bridge_20261126/revision1_table_cell_source_links_r1/SHA256SUMS
```

The builder reads the claim inventory and its prior source-pin ledger, rechecks all existing source bytes, records 152 key/aggregate memberships, and keeps mismatched/missing source states explicit. This package is an evidence index, not scientific acceptance or a run/attempt registry.
