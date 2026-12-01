# Revision 1 table-cell source inventory R1

This package inventories the **202 `TABLE_CELL` claim rows outside Table S3** from the pinned 639-row R1 claim matrix. It attaches the archived table generator, evidence manifest, input files and declared output identities to each claim coordinate. It does not change any claim status.

## What the SQL can answer

- Which manuscript cell, table row/column, submitted text and source line correspond to a `matrix_id`.
- Which generator and evidence JSON were archived for its table, with their hashes.
- Which source inputs and output hashes the evidence JSON declares, and whether each file is present and still matches its recorded pin in this checkout.
- What source-key rule the table generator documents and which known limitation applies.

The source-key rule is currently at **table level**. The archived generators do not emit a deterministic per-cell source-row crosswalk. Accordingly, the 180 ordinary records use `GENERATOR_INPUT_SET_RULE_ONLY`; they are not presented as exact `claim → source row` links. A later revision must materialize the actual row keys and aggregate memberships from each generator before upgrading that status.

## Preserved gaps

- Claim-inventory row 4, column 6 (the third displayed data row, Scratch-5%), submitted `342±15`, is `SOURCE_PRECISION_GAP`: the evidence JSON records the archived generator output as 341 from per-seed values rounded to 0.1 meV/A, and states that no higher-precision value was found in the repository.
- R4 row labels containing Sb₂Te₃ are label text; their formula digits are not numeric results.
- R10 retains the NPZ input SHA discrepancy described by the generator's evidence record. The referenced NPZ is absent from this checkout, so its binary bytes are not reverified here.
- R11's maximum numeric difference is read from a stored `shap_reproduction_check.json`; rerun CSVs are not stored, so this is not a new reproduction.
- The archived evidence manifests contain 15 input/output pin exceptions in this checkout: 12 generated TeX outputs are absent, one R10 input is absent, and two shared grouped-NEB source paths differ from their archived evidence hash. See Q4b. These are preserved as missing/mismatch states rather than silently accepted.
- The 10 label/text cells remain in the inventory so the 202-row denominator is complete. One cell may contain digits as nonnumeric labeling text.

Every record preserves `claim_lineage_status=PARTIAL`. No run/attempt linkage or scientific acceptance is asserted.

## Query

```sh
sqlite3 -readonly analysis/revision1_evidence_bridge_20261126/revision1_table_cell_source_inventory_r1/revision1_table_cell_source_inventory_r1.sqlite \
  < analysis/revision1_evidence_bridge_20261126/revision1_table_cell_source_inventory_r1/queries.sql
```

Q1 lists cells and pins; Q2 reports counts by table and mapping status; Q3 lists known gaps; Q4 lists generator pins; Q4b shows missing/mismatched source files; Q5 checks the inventory denominator and unchanged status.

## Rebuild and validation

```sh
python3 analysis/revision1_evidence_bridge_20261126/revision1_table_cell_source_inventory_r1/build_inventory.py
python3 analysis/revision1_evidence_bridge_20261126/revision1_table_cell_source_inventory_r1/validate_inventory.py
shasum -a 256 -c analysis/revision1_evidence_bridge_20261126/revision1_table_cell_source_inventory_r1/SHA256SUMS
```

The builder verifies the claim TSV and generator/evidence JSON hashes; source files declared in evidence JSON are compared against their archived hashes. Missing files and mismatched hashes remain queryable exceptions. The manifest records the SQLite file's build-time mode (`0600`); Git does not preserve that Unix permission in a checkout. The SQLite snapshot is an index of provenance metadata, not source payloads or scientific validation.
