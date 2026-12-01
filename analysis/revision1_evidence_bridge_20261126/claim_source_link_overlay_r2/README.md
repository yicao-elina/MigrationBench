# Claim-to-source link overlay R2

This additive overlay normalizes only evidence relationships already explicit in the pinned claim inventory and Fig. 4/R05 crosswalk:

- 13 `TRACEABLE` panel-registry rows from the submitted Revision 1 claim matrix. A row may represent a panel range such as Fig. 2 a–d; it is not necessarily an atomic panel;
- 30 Fig. 4 panel × group summary slots, including 29 present profile rows and one `MISSING_OR_EXCLUDED` slot;
- 145 provenance links to the existing claim-matrix row, R4 summary row, R05 coverage/profile row, or hashed figure asset.

The overlay is **not** a full manuscript evidence graph. A `TRACEABLE` panel row means the old inventory contains an explicit registry pointer; it does not mean raw data rows, every model/run/attempt, scientific acceptance, or all rendered marks are independently linked here. Fig. 4 links remain group-summary grain. The missing R05 profile row remains missing and is not interpreted as zero attempts. Every new `publication_object.scientific_acceptance` is `NOT_ASSESSED`.

The source-side R2 and R4 databases remain read-only. This overlay does not copy them, merge source-native result rows, map DUAL-X claims, or infer task equivalence from checkpoint SHA. The broader 639-row source matrix retains its existing 313 `MISSING`, 313 `PARTIAL`, and 13 `TRACEABLE` statuses. Table cells and prose assertions remain untouched until keyed evidence rows and processing/acceptance links are available.

## Build the immutable overlay

Run from the repository root with the pinned external databases mounted or reachable:

```sh
python3 analysis/revision1_evidence_bridge_20261126/claim_source_link_overlay_r2/import_panel_source_links.py \
  --r2-db /scratch16/pclancy3/yi/MigrationBench_data_archive/revision1_claim_matrix_snapshots/20261126_r2/claim_matrix_r2.sqlite \
  --claim-matrix-tsv analysis/manuscript_claim_evidence_matrix_revision1_20261125/MIGRATIONBENCH_R1_CLAIM_EVIDENCE_MATRIX_20261125.tsv \
  --r4-db /scratch16/pclancy3/yi/MigrationBench_data_archive/revision1_lineage_overlays/20261125_r4/migrationbench_r1_lineage_overlay_20261125_r4.sqlite \
  --r05-coverage paper/revision1/data_processed/current_release/cr_three_path_coverage_audit_R05.tsv \
  --r05-profile paper/revision1/data_processed/current_release/cr_three_path_plotted_profiles_R05.tsv \
  --r05-manifest paper/revision1/data_processed/current_release/cr_three_path_fixed_vs_self_2x3_R05.manifest.json \
  --fig4-pdf paper/revision1/figures/main/fig4_NEB_new.pdf \
  --output /scratch16/pclancy3/yi/MigrationBench_data_archive/revision1_claim_matrix_snapshots/20261201_r4/panel_source_links_r2.sqlite
```

The importer verifies all seven immutable source pins, R2 SQLite integrity, the 13/30 source row counts, R05 coverage/profile source line keys, output integrity and foreign keys. It exclusively creates the output with mode `0600` and refuses to overwrite an existing path. A failed build may leave an incomplete file; rebuild to a new path after inspecting and removing only that known failed output. It emits only explicit source-row pointers; it never imports the results themselves.

## Queries

`queries.sql` contains:

- `QCE10`: normalized panel-registry rows and group-summary objects with original status fields.
- `QCE11`: all evidence links; filter on `object_id` to inspect one registry row or summary object.
- `QCE12`: object mapping coverage, explicitly not scientific pass rate.
- `QCE13`: the complete Fig. 4 30-slot grid and its R4/R05 pointers.
- `QCE14`: pinned source manifests and scope.

The canonical X-FORCE query pack still reports `NO_REVIEWED_CROSSWALK_YET` for MigrationBench↔DUAL-X claim links. Exact checkpoint identity remains available for diagnostics, but it is not promoted to a claim relationship.
