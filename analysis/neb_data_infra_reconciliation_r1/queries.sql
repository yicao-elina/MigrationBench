-- Q01: pinned source variants; no source variant is designated canonical.
SELECT variant_id, variant_kind, source_path, git_revision, source_sha256,
       source_size_bytes, calculation_rows, declared_calculation_rows,
       declared_source_counts_json, observed_source_counts_json
FROM source_variant ORDER BY variant_id;

-- Q02: per-variant calculation/source/protocol/scientific-status distribution.
SELECT variant_id, source_label, qe_version, n_images, string_method,
       optimizer_scheme, path_threshold_ev_ang, is_converged, stopped_reason,
       has_scf_warning, count(*) AS rows
FROM calculation_record
GROUP BY variant_id, source_label, qe_version, n_images, string_method,
         optimizer_scheme, path_threshold_ev_ang, is_converged, stopped_reason,
         has_scf_warning
ORDER BY variant_id, source_label, qe_version, n_images, stopped_reason;

-- Q03: number of differing record snapshots for each pair of source variants.
SELECT baseline_variant_id, compared_variant_id, count(*) AS compared_rows,
       sum(1 - records_equal) AS changed_rows
FROM record_comparison
GROUP BY baseline_variant_id, compared_variant_id
ORDER BY baseline_variant_id, compared_variant_id;

-- Q04: row-level field differences; arrays are represented by length+hash.
SELECT baseline_variant_id, compared_variant_id, calc_id, field_path,
       baseline_value_json, compared_value_json
FROM record_field_difference
ORDER BY baseline_variant_id, compared_variant_id, calc_id, field_path;

-- Q05: metadata differences such as saved timestamps and declared source tallies.
SELECT baseline_variant_id, compared_variant_id, field_path,
       baseline_value_json, compared_value_json
FROM source_metadata_difference
ORDER BY baseline_variant_id, compared_variant_id, field_path;

-- Q06: input locators declared missing, absent from the database, or unchecked.
SELECT variant_id, calc_id, locator_role, locator_path, observed_status
FROM input_locator
WHERE observed_status IN ('DECLARED_MISSING','NOT_RECORDED','NOT_CHECKED',
                          'PLANNED_TARGET_NOT_VERIFIED')
ORDER BY variant_id, calc_id, locator_role;

-- Q07: exact identity-only bridge from five QE source rows to 15 MB R1 files.
SELECT b.variant_id, b.calc_id, a.artifact_role, a.rockfish_source_path,
       a.rockfish_source_sha256, a.rockfish_source_size_bytes,
       a.migrationbench_relative_path, a.migrationbench_sha256,
       a.identity_status, a.scientific_validation, b.claim_id,
       b.manuscript_target, b.registry_status, b.reproduction_status,
       b.lineage_status, b.link_scope
FROM r1_qe_identity_bridge b
JOIN r1_qe_artifact a USING (artifact_id)
ORDER BY b.variant_id, b.calc_id, a.artifact_role;

-- Q08: reconstructed inputs are explicit RECONSTRUCTION, not historical parity.
SELECT calc_id, actual_scratch16_path, sha256, size_bytes,
       intended_data_target, manifest_path, manifest_sha256, status,
       exact_historical_parity, note
FROM reconstruction_artifact ORDER BY calc_id;

-- Q09: unresolved count and scientific-boundary notes.
SELECT note_id, subject, status, evidence_json, note
FROM reconciliation_note ORDER BY note_id;

-- Q10: data integrity checks; both queries must return zero violation rows.
PRAGMA quick_check;
PRAGMA foreign_key_check;
