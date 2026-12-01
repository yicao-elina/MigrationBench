-- QI01: the 24 submitted Figure 5 fixed-sliding cells with identity comparison.
SELECT row_id, family, training_seed, column_id,
       fig5_model_sha256, fig5_context_model_sha256,
       fig5_context_cells_json, raw_model_sha256, raw_record_count,
       raw_path_geometry_sha256, raw_dft_path_geometry_sha256,
       raw_status_values_json,
       identity_status, scientific_status, publication_status
FROM fig5_identity_audit
ORDER BY family, training_seed, column_id;

-- QI02: summarize identity audit outcomes without altering source labels.
SELECT identity_status, COUNT(*) AS cells,
       COUNT(DISTINCT row_id) AS model_seed_groups
FROM fig5_identity_audit
GROUP BY identity_status
ORDER BY identity_status;

-- QI03: exact immutable source pins used by this sidecar.
SELECT source_id, repository_commit, source_path, source_sha256,
       row_count, source_role
FROM source_snapshot
ORDER BY source_id;
