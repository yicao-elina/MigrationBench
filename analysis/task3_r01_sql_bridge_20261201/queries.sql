-- Read-only SQL query pack for the Task3 TIER1 R01 snapshot.

-- QTC01 | One row per R01 result with model, job, input, status, figure-scope, and claim links.
SELECT v.record_id, v.scope_tier, v.system_id, v.system_family, v.atom_count,
       v.model_id, v.model_family, v.model_label, v.checkpoint_sha256,
       v.path_id, v.path_class, v.observable, v.initialization_method, v.operator_group,
       v.dft_reference_status, v.job_id, v.attempt_uuid, v.attempt_locator,
       v.attempt_locator_status, v.source_template_root_id, v.source_template_relative,
       v.input_hashes_raw, v.scientific_status, v.publication_status, v.provenance_status,
       v.failure_class, v.forward_barrier_eV, v.reverse_barrier_eV, v.barrier_proxy_eV,
       v.profile_table_coverage, v.declared_figure_refs, v.declared_claim_refs
FROM v_result_evidence v
ORDER BY v.operator_group, v.model_id, v.path_id, v.record_id;

-- QTC02 | Exact R01 result-status counts by fixed/self/MIC operator group.
SELECT operator_group, observable, initialization_method, scientific_status,
       publication_status, dft_reference_status, count(*) AS result_rows
FROM result_record
GROUP BY operator_group, observable, initialization_method,
         scientific_status, publication_status, dft_reference_status
ORDER BY operator_group, scientific_status, publication_status;

-- QTC03 | Compact per-image profiles; absent profile rows remain absent.
SELECT record_id, image_index, path_id, model_id, observable, initialization_method,
       energy_eV, relative_energy_eV, fmax_eV_A, true_force_fmax_eV_A,
       neb_force_fmax_eV_A, neb_residual_eV_A, is_endpoint,
       profile_source_root_id, profile_source_relative
FROM image_profile
ORDER BY record_id, image_index;

-- QTC04 | Result-to-figure manifest scope links and declared figure outputs.
-- These are manifest-scope relationships, not exact cell IDs or pixel-level lineage.
SELECT l.record_id, l.figure_id, l.link_status, l.link_basis,
       m.status AS figure_status, o.output_role, o.archive_root_id,
       o.archive_relative_path, o.declared_sha256, o.hash_verification_status
FROM result_figure_scope_link l
JOIN figure_manifest m USING(figure_id)
LEFT JOIN figure_output o USING(figure_id)
ORDER BY l.figure_id, l.record_id, o.output_role;

-- QTC05 | Source-declared claim identifiers; claim text was not imported.
SELECT l.record_id, r.model_id, r.path_id, r.observable, r.initialization_method,
       l.claim_id, l.link_status, c.claim_text_status, c.claim_source_note
FROM result_claim_link l
JOIN result_record r USING(record_id)
JOIN claim_reference c USING(claim_id)
ORDER BY l.claim_id, l.record_id;

-- QTC06 | Counts of unresolved provenance and linking fields.
SELECT count(*) AS results,
       sum(CASE WHEN a.attempt_uuid IS NULL THEN 1 ELSE 0 END) AS no_attempt_uuid,
       sum(CASE WHEN trajectory_sha256 IS NULL THEN 1 ELSE 0 END) AS no_trajectory_sha256,
       sum(CASE WHEN path_geometry_sha256 IS NULL THEN 1 ELSE 0 END) AS no_path_geometry_sha256,
       sum(CASE WHEN declared_figure_refs IS NULL THEN 1 ELSE 0 END) AS no_source_row_figure_ref,
       sum(CASE WHEN profile_table_coverage LIKE 'NO_ROWS%' THEN 1 ELSE 0 END) AS no_profile_rows_in_compact_table,
       sum(CASE WHEN dft_reference_status='COMPLETED_BUT_SCF_WARNING' THEN 1 ELSE 0 END) AS scf_warning_reference_rows
FROM result_record r
JOIN evaluation_attempt a USING(attempt_key);

-- QTC07 | Source pins and the preserved current-validation-report manifest mismatch.
SELECT source_id, source_role, package_relative_path, archive_root_id,
       archive_relative_path, byte_size, sha256, rockfish_sha256,
       rockfish_hash_verified, release_manifest_declared_sha256,
       release_manifest_hash_match, verification_scope
FROM source_file
ORDER BY source_id;

-- QTC08 | Compact profile-table coverage per result and operator.
SELECT r.record_id, r.model_id, r.path_id, r.observable, r.initialization_method,
       r.operator_group, r.scientific_status, r.profile_table_coverage,
       count(p.image_index) AS profile_rows
FROM result_record r
LEFT JOIN image_profile p USING(record_id)
GROUP BY r.record_id, r.model_id, r.path_id, r.observable, r.initialization_method,
         r.operator_group, r.scientific_status, r.profile_table_coverage
ORDER BY r.operator_group, r.model_id, r.path_id;

-- QTC09 | Non-copied convergence-trace locators and explicit hash/import boundary.
SELECT p.record_id, r.model_id, r.path_id, r.observable, r.initialization_method,
       p.archive_root_id, p.archive_relative_path, p.path_status, p.content_copied, p.note
FROM artifact_pointer p
JOIN result_record r USING(record_id)
WHERE artifact_role='CONVERGENCE_TRACE'
ORDER BY p.record_id;

-- QTC10 | DFT reference status remains separate from MLIP result status.
SELECT operator_group, observable, initialization_method, dft_reference_status,
       scientific_status, publication_status, count(*) AS result_rows
FROM result_record
GROUP BY operator_group, observable, initialization_method,
         dft_reference_status, scientific_status, publication_status
ORDER BY operator_group, scientific_status, publication_status;
