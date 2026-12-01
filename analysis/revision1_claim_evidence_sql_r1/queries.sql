-- QCE01: status counts by claim type. Lineage labels are artifact mapping only.
-- @QCE01
SELECT claim_type, lineage_status, COUNT(*) AS rows
FROM claim_evidence
GROUP BY claim_type, lineage_status
ORDER BY claim_type, lineage_status;

-- QCE02: submitted manuscript figure panels with current registered pointers.
-- @QCE02
SELECT matrix_id, source_document, source_location, source_object_id,
       assertion_or_panel, sql_item_id, sql_panel, artifact_pointer,
       artifact_sha256, registry_status, reproduction_status, lineage_status,
       gap_reason
FROM claim_evidence
WHERE claim_type='FIGURE_PANEL'
ORDER BY source_document, source_location, matrix_id;

-- QCE03: table cells requiring a more exact source-row/cell binding.
-- @QCE03
SELECT matrix_id, source_document, source_location, source_object_id,
       exact_source_quote_or_value, sql_item_id, artifact_pointer,
       registry_status, reproduction_status, lineage_status, gap_reason
FROM claim_evidence
WHERE claim_type='TABLE_CELL' AND lineage_status <> 'TRACEABLE'
ORDER BY source_document, source_location, matrix_id;

-- QCE04: prose assertions that are still partial or missing.
-- @QCE04
SELECT matrix_id, claim_type, source_document, source_location,
       exact_source_quote_or_value, referenced_labels, sql_item_id,
       artifact_pointer, lineage_status, gap_reason
FROM claim_evidence
WHERE claim_type IN ('NUMERIC_ASSERTION','SCIENTIFIC_ASSERTION','METHOD_OR_SCOPE_ASSERTION')
  AND lineage_status <> 'TRACEABLE'
ORDER BY source_document, source_location, matrix_id;

-- QCE05: every row without an exact registered result item, grouped by gap.
-- @QCE05
SELECT claim_type, lineage_status, gap_reason, COUNT(*) AS rows
FROM claim_evidence
WHERE sql_item_id=''
GROUP BY claim_type, lineage_status, gap_reason
ORDER BY claim_type, lineage_status, rows DESC, gap_reason;

-- QCE06: submitted release versus live Overleaf tree provenance and path delta.
-- @QCE06
SELECT l.version_id AS left_version, l.commit_oid AS left_commit,
       r.version_id AS right_version, r.commit_oid AS right_commit,
       rel.relation_kind, rel.identical_path_count, rel.changed_path_count,
       rel.left_only_path_count, rel.right_only_path_count, rel.changed_path,
       rel.evidence_path
FROM manuscript_version_relation AS rel
JOIN manuscript_version AS l ON l.version_id=rel.left_version_id
JOIN manuscript_version AS r ON r.version_id=rel.right_version_id;

-- QCE09: distinguish a figure included by the manuscript from auxiliary copies.
-- @QCE09
SELECT asset_id, logical_role, manuscript_include_location, submitted_path,
       live_path, submitted_blob_oid, live_blob_oid, comparison_status,
       byte_count, evidence_path, interpretation_note
FROM manuscript_asset_identity
ORDER BY asset_id;

-- QCE10: all 120 Figure 5 task observations with checkpoint and status lineage.
-- @QCE10
SELECT row_id, row_label, model_kind, training_seed, model_sha256,
       column_id, column_label, task_block, metric_type, raw_value_eV,
       predicted_value_eV, error_eV, absolute_error_eV, reference_value_eV,
       scientific_status, publication_status, source_artifact,
       correction_record_id, dft_reference_eV, dft_reference_display_eV
FROM figure5_observation
ORDER BY row_id, column_id;

-- QCE11: Figure 5 rows whose optimizer/science state is not CONVERGED.
-- @QCE11
SELECT row_id, model_sha256, column_id, predicted_value_eV,
       reference_value_eV, absolute_error_eV, scientific_status,
       publication_status, source_artifact, correction_record_id
FROM figure5_observation
WHERE scientific_status <> 'CONVERGED'
ORDER BY scientific_status, row_id, column_id;

-- QCE12: exact source-record corrections applied to Figure 5 observations.
-- @QCE12
SELECT c.source_record_id AS correction_record_id, c.row_id, c.column_id,
       c.old_value, c.new_value, c.old_status, c.new_status,
       c.model_sha256, c.source_record_id, c.correction_audit_path,
       f.predicted_value_eV AS published_input_value,
       f.scientific_status AS published_input_status
FROM figure5_correction AS c
JOIN figure5_observation AS f USING(row_id,column_id)
ORDER BY c.row_id,c.column_id;

-- QCE07: exact snapshot and source file hashes.
-- @QCE07
SELECT p.snapshot_id, p.verified_repo_commit, p.matrix_source_commit,
       p.submitted_release_commit, p.matrix_path, p.matrix_sha256,
       p.matrix_row_count, s.source_path, s.source_role, s.sha256
FROM package_snapshot AS p
LEFT JOIN source_file AS s USING(snapshot_id)
ORDER BY s.source_path;

-- QCE08: see the exact registered artifact/generator routes for a source label.
-- @QCE08
SELECT matrix_id, claim_type, source_document, source_location,
       source_object_id, referenced_labels, sql_item_id, sql_panel,
       artifact_pointer, artifact_sha256, generator_or_query,
       registry_status, reproduction_status, lineage_status, gap_reason
FROM claim_evidence
WHERE referenced_labels <> '' OR sql_item_id <> ''
ORDER BY source_document, source_location, matrix_id;
