-- QXE01: one row per run, with status layers kept separate.
SELECT r.seed, r.job_id, r.job_array_parent, r.other_job_id_reported,
       r.job_id_evidence_status, r.scheduler_state, r.scheduler_evidence_status,
       r.exit_code, r.execution_status,
       r.provenance_status, r.scientific_status, r.training_config_status,
       r.run_path
FROM xe_run AS r
ORDER BY r.seed;

-- QXE02: inputs, checkpoint and exports used by each run.
SELECT r.seed, ra.role, a.artifact_type, a.path, a.size_bytes,
       a.sha256, a.hash_status, a.presence_status
FROM xe_run_artifact AS ra
JOIN xe_run AS r USING (run_id)
JOIN xe_artifact AS a USING (artifact_id)
ORDER BY r.seed, ra.role, a.path;

-- QXE03: validation and test metrics with the evidence-status boundary.
SELECT r.seed, m.split, m.metric_name, m.value, m.units,
       m.sample_count, m.metric_status, s.source_path, m.source_locator
FROM xe_metric AS m
JOIN xe_run AS r USING (run_id)
JOIN xe_source AS s USING (source_id)
ORDER BY r.seed, m.split, m.metric_name;

-- QXE04: exact checkpoint/model/export and shared model lineage.
SELECT child.model_id AS child_model_id, parent.model_id AS parent_model_id,
       child.model_sha256, child.tensor_digest,
       child.lineage_status, child.release_status, child.scientific_status,
       l.relationship, s.source_path AS lineage_source
FROM xe_model_lineage AS l
JOIN xe_model AS child ON child.model_id=l.child_model_id
JOIN xe_model AS parent ON parent.model_id=l.parent_model_id
JOIN xe_source AS s ON s.source_id=l.source_id
ORDER BY child.model_id;

-- QXE05: warnings and unresolved provenance locators.
SELECT r.seed, w.warning_code, w.severity, w.warning_text,
       w.evidence_status, w.blocks_scientific_acceptance
FROM xe_warning AS w
LEFT JOIN xe_run AS r USING (run_id)
ORDER BY r.seed, w.warning_code;

-- QXE06: aggregate inventory boundary; this query does not enumerate or read checkpoint payloads.
SELECT checkpoint_file_count, epochs_per_seed, first_epoch, last_epoch,
       intermediate_count, intermediate_logical_bytes,
       intermediate_hash_status, intermediate_retention_status,
       evidence_boundary
FROM xe_checkpoint_inventory_summary;

-- QXE07: verify the expected linked-payload roster from recorded metadata.
SELECT artifact_role, COUNT(*) AS count,
       SUM(CASE WHEN sha256 IS NOT NULL THEN 1 ELSE 0 END) AS with_hash
FROM xe_artifact
WHERE artifact_type IN ('dataset','foundation_model','final_checkpoint','exported_model','compiled_model')
GROUP BY artifact_role
ORDER BY artifact_role;
