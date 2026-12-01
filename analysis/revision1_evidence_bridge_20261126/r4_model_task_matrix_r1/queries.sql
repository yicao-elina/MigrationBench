-- Q01: the full registered design grid; observation status is explicitly non-scientific.
SELECT matrix_id,model_id,display_name,checkpoint_sha256,checkpoint_sha256_status,
       task_id,category,operator,coverage_metadata_row_count,
       result_summary_row_count,explicit_result_run_link_count,
       source_observation_status
FROM v_matrix_status ORDER BY model_id,task_id;

-- Q02: exact row counts for the matrix denominator and observed source grains.
SELECT 'models' AS entity,count(*) AS rows FROM model_registry
UNION ALL SELECT 'tasks',count(*) FROM task_registry
UNION ALL SELECT 'design_cells',count(*) FROM design_cell
UNION ALL SELECT 'coverage_metadata_rows',count(*) FROM coverage_metadata
UNION ALL SELECT 'coverage_rows_without_model_id',count(*) FROM coverage_metadata WHERE model_id IS NULL
UNION ALL SELECT 'result_summary_rows',count(*) FROM result_summary
UNION ALL SELECT 'lineage_run_rows',count(*) FROM lineage_run
UNION ALL SELECT 'explicit_result_run_links',count(*) FROM result_run_link;

-- Q03: checkpoint identity coverage. Only VALID_SHA256 is eligible for exact-hash joins.
SELECT checkpoint_sha256_status,count(*) AS model_count
FROM model_registry GROUP BY checkpoint_sha256_status ORDER BY checkpoint_sha256_status;

-- Q04: coverage is metadata, not an evaluated metric.
SELECT task_id,category,operator,coverage_metadata_rows,distinct_model_ids,
       distinct_model_task_pairs,unresolved_aggregate_model_rows
FROM v_observed_coverage_by_task ORDER BY task_id;

-- Q05: every source result summary and whether R4 contains an explicit run link.
SELECT * FROM v_result_link_inventory ORDER BY result_id;

-- Q06: source-native result/run pairs. These are not projected from coverage rows.
SELECT r.result_id,r.result_key,r.model_id,r.model_checkpoint_sha256,r.task_id,
       r.evidence_status,r.scientific_status,l.run_id,l.relation,
       l.evidence_status AS link_evidence_status,run.run_key,run.run_status,
       run.scientific_status AS run_scientific_status
FROM result_run_link l
JOIN result_summary r USING(result_id)
JOIN lineage_run run USING(run_id)
ORDER BY r.result_id,run.run_id;

-- Q07: status and count summary of the 704 declared cross-product pairs.
SELECT source_observation_status,count(*) AS design_pairs
FROM design_cell GROUP BY source_observation_status ORDER BY source_observation_status;

-- Q08: exact-hash candidates for external projects; names are not keys.
SELECT model_id,display_name,checkpoint_sha256,checkpoint_sha256_status,
       lineage_status,release_status,scientific_status
FROM model_registry
WHERE checkpoint_sha256_status='VALID_SHA256'
ORDER BY checkpoint_sha256;

-- Q09: preserve result rows that cannot be assigned to a model-task design pair.
SELECT result_id,result_key,result_kind,result_grain,model_id,task_id,
       evidence_status,scientific_status
FROM result_summary
WHERE model_id IS NULL OR task_id IS NULL
ORDER BY result_id;

-- Q10: coverage rows with aggregate model identity remain unresolved.
SELECT coverage_id,task_id,system_id,campaign_id,dataset_id,scope_label,
       expected_count,completed_count,run_status,scientific_status,result_summary
FROM coverage_metadata WHERE model_id IS NULL ORDER BY task_id,coverage_id;

-- Q11: source-native result and attempt status counts; these are not performance acceptance counts.
SELECT 'result_summary' AS entity,scientific_status,evidence_status,count(*) AS rows
FROM result_summary GROUP BY scientific_status,evidence_status
UNION ALL
SELECT 'lineage_run',scientific_status,run_status,count(*)
FROM lineage_run GROUP BY scientific_status,run_status
ORDER BY entity,scientific_status,evidence_status;
