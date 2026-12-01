-- Q01: the scope and acceptance boundary.
SELECT * FROM campaign;

-- Q02: run seeds, job IDs, epoch evidence, execution and scientific status.
SELECT seed, slurm_job_id, array_parent_id, array_task_id, job_id_evidence,
       final_epoch, execution_status, scientific_status, run_path,
       training_config_json
FROM run ORDER BY seed;

-- Q03: exact shared foundation and dataset inputs by run.
SELECT r.seed, i.input_role, i.path, i.size_bytes, i.sha256, i.hash_evidence
FROM run_input ri JOIN run r USING(run_id) JOIN input_artifact i USING(input_id)
ORDER BY r.seed, i.input_role;

-- Q04: final epoch checkpoint SHA and path only; no intermediate checkpoints.
SELECT r.seed, c.epoch, c.path, c.size_bytes, c.sha256, c.evidence_status
FROM checkpoint c JOIN run r USING(run_id) ORDER BY r.seed;

-- Q05: canonical alias and separately log-written model/compiled outputs.
SELECT r.seed, m.artifact_role, m.basename, m.path, m.size_bytes,
       m.mode_octal, m.mtime_local, m.sha256, m.hash_evidence, m.relation_note
FROM model_artifact m JOIN run r USING(run_id) ORDER BY r.seed, m.artifact_role;

-- Q06: log-reported train/valid/test metrics; none independently recomputed.
SELECT r.seed, x.split, x.metric_name, x.value, x.units, x.sample_count,
       x.evidence_status, s.path AS source_path, x.source_locator
FROM result_metric x JOIN run r USING(run_id)
JOIN evidence_source s ON s.source_id=x.source_id
ORDER BY r.seed, x.split, x.metric_name;

-- Q07: source/evidence gaps to retain in review.
SELECT source_id, source_type, path, locator, evidence_status, notes
FROM evidence_source ORDER BY source_id;
