PRAGMA foreign_keys = ON;
PRAGMA user_version = 1;

CREATE TABLE source_snapshot (
  source_id TEXT PRIMARY KEY,
  source_path TEXT NOT NULL,
  source_sha256 TEXT NOT NULL CHECK(length(source_sha256)=64),
  source_bytes INTEGER NOT NULL CHECK(source_bytes > 0),
  sidecar_base_commit TEXT NOT NULL,
  source_registry_version TEXT NOT NULL,
  source_quick_check TEXT NOT NULL CHECK(source_quick_check='ok'),
  source_foreign_key_violations INTEGER NOT NULL CHECK(source_foreign_key_violations=0),
  scientific_acceptance TEXT NOT NULL CHECK(scientific_acceptance='NOT_ASSESSED'),
  source_grain TEXT NOT NULL
);

CREATE TABLE model_registry (
  model_id TEXT PRIMARY KEY,
  display_name TEXT NOT NULL,
  family_id TEXT NOT NULL,
  identity_kind TEXT NOT NULL,
  training_regime TEXT NOT NULL,
  training_data_label TEXT,
  training_temperature_label TEXT,
  training_seed TEXT,
  representation_label TEXT,
  checkpoint_sha256 TEXT,
  artifact_path TEXT,
  lineage_status TEXT NOT NULL,
  release_status TEXT NOT NULL,
  scientific_status TEXT NOT NULL,
  active_scope TEXT NOT NULL,
  notes TEXT NOT NULL,
  checkpoint_sha256_status TEXT NOT NULL CHECK(checkpoint_sha256_status IN ('VALID_SHA256','MISSING_OR_EMPTY','MALFORMED_NONEMPTY')),
  CHECK((checkpoint_sha256_status='VALID_SHA256' AND length(checkpoint_sha256)=64)
     OR (checkpoint_sha256_status='MISSING_OR_EMPTY' AND (checkpoint_sha256 IS NULL OR checkpoint_sha256=''))
     OR (checkpoint_sha256_status='MALFORMED_NONEMPTY' AND checkpoint_sha256 IS NOT NULL AND checkpoint_sha256<>'' AND length(checkpoint_sha256)<>64))
);

CREATE TABLE task_registry (
  task_id TEXT PRIMARY KEY,
  category TEXT NOT NULL,
  operator TEXT NOT NULL,
  comparison_layer TEXT NOT NULL,
  description TEXT NOT NULL,
  publication_boundary TEXT NOT NULL
);

CREATE TABLE coverage_metadata (
  coverage_id TEXT PRIMARY KEY,
  model_id TEXT REFERENCES model_registry(model_id),
  task_id TEXT NOT NULL REFERENCES task_registry(task_id),
  system_id TEXT,
  campaign_id TEXT,
  dataset_id TEXT,
  scope_label TEXT NOT NULL,
  expected_count INTEGER,
  completed_count INTEGER,
  run_status TEXT NOT NULL,
  scientific_status TEXT NOT NULL,
  dft_reference_status TEXT,
  result_summary TEXT NOT NULL,
  source_id TEXT,
  model_assignment_status TEXT NOT NULL CHECK(model_assignment_status IN ('EXACT_MODEL_ID','AGGREGATE_MODEL_UNRESOLVED'))
);

CREATE TABLE coverage_resolution (
  coverage_id TEXT PRIMARY KEY REFERENCES coverage_metadata(coverage_id),
  resolution_state TEXT NOT NULL,
  supersedes_coverage_id TEXT REFERENCES coverage_metadata(coverage_id),
  authoritative_for_release INTEGER NOT NULL CHECK(authoritative_for_release IN (0,1)),
  notes TEXT NOT NULL
);

CREATE TABLE result_summary (
  result_id TEXT PRIMARY KEY,
  result_key TEXT NOT NULL,
  result_kind TEXT NOT NULL,
  source_row_key TEXT NOT NULL,
  result_grain TEXT NOT NULL,
  task_id TEXT REFERENCES task_registry(task_id),
  system_id TEXT,
  model_id TEXT REFERENCES model_registry(model_id),
  model_checkpoint_sha256 TEXT NOT NULL,
  protocol_key TEXT NOT NULL,
  value_json TEXT NOT NULL,
  unit TEXT NOT NULL,
  evidence_status TEXT NOT NULL,
  scientific_status TEXT NOT NULL,
  notes TEXT NOT NULL
);

CREATE TABLE lineage_run (
  run_id TEXT PRIMARY KEY,
  run_key TEXT NOT NULL,
  campaign_id TEXT,
  run_kind TEXT NOT NULL,
  protocol_key TEXT NOT NULL,
  model_id TEXT REFERENCES model_registry(model_id),
  model_checkpoint_sha256 TEXT NOT NULL,
  seed TEXT NOT NULL,
  sample_key TEXT NOT NULL,
  attempt_number INTEGER NOT NULL,
  parent_run_id TEXT REFERENCES lineage_run(run_id),
  scheduler_job_id TEXT NOT NULL,
  scheduler_status TEXT NOT NULL,
  run_status TEXT NOT NULL,
  scientific_status TEXT NOT NULL,
  started_at TEXT,
  finished_at TEXT,
  notes TEXT NOT NULL
);

CREATE TABLE result_run_link (
  result_id TEXT NOT NULL REFERENCES result_summary(result_id),
  run_id TEXT NOT NULL REFERENCES lineage_run(run_id),
  relation TEXT NOT NULL,
  evidence_status TEXT NOT NULL,
  note TEXT NOT NULL,
  PRIMARY KEY(result_id,run_id,relation)
);

CREATE TABLE design_cell (
  matrix_id TEXT NOT NULL UNIQUE,
  model_id TEXT NOT NULL REFERENCES model_registry(model_id),
  task_id TEXT NOT NULL REFERENCES task_registry(task_id),
  design_status TEXT NOT NULL CHECK(design_status='REGISTERED_CROSS_PRODUCT_DESIGN_ONLY'),
  coverage_metadata_row_count INTEGER NOT NULL CHECK(coverage_metadata_row_count>=0),
  result_summary_row_count INTEGER NOT NULL CHECK(result_summary_row_count>=0),
  explicit_result_run_link_count INTEGER NOT NULL CHECK(explicit_result_run_link_count>=0),
  source_observation_status TEXT NOT NULL CHECK(source_observation_status IN (
    'NO_COVERAGE_OR_RESULT_SUMMARY_IN_R4',
    'COVERAGE_METADATA_ONLY_NO_RESULT_SUMMARY',
    'RESULT_SUMMARY_WITHOUT_EXPLICIT_RUN_LINK',
    'RESULT_SUMMARY_WITH_EXPLICIT_RUN_LINK'
  )),
  PRIMARY KEY(model_id,task_id)
);

CREATE INDEX idx_coverage_model_task ON coverage_metadata(model_id,task_id);
CREATE INDEX idx_result_model_task ON result_summary(model_id,task_id);
CREATE INDEX idx_model_sha ON model_registry(checkpoint_sha256);
CREATE INDEX idx_design_task ON design_cell(task_id);

CREATE VIEW v_matrix_status AS
SELECT d.matrix_id, d.model_id, m.display_name, m.checkpoint_sha256,
       m.checkpoint_sha256_status, d.task_id, t.category, t.operator,
       d.design_status, d.coverage_metadata_row_count,
       d.result_summary_row_count, d.explicit_result_run_link_count,
       d.source_observation_status
FROM design_cell d
JOIN model_registry m USING(model_id)
JOIN task_registry t USING(task_id);

CREATE VIEW v_observed_coverage_by_task AS
SELECT t.task_id, t.category, t.operator,
       count(c.coverage_id) AS coverage_metadata_rows,
       count(DISTINCT CASE WHEN c.model_id IS NOT NULL THEN c.model_id END) AS distinct_model_ids,
       count(DISTINCT CASE WHEN c.model_id IS NOT NULL THEN c.model_id || '|' || c.task_id END) AS distinct_model_task_pairs,
       sum(CASE WHEN c.model_id IS NULL THEN 1 ELSE 0 END) AS unresolved_aggregate_model_rows
FROM task_registry t LEFT JOIN coverage_metadata c USING(task_id)
GROUP BY t.task_id,t.category,t.operator;

CREATE VIEW v_result_link_inventory AS
SELECT r.result_id,r.result_key,r.result_kind,r.task_id,r.model_id,
       r.model_checkpoint_sha256,r.evidence_status,r.scientific_status,
       count(l.run_id) AS linked_run_rows,
       CASE WHEN count(l.run_id)=0 THEN 'NO_EXPLICIT_RESULT_RUN_LINK' ELSE 'EXPLICIT_RESULT_RUN_LINK_PRESENT' END AS run_link_status
FROM result_summary r LEFT JOIN result_run_link l USING(result_id)
GROUP BY r.result_id;
