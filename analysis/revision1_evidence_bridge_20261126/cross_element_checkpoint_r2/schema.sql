PRAGMA foreign_keys = ON;

CREATE TABLE xe_metadata (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE xe_source (
  source_id TEXT PRIMARY KEY,
  source_path TEXT NOT NULL,
  source_kind TEXT NOT NULL,
  size_bytes INTEGER CHECK(size_bytes IS NULL OR size_bytes >= 0),
  sha256 TEXT,
  hash_status TEXT NOT NULL,
  evidence_status TEXT NOT NULL,
  notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE xe_campaign (
  campaign_id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  status TEXT NOT NULL,
  scope TEXT NOT NULL,
  notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE xe_run (
  run_id TEXT PRIMARY KEY,
  campaign_id TEXT NOT NULL REFERENCES xe_campaign(campaign_id),
  seed INTEGER NOT NULL,
  scheduler TEXT NOT NULL DEFAULT 'Slurm',
  job_id TEXT NOT NULL,
  job_array_parent TEXT,
  other_job_id_reported TEXT,
  job_id_evidence_status TEXT NOT NULL,
  run_path TEXT NOT NULL,
  scheduler_state TEXT NOT NULL,
  scheduler_evidence_status TEXT NOT NULL,
  exit_code TEXT,
  ended_utc TEXT,
  execution_status TEXT NOT NULL,
  provenance_status TEXT NOT NULL,
  scientific_status TEXT NOT NULL,
  training_config_status TEXT NOT NULL,
  UNIQUE(campaign_id, seed),
  UNIQUE(scheduler, job_id)
);

CREATE TABLE xe_model (
  model_id TEXT PRIMARY KEY,
  model_label TEXT NOT NULL,
  model_role TEXT NOT NULL,
  run_id TEXT REFERENCES xe_run(run_id),
  artifact_id TEXT REFERENCES xe_artifact(artifact_id),
  model_sha256 TEXT,
  tensor_digest TEXT,
  lineage_status TEXT NOT NULL,
  release_status TEXT NOT NULL,
  scientific_status TEXT NOT NULL,
  notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE xe_model_lineage (
  child_model_id TEXT NOT NULL REFERENCES xe_model(model_id),
  parent_model_id TEXT NOT NULL REFERENCES xe_model(model_id),
  run_id TEXT NOT NULL REFERENCES xe_run(run_id),
  relationship TEXT NOT NULL,
  source_id TEXT NOT NULL REFERENCES xe_source(source_id),
  PRIMARY KEY(child_model_id, parent_model_id, run_id)
);

CREATE TABLE xe_artifact (
  artifact_id TEXT PRIMARY KEY,
  artifact_type TEXT NOT NULL,
  artifact_role TEXT NOT NULL,
  path TEXT NOT NULL UNIQUE,
  size_bytes INTEGER CHECK(size_bytes IS NULL OR size_bytes >= 0),
  sha256 TEXT,
  hash_status TEXT NOT NULL,
  presence_status TEXT NOT NULL,
  source_id TEXT REFERENCES xe_source(source_id),
  notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE xe_run_artifact (
  run_id TEXT NOT NULL REFERENCES xe_run(run_id),
  artifact_id TEXT NOT NULL REFERENCES xe_artifact(artifact_id),
  role TEXT NOT NULL,
  PRIMARY KEY(run_id, artifact_id, role)
);

CREATE TABLE xe_metric (
  metric_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL REFERENCES xe_run(run_id),
  split TEXT NOT NULL,
  metric_name TEXT NOT NULL,
  value REAL NOT NULL,
  units TEXT NOT NULL,
  sample_count INTEGER,
  metric_status TEXT NOT NULL,
  source_id TEXT NOT NULL REFERENCES xe_source(source_id),
  source_locator TEXT NOT NULL,
  CHECK(split IN ('validation','test'))
);

CREATE TABLE xe_warning (
  warning_id TEXT PRIMARY KEY,
  campaign_id TEXT NOT NULL REFERENCES xe_campaign(campaign_id),
  run_id TEXT REFERENCES xe_run(run_id),
  warning_code TEXT NOT NULL,
  severity TEXT NOT NULL,
  warning_text TEXT NOT NULL,
  evidence_status TEXT NOT NULL,
  source_id TEXT REFERENCES xe_source(source_id),
  blocks_scientific_acceptance INTEGER NOT NULL CHECK(blocks_scientific_acceptance IN (0,1))
);

CREATE TABLE xe_checkpoint_inventory_summary (
  campaign_id TEXT PRIMARY KEY REFERENCES xe_campaign(campaign_id),
  source_inventory_sha256 TEXT NOT NULL,
  checkpoint_file_count INTEGER NOT NULL,
  epochs_per_seed INTEGER NOT NULL,
  first_epoch INTEGER NOT NULL,
  last_epoch INTEGER NOT NULL,
  intermediate_count INTEGER NOT NULL,
  intermediate_logical_bytes INTEGER NOT NULL,
  final_checkpoint_logical_bytes_sum INTEGER NOT NULL,
  all_checkpoint_logical_bytes_sum INTEGER NOT NULL,
  intermediate_hash_status TEXT NOT NULL,
  intermediate_retention_status TEXT NOT NULL,
  evidence_boundary TEXT NOT NULL
);

CREATE INDEX xe_metric_run_split_idx ON xe_metric(run_id, split, metric_name);
CREATE INDEX xe_artifact_hash_idx ON xe_artifact(sha256) WHERE sha256 IS NOT NULL;
CREATE INDEX xe_warning_run_idx ON xe_warning(run_id, warning_code);

PRAGMA user_version = 2;
