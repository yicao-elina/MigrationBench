PRAGMA foreign_keys = ON;
CREATE TABLE campaign (
  campaign_id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  scope TEXT NOT NULL,
  scientific_status TEXT NOT NULL,
  limitations TEXT NOT NULL
);
CREATE TABLE evidence_source (
  source_id TEXT PRIMARY KEY,
  source_type TEXT NOT NULL,
  path TEXT NOT NULL,
  sha256 TEXT,
  locator TEXT,
  evidence_status TEXT NOT NULL,
  notes TEXT NOT NULL DEFAULT ''
);
CREATE TABLE run (
  run_id TEXT PRIMARY KEY,
  campaign_id TEXT NOT NULL REFERENCES campaign(campaign_id),
  seed INTEGER NOT NULL,
  run_path TEXT NOT NULL,
  slurm_job_id TEXT NOT NULL,
  array_parent_id TEXT,
  array_task_id INTEGER,
  job_id_evidence TEXT NOT NULL,
  training_config_json TEXT NOT NULL,
  final_epoch INTEGER NOT NULL,
  execution_status TEXT NOT NULL,
  scientific_status TEXT NOT NULL,
  log_source_id TEXT NOT NULL REFERENCES evidence_source(source_id),
  UNIQUE(campaign_id, seed)
);
CREATE TABLE input_artifact (
  input_id TEXT PRIMARY KEY,
  input_role TEXT NOT NULL,
  path TEXT NOT NULL,
  size_bytes INTEGER NOT NULL,
  sha256 TEXT NOT NULL,
  hash_evidence TEXT NOT NULL
);
CREATE TABLE run_input (
  run_id TEXT NOT NULL REFERENCES run(run_id),
  input_id TEXT NOT NULL REFERENCES input_artifact(input_id),
  PRIMARY KEY(run_id, input_id)
);
CREATE TABLE checkpoint (
  checkpoint_id TEXT NOT NULL,
  run_id TEXT NOT NULL REFERENCES run(run_id),
  epoch INTEGER NOT NULL,
  path TEXT NOT NULL,
  size_bytes INTEGER NOT NULL,
  sha256 TEXT NOT NULL,
  evidence_status TEXT NOT NULL,
  PRIMARY KEY(checkpoint_id),
  UNIQUE(run_id, epoch)
);
CREATE TABLE model_artifact (
  model_artifact_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL REFERENCES run(run_id),
  artifact_role TEXT NOT NULL,
  basename TEXT NOT NULL,
  path TEXT NOT NULL,
  size_bytes INTEGER NOT NULL,
  mode_octal TEXT NOT NULL,
  mtime_local TEXT,
  sha256 TEXT NOT NULL,
  hash_evidence TEXT NOT NULL,
  relation_note TEXT NOT NULL DEFAULT ''
);
CREATE TABLE result_metric (
  result_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL REFERENCES run(run_id),
  split TEXT NOT NULL CHECK(split IN ('train','valid','test')),
  metric_name TEXT NOT NULL,
  value REAL NOT NULL,
  units TEXT NOT NULL,
  sample_count INTEGER,
  evidence_status TEXT NOT NULL,
  source_id TEXT NOT NULL REFERENCES evidence_source(source_id),
  source_locator TEXT NOT NULL,
  UNIQUE(run_id, split, metric_name)
);
CREATE INDEX result_metric_lookup ON result_metric(run_id, split);
CREATE INDEX model_sha_lookup ON model_artifact(sha256);
CREATE INDEX input_sha_lookup ON input_artifact(sha256);
PRAGMA user_version = 3;
