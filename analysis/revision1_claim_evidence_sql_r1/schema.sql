PRAGMA foreign_keys = ON;

CREATE TABLE package_snapshot (
  snapshot_id TEXT PRIMARY KEY,
  package_version TEXT NOT NULL,
  verified_repo_commit TEXT NOT NULL,
  matrix_source_commit TEXT NOT NULL,
  submitted_release_commit TEXT NOT NULL,
  generated_at_utc TEXT NOT NULL,
  matrix_path TEXT NOT NULL,
  matrix_sha256 TEXT NOT NULL CHECK(length(matrix_sha256)=64),
  matrix_row_count INTEGER NOT NULL CHECK(matrix_row_count > 0),
  scope_note TEXT NOT NULL
);

CREATE TABLE source_file (
  snapshot_id TEXT NOT NULL REFERENCES package_snapshot(snapshot_id),
  source_path TEXT NOT NULL,
  source_role TEXT NOT NULL,
  sha256 TEXT NOT NULL CHECK(length(sha256)=64),
  PRIMARY KEY(snapshot_id, source_path)
);

CREATE TABLE manuscript_version (
  version_id TEXT PRIMARY KEY,
  version_role TEXT NOT NULL CHECK(version_role IN ('SUBMITTED_RELEASE','LIVE_OVERLEAF')),
  commit_oid TEXT NOT NULL,
  tree_prefix TEXT NOT NULL,
  file_count INTEGER NOT NULL CHECK(file_count >= 0),
  captured_at_utc TEXT,
  source_status TEXT NOT NULL,
  evidence_path TEXT NOT NULL
);

CREATE TABLE manuscript_version_relation (
  relation_id TEXT PRIMARY KEY,
  left_version_id TEXT NOT NULL REFERENCES manuscript_version(version_id),
  right_version_id TEXT NOT NULL REFERENCES manuscript_version(version_id),
  relation_kind TEXT NOT NULL,
  identical_path_count INTEGER NOT NULL CHECK(identical_path_count >= 0),
  changed_path_count INTEGER NOT NULL CHECK(changed_path_count >= 0),
  left_only_path_count INTEGER NOT NULL CHECK(left_only_path_count >= 0),
  right_only_path_count INTEGER NOT NULL CHECK(right_only_path_count >= 0),
  changed_path TEXT,
  evidence_path TEXT NOT NULL
);

CREATE TABLE manuscript_asset_identity (
  asset_id TEXT PRIMARY KEY,
  logical_role TEXT NOT NULL,
  manuscript_include_location TEXT NOT NULL,
  submitted_path TEXT NOT NULL,
  live_path TEXT NOT NULL,
  submitted_blob_oid TEXT NOT NULL,
  live_blob_oid TEXT NOT NULL,
  comparison_status TEXT NOT NULL CHECK(comparison_status IN ('IDENTICAL','CONTENT_CHANGED','SUBMITTED_ONLY','OVERLEAF_ONLY')),
  byte_count INTEGER NOT NULL CHECK(byte_count >= 0),
  evidence_path TEXT NOT NULL,
  interpretation_note TEXT NOT NULL
);

CREATE TABLE figure5_observation (
  row_id TEXT NOT NULL,
  column_id TEXT NOT NULL,
  snapshot_id TEXT NOT NULL REFERENCES package_snapshot(snapshot_id),
  row_label TEXT NOT NULL,
  model_kind TEXT NOT NULL,
  training_seed INTEGER,
  column_label TEXT NOT NULL,
  task_block TEXT NOT NULL,
  metric_type TEXT NOT NULL,
  raw_value_eV REAL,
  predicted_value_eV REAL,
  error_eV REAL,
  absolute_error_eV REAL,
  n_available INTEGER,
  n_expected INTEGER,
  coverage_fraction REAL,
  aggregation TEXT NOT NULL,
  status_summary TEXT NOT NULL,
  source_artifact TEXT NOT NULL,
  model_sha256 TEXT NOT NULL,
  scientific_status TEXT NOT NULL,
  publication_status TEXT NOT NULL,
  reference_value_eV REAL,
  error_definition TEXT NOT NULL,
  color_value_eV REAL,
  color_vmin_eV REAL,
  color_vmax_eV REAL,
  color_transform TEXT NOT NULL,
  color_scale TEXT NOT NULL,
  family TEXT NOT NULL,
  strategy TEXT NOT NULL,
  dft_reference_eV REAL,
  source_status TEXT NOT NULL,
  matrix_status TEXT NOT NULL,
  dft_reference_display_eV REAL,
  correction_record_id TEXT NOT NULL,
  PRIMARY KEY(row_id,column_id)
);

CREATE INDEX idx_fig5_task ON figure5_observation(column_id,task_block,scientific_status);
CREATE INDEX idx_fig5_model ON figure5_observation(model_sha256,row_id);

CREATE TABLE figure5_correction (
  row_id TEXT NOT NULL,
  column_id TEXT NOT NULL,
  old_value REAL NOT NULL,
  new_value REAL NOT NULL,
  old_status TEXT NOT NULL,
  new_status TEXT NOT NULL,
  model_sha256 TEXT NOT NULL,
  source_record_id TEXT NOT NULL,
  correction_audit_path TEXT NOT NULL,
  PRIMARY KEY(row_id,column_id),
  FOREIGN KEY(row_id,column_id) REFERENCES figure5_observation(row_id,column_id)
);

CREATE TABLE claim_evidence (
  matrix_id TEXT PRIMARY KEY,
  snapshot_id TEXT NOT NULL REFERENCES package_snapshot(snapshot_id),
  claim_type TEXT NOT NULL CHECK(claim_type IN ('NUMERIC_ASSERTION','SCIENTIFIC_ASSERTION','METHOD_OR_SCOPE_ASSERTION','FIGURE_PANEL','TABLE_OBJECT','TABLE_CELL','REVIEWER_QUESTION')),
  source_document TEXT NOT NULL,
  source_location TEXT NOT NULL,
  source_object_id TEXT NOT NULL,
  assertion_or_panel TEXT NOT NULL,
  exact_source_quote_or_value TEXT NOT NULL,
  numeric_tokens TEXT NOT NULL,
  referenced_labels TEXT NOT NULL,
  sql_item_id TEXT NOT NULL,
  sql_panel TEXT NOT NULL,
  registry_content TEXT NOT NULL,
  artifact_pointer TEXT NOT NULL,
  artifact_sha256 TEXT NOT NULL,
  generator_or_query TEXT NOT NULL,
  registry_status TEXT NOT NULL,
  reproduction_status TEXT NOT NULL,
  lineage_status TEXT NOT NULL CHECK(lineage_status IN ('TRACEABLE','PARTIAL','MISSING')),
  gap_reason TEXT NOT NULL,
  source_sha256 TEXT NOT NULL CHECK(length(source_sha256)=64)
);

CREATE INDEX idx_claim_evidence_type_status ON claim_evidence(claim_type,lineage_status);
CREATE INDEX idx_claim_evidence_source ON claim_evidence(source_document,source_location);
CREATE INDEX idx_claim_evidence_sql_item ON claim_evidence(sql_item_id,sql_panel);
CREATE INDEX idx_claim_evidence_lineage ON claim_evidence(lineage_status);

PRAGMA user_version = 1;
