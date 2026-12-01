PRAGMA foreign_keys=ON;

CREATE TABLE source_snapshot (
  source_id TEXT PRIMARY KEY,
  source_path TEXT NOT NULL,
  source_sha256 TEXT NOT NULL CHECK (length(source_sha256)=64),
  source_role TEXT NOT NULL,
  source_row_count INTEGER
);

CREATE TABLE figure_panel_claim (
  source_row_key TEXT PRIMARY KEY,
  source_row_number INTEGER NOT NULL UNIQUE,
  matrix_id TEXT NOT NULL,
  claim_type TEXT NOT NULL CHECK (claim_type='FIGURE_PANEL'),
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
  lineage_status TEXT NOT NULL,
  gap_reason TEXT NOT NULL,
  source_sha256 TEXT NOT NULL CHECK (length(source_sha256)=64),
  FOREIGN KEY (matrix_id) REFERENCES source_snapshot(source_id)
);

CREATE TABLE strict_e2e_assessment (
  source_row_key TEXT PRIMARY KEY REFERENCES figure_panel_claim(source_row_key),
  strict_status TEXT NOT NULL CHECK (strict_status IN ('PARTIAL','MISSING')),
  assessment_rule TEXT NOT NULL,
  claim_row_present TEXT NOT NULL CHECK (claim_row_present='YES'),
  artifact_pointer_present INTEGER NOT NULL CHECK (artifact_pointer_present IN (0,1)),
  exact_artifact_sha256_present INTEGER NOT NULL CHECK (exact_artifact_sha256_present IN (0,1)),
  generator_pointer_present INTEGER NOT NULL CHECK (generator_pointer_present IN (0,1)),
  explicit_attempt_link_present INTEGER NOT NULL CHECK (explicit_attempt_link_present=0),
  scientific_acceptance TEXT NOT NULL CHECK (scientific_acceptance='NOT_ASSESSED'),
  strict_gap TEXT NOT NULL,
  legacy_status_semantics TEXT NOT NULL
);

CREATE TABLE related_audit_snapshot (
  snapshot_id TEXT PRIMARY KEY,
  source_path TEXT NOT NULL,
  source_sha256 TEXT NOT NULL CHECK (length(source_sha256)=64),
  database_path TEXT,
  database_bytes INTEGER,
  database_sha256 TEXT,
  record_counts_json TEXT NOT NULL,
  status_boundary TEXT NOT NULL
);

CREATE INDEX idx_figure_panel_strict_status ON strict_e2e_assessment(strict_status);
CREATE INDEX idx_figure_panel_item ON figure_panel_claim(sql_item_id, sql_panel);

PRAGMA user_version=1;
