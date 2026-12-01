PRAGMA foreign_keys=ON;
PRAGMA application_id=1296183607;
PRAGMA user_version=1;

CREATE TABLE source_pin (
  source_id TEXT PRIMARY KEY,
  source_role TEXT NOT NULL,
  source_path TEXT NOT NULL,
  byte_size INTEGER NOT NULL CHECK(byte_size >= 0),
  sha256 TEXT NOT NULL CHECK(length(sha256)=64 AND sha256 NOT GLOB '*[^0-9a-f]*'),
  grain TEXT NOT NULL,
  status_boundary TEXT NOT NULL
);

CREATE TABLE table_object_anchor (
  matrix_id TEXT PRIMARY KEY,
  table_id TEXT NOT NULL UNIQUE CHECK(table_id IN ('Table S4','Table S5')),
  registry_panel_id TEXT NOT NULL UNIQUE,
  source_document TEXT NOT NULL,
  source_location TEXT NOT NULL,
  source_object_id TEXT NOT NULL UNIQUE,
  manuscript_sha256 TEXT NOT NULL CHECK(length(manuscript_sha256)=64),
  claim_lineage_status TEXT NOT NULL,
  relationship_grain TEXT NOT NULL CHECK(relationship_grain='TABLE_OBJECT'),
  claim_cell_id TEXT CHECK(claim_cell_id IS NULL)
);

CREATE TABLE cell_source_link (
  r4_manuscript_object_id TEXT PRIMARY KEY,
  r4_object_key TEXT NOT NULL UNIQUE,
  r4_result_id TEXT NOT NULL UNIQUE,
  r4_result_key TEXT NOT NULL UNIQUE,
  r4_source_row_key TEXT NOT NULL UNIQUE,
  parent_matrix_id TEXT NOT NULL REFERENCES table_object_anchor(matrix_id),
  table_id TEXT NOT NULL CHECK(table_id IN ('Table S4','Table S5')),
  registry_panel_id TEXT NOT NULL,
  table_row_ordinal INTEGER NOT NULL CHECK(table_row_ordinal > 0),
  table_row_key TEXT NOT NULL,
  table_column_ordinal INTEGER NOT NULL CHECK(table_column_ordinal > 0),
  table_column_key TEXT NOT NULL,
  r4_cell_key TEXT NOT NULL UNIQUE,
  manuscript_source_path TEXT NOT NULL,
  manuscript_table_sha256 TEXT NOT NULL CHECK(length(manuscript_table_sha256)=64),
  r4_object_evidence_status TEXT NOT NULL,
  r4_object_scientific_status TEXT NOT NULL,
  r4_result_evidence_status TEXT NOT NULL,
  r4_result_scientific_status TEXT NOT NULL,
  r4_result_run_link_count INTEGER NOT NULL CHECK(r4_result_run_link_count >= 0),
  relation TEXT NOT NULL CHECK(relation='CONTAINED_BY_TABLE_OBJECT'),
  claim_cell_matrix_id TEXT CHECK(claim_cell_matrix_id IS NULL),
  science_assessment TEXT NOT NULL CHECK(science_assessment='NOT_ASSESSED'),
  attempt_linkage TEXT NOT NULL CHECK(attempt_linkage='NOT_LINKED'),
  UNIQUE(table_id,table_row_key,table_column_key)
);

CREATE TABLE output_artifact (
  artifact_id TEXT PRIMARY KEY,
  artifact_key TEXT NOT NULL UNIQUE,
  source_path TEXT NOT NULL,
  sha256 TEXT NOT NULL CHECK(length(sha256)=64 AND sha256 NOT GLOB '*[^0-9a-f]*'),
  byte_size INTEGER CHECK(byte_size IS NULL OR byte_size >= 0),
  availability_status TEXT NOT NULL,
  scientific_status TEXT NOT NULL
);

CREATE TABLE cell_output_artifact_link (
  r4_manuscript_object_id TEXT NOT NULL REFERENCES cell_source_link(r4_manuscript_object_id),
  artifact_id TEXT NOT NULL REFERENCES output_artifact(artifact_id),
  relation TEXT NOT NULL,
  evidence_status TEXT NOT NULL,
  PRIMARY KEY(r4_manuscript_object_id,artifact_id)
);

CREATE TABLE snapshot_metadata (
  metadata_key TEXT PRIMARY KEY,
  metadata_value TEXT NOT NULL
);

CREATE INDEX idx_cell_parent ON cell_source_link(parent_matrix_id,table_row_ordinal,table_column_ordinal);
CREATE INDEX idx_cell_source_row ON cell_source_link(table_id,r4_source_row_key);
