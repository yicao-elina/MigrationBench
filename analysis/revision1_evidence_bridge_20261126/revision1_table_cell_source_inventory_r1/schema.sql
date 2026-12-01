PRAGMA foreign_keys=ON;
PRAGMA application_id=1296183606;
PRAGMA user_version=1;

CREATE TABLE source_pin (
  source_id TEXT PRIMARY KEY,
  table_panel TEXT NOT NULL,
  source_role TEXT NOT NULL,
  source_path TEXT NOT NULL,
  byte_size INTEGER NOT NULL CHECK(byte_size >= 0),
  sha256 TEXT NOT NULL CHECK(length(sha256)=64 AND sha256 NOT GLOB '*[^0-9a-f]*'),
  expected_sha256 TEXT NOT NULL CHECK(length(expected_sha256)=64 AND expected_sha256 NOT GLOB '*[^0-9a-f]*'),
  verification_status TEXT NOT NULL CHECK(verification_status IN ('PIN_MATCH','PIN_MISMATCH_PRESERVED','MISSING_PRESERVED')),
  source_grain TEXT NOT NULL,
  status_boundary TEXT NOT NULL,
  UNIQUE(table_panel, source_path)
);

CREATE TABLE publication_cell (
  matrix_id TEXT PRIMARY KEY,
  table_panel TEXT NOT NULL,
  source_object_id TEXT NOT NULL UNIQUE,
  source_document TEXT NOT NULL,
  source_document_sha256 TEXT NOT NULL,
  source_location TEXT NOT NULL,
  table_row INTEGER NOT NULL CHECK(table_row > 0),
  table_col INTEGER NOT NULL CHECK(table_col > 0),
  row_label TEXT NOT NULL,
  submitted_cell_text TEXT NOT NULL,
  claim_lineage_status TEXT NOT NULL CHECK(claim_lineage_status='PARTIAL'),
  numeric_token_present INTEGER NOT NULL CHECK(numeric_token_present IN (0,1)),
  source_mapping_status TEXT NOT NULL,
  source_key_rule TEXT NOT NULL,
  known_gap TEXT NOT NULL,
  UNIQUE(table_panel, table_row, table_col)
);

CREATE TABLE cell_source_pin (
  matrix_id TEXT NOT NULL REFERENCES publication_cell(matrix_id),
  source_id TEXT NOT NULL REFERENCES source_pin(source_id),
  relation TEXT NOT NULL CHECK(relation='GENERATOR_INPUT_OR_OUTPUT_PIN'),
  PRIMARY KEY(matrix_id, source_id)
);

CREATE TABLE table_generator (
  table_panel TEXT PRIMARY KEY,
  item_id TEXT NOT NULL,
  generator_path TEXT NOT NULL,
  generator_sha256 TEXT NOT NULL,
  evidence_manifest_path TEXT NOT NULL,
  evidence_manifest_sha256 TEXT NOT NULL,
  generator_command TEXT NOT NULL,
  environment TEXT NOT NULL,
  table_level_validation TEXT NOT NULL,
  cell_linkage_boundary TEXT NOT NULL
);

CREATE TABLE snapshot_metadata (
  metadata_key TEXT PRIMARY KEY,
  metadata_value TEXT NOT NULL
);

CREATE INDEX idx_cell_panel_coordinate ON publication_cell(table_panel, table_row, table_col);
CREATE INDEX idx_cell_mapping_status ON publication_cell(source_mapping_status);
