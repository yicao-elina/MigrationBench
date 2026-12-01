PRAGMA foreign_keys=ON;
PRAGMA application_id=1296183606;
PRAGMA user_version=1;

CREATE TABLE source_pin (
  source_id TEXT PRIMARY KEY,
  table_panel TEXT NOT NULL,
  source_role TEXT NOT NULL,
  source_path TEXT NOT NULL,
  expected_sha256 TEXT NOT NULL CHECK(length(expected_sha256)=64),
  observed_sha256 TEXT NOT NULL CHECK(length(observed_sha256)=64),
  byte_size INTEGER NOT NULL CHECK(byte_size>=0),
  pin_status TEXT NOT NULL CHECK(pin_status IN ('PIN_MATCH','PIN_MISMATCH_PRESERVED','MISSING_PRESERVED')),
  UNIQUE(table_panel,source_path)
);

CREATE TABLE publication_cell (
  matrix_id TEXT PRIMARY KEY,
  table_panel TEXT NOT NULL,
  source_object_id TEXT NOT NULL UNIQUE,
  source_document TEXT NOT NULL,
  source_document_sha256 TEXT NOT NULL CHECK(length(source_document_sha256)=64),
  source_location TEXT NOT NULL,
  table_row INTEGER NOT NULL CHECK(table_row>0),
  table_col INTEGER NOT NULL CHECK(table_col>0),
  row_label TEXT NOT NULL,
  submitted_cell_text TEXT NOT NULL,
  claim_evidence_status TEXT NOT NULL CHECK(claim_evidence_status='PARTIAL'),
  mapping_status TEXT NOT NULL CHECK(mapping_status IN (
    'RESOLVED_KEYED_SOURCE_ROWS','RESOLVED_AGGREGATE_SET','RESOLVED_STORED_CHECK',
    'BLOCKED_PIN_HASH_MISMATCH','BLOCKED_INPUT_MISSING','SOURCE_PRECISION_GAP','LABEL_TEXT')),
  science_status TEXT NOT NULL CHECK(science_status='NOT_ASSESSED'),
  run_attempt_status TEXT NOT NULL CHECK(run_attempt_status='NOT_LINKED'),
  mapping_note TEXT NOT NULL,
  UNIQUE(table_panel,table_row,table_col)
);

CREATE TABLE cell_source_ref (
  source_ref_id TEXT PRIMARY KEY,
  matrix_id TEXT NOT NULL REFERENCES publication_cell(matrix_id),
  source_id TEXT NOT NULL REFERENCES source_pin(source_id),
  relation TEXT NOT NULL CHECK(relation IN ('PRIMARY_SOURCE','SECONDARY_CROSSCHECK','CHECK_ONLY','BLOCKED_INTENDED_SOURCE')),
  evidence_kind TEXT NOT NULL CHECK(evidence_kind IN ('KEYED_ROW_SET','AGGREGATE_SET','JSON_FIELD','MISSING_SOURCE_EXPECTATION')),
  query_key_json TEXT NOT NULL,
  source_rows_json TEXT NOT NULL,
  verification_status TEXT NOT NULL CHECK(verification_status IN ('RESOLVED','STORED_CHECK_ONLY','SOURCE_PRECISION_GAP','BLOCKED_PIN_HASH_MISMATCH','BLOCKED_INPUT_MISSING','CROSSCHECK_HASH_MISMATCH')),
  UNIQUE(matrix_id,source_id,relation,query_key_json)
);

CREATE TABLE source_row_ref (
  source_id TEXT NOT NULL REFERENCES source_pin(source_id),
  source_line INTEGER NOT NULL CHECK(source_line>=2),
  row_key_json TEXT NOT NULL,
  PRIMARY KEY(source_id,source_line)
);

CREATE TABLE cell_source_row_link (
  source_ref_id TEXT NOT NULL REFERENCES cell_source_ref(source_ref_id),
  source_id TEXT NOT NULL,
  source_line INTEGER NOT NULL,
  PRIMARY KEY(source_ref_id,source_id,source_line),
  FOREIGN KEY(source_id,source_line) REFERENCES source_row_ref(source_id,source_line)
);

CREATE TABLE table_generator (
  table_panel TEXT PRIMARY KEY,
  item_id TEXT NOT NULL,
  generator_path TEXT NOT NULL,
  generator_sha256 TEXT NOT NULL CHECK(length(generator_sha256)=64),
  evidence_manifest_path TEXT NOT NULL,
  evidence_manifest_sha256 TEXT NOT NULL CHECK(length(evidence_manifest_sha256)=64),
  generator_command TEXT NOT NULL,
  environment TEXT NOT NULL
);

CREATE TABLE snapshot_metadata (
  metadata_key TEXT PRIMARY KEY,
  metadata_value TEXT NOT NULL
);

CREATE INDEX idx_cell_status ON publication_cell(mapping_status,table_panel);
CREATE INDEX idx_cell_coordinate ON publication_cell(table_panel,table_row,table_col);
CREATE INDEX idx_source_ref_cell ON cell_source_ref(matrix_id);
CREATE INDEX idx_source_pin_status ON source_pin(pin_status,table_panel);
CREATE INDEX idx_source_row_line ON source_row_ref(source_id,source_line);
