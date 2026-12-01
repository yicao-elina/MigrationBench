PRAGMA foreign_keys=ON;
PRAGMA application_id=1296183606;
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

CREATE TABLE publication_cell (
  matrix_id TEXT PRIMARY KEY,
  source_object_id TEXT NOT NULL UNIQUE,
  source_document TEXT NOT NULL,
  source_location TEXT NOT NULL,
  table_id TEXT NOT NULL CHECK(table_id='Table S3'),
  table_row INTEGER NOT NULL CHECK(table_row BETWEEN 2 AND 7),
  table_col INTEGER NOT NULL CHECK(table_col BETWEEN 2 AND 5),
  operator_label TEXT NOT NULL CHECK(operator_label IN ('Fixed','Self')),
  observable TEXT NOT NULL,
  path_class TEXT NOT NULL,
  group_name TEXT NOT NULL CHECK(group_name IN ('foundation','scratch_legacy','ft_600k','ft_multit')),
  submitted_value INTEGER NOT NULL CHECK(submitted_value >= 0),
  claim_lineage_status TEXT NOT NULL CHECK(claim_lineage_status='PARTIAL'),
  UNIQUE(table_row,table_col)
);

CREATE TABLE r4_result_pointer (
  result_key TEXT PRIMARY KEY,
  result_id TEXT NOT NULL UNIQUE,
  source_row_key TEXT NOT NULL UNIQUE,
  r4_evidence_status TEXT NOT NULL,
  r4_object_link_status TEXT NOT NULL,
  r4_scientific_status TEXT NOT NULL,
  r4_source_publication_status TEXT NOT NULL CHECK(r4_source_publication_status IN ('R05_MATCH','GROUP_RECLASSIFICATION_CONFLICT')),
  r4_source_scientific_status TEXT NOT NULL CHECK(r4_source_scientific_status='INVENTORY_COUNT'),
  r4_submitted_value INTEGER NOT NULL CHECK(r4_submitted_value >= 0),
  UNIQUE(result_key,source_row_key)
);

CREATE TABLE r02_coverage_source_row (
  source_row_id TEXT PRIMARY KEY,
  source_line INTEGER NOT NULL UNIQUE CHECK(source_line >= 2),
  observable TEXT NOT NULL,
  path_class TEXT NOT NULL,
  group_name TEXT NOT NULL,
  n_models INTEGER NOT NULL CHECK(n_models >= 0),
  source_status TEXT NOT NULL,
  UNIQUE(observable,path_class,group_name)
);

CREATE TABLE r05_comparison_row (
  source_row_id TEXT PRIMARY KEY,
  source_line INTEGER NOT NULL UNIQUE CHECK(source_line >= 2),
  observable TEXT NOT NULL,
  path_class TEXT NOT NULL,
  group_name TEXT NOT NULL,
  n_models INTEGER NOT NULL CHECK(n_models >= 0),
  n_profile_rows INTEGER NOT NULL CHECK(n_profile_rows >= 0),
  source_status TEXT NOT NULL,
  UNIQUE(observable,path_class,group_name)
);

CREATE TABLE publication_cell_source_link (
  matrix_id TEXT PRIMARY KEY REFERENCES publication_cell(matrix_id),
  result_key TEXT NOT NULL,
  result_source_row_key TEXT NOT NULL,
  r02_source_row_id TEXT NOT NULL REFERENCES r02_coverage_source_row(source_row_id),
  r02_line INTEGER NOT NULL,
  r02_n_models INTEGER NOT NULL CHECK(r02_n_models >= 0),
  r02_status TEXT NOT NULL,
  r05_comparison_status TEXT NOT NULL CHECK(r05_comparison_status IN ('R05_MATCH','GROUP_RECLASSIFICATION_CONFLICT')),
  r05_source_row_id TEXT REFERENCES r05_comparison_row(source_row_id),
  r05_line INTEGER,
  r05_n_models INTEGER,
  r05_status TEXT,
  link_grain TEXT NOT NULL CHECK(link_grain='INVENTORY_COUNT_SOURCE_ROW'),
  scientific_acceptance TEXT NOT NULL CHECK(scientific_acceptance='NOT_ASSESSED'),
  run_attempt_linkage TEXT NOT NULL CHECK(run_attempt_linkage='NOT_LINKED'),
  FOREIGN KEY(result_key,result_source_row_key)
    REFERENCES r4_result_pointer(result_key,source_row_key),
  CHECK ((r05_comparison_status='R05_MATCH' AND r05_source_row_id IS NOT NULL AND r05_line IS NOT NULL AND r05_n_models IS NOT NULL AND r05_status IS NOT NULL)
      OR (r05_comparison_status='GROUP_RECLASSIFICATION_CONFLICT' AND r05_source_row_id IS NULL AND r05_line IS NULL AND r05_n_models IS NULL AND r05_status IS NULL))
);

CREATE TABLE snapshot_metadata (
  metadata_key TEXT PRIMARY KEY,
  metadata_value TEXT NOT NULL
);

CREATE INDEX idx_cell_key ON publication_cell(observable,path_class,group_name);
CREATE INDEX idx_r02_key ON r02_coverage_source_row(observable,path_class,group_name);
CREATE INDEX idx_r05_key ON r05_comparison_row(observable,path_class,group_name);
