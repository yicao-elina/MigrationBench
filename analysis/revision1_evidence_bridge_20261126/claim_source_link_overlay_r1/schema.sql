PRAGMA foreign_keys=ON;
PRAGMA application_id=1296183605;
PRAGMA user_version=1;

CREATE TABLE snapshot_pin (
  snapshot_id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL,
  snapshot_path TEXT NOT NULL,
  sha256 TEXT NOT NULL CHECK(length(sha256)=64),
  row_grain TEXT NOT NULL,
  scope_note TEXT NOT NULL,
  content_hash_scope TEXT NOT NULL CHECK(content_hash_scope IN ('FILE_SHA256','SOURCE_DECLARED','NONE'))
);

CREATE TABLE publication_object (
  object_id TEXT PRIMARY KEY,
  release_id TEXT NOT NULL,
  manuscript_path TEXT NOT NULL,
  source_location TEXT,
  object_type TEXT NOT NULL CHECK(object_type IN ('FIGURE_PANEL','FIGURE_GROUP_SUMMARY')),
  figure_id TEXT NOT NULL,
  panel_id TEXT NOT NULL,
  group_id TEXT,
  source_claim_matrix_id TEXT,
  source_crosswalk_key TEXT,
  source_status TEXT NOT NULL,
  lineage_status TEXT NOT NULL,
  registry_status TEXT,
  reproduction_status TEXT,
  scientific_acceptance TEXT NOT NULL CHECK(scientific_acceptance='NOT_ASSESSED'),
  publication_status TEXT NOT NULL,
  mapping_grain TEXT NOT NULL,
  limitation TEXT NOT NULL,
  CHECK ((object_type='FIGURE_PANEL' AND source_claim_matrix_id IS NOT NULL AND source_crosswalk_key IS NULL)
      OR (object_type='FIGURE_GROUP_SUMMARY' AND source_crosswalk_key IS NOT NULL))
);

CREATE TABLE evidence_link (
  link_id TEXT PRIMARY KEY,
  object_id TEXT NOT NULL REFERENCES publication_object(object_id),
  source_snapshot_id TEXT NOT NULL REFERENCES snapshot_pin(snapshot_id),
  source_role TEXT NOT NULL,
  source_row_key TEXT NOT NULL,
  source_file_path TEXT,
  source_line INTEGER,
  artifact_sha256 TEXT,
  source_status TEXT NOT NULL,
  link_grain TEXT NOT NULL,
  run_attempt_linkage TEXT NOT NULL CHECK(run_attempt_linkage IN ('NOT_LINKED','SUMMARY_ONLY','EXPLICIT_SOURCE_MATRIX_ROW')),
  notes TEXT NOT NULL,
  UNIQUE(object_id,source_snapshot_id,source_role,source_row_key)
);

CREATE TABLE snapshot_metadata (
  metadata_key TEXT PRIMARY KEY,
  metadata_value TEXT NOT NULL
);

CREATE INDEX idx_publication_object_figure ON publication_object(figure_id,panel_id,group_id);
CREATE INDEX idx_publication_object_status ON publication_object(source_status,lineage_status);
CREATE INDEX idx_evidence_link_source ON evidence_link(source_snapshot_id,source_role,source_row_key);
