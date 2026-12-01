PRAGMA foreign_keys = ON;
CREATE TABLE source_revision (
  source_id TEXT PRIMARY KEY,
  source_role TEXT NOT NULL CHECK(source_role IN ('SUBMITTED_RELEASE','LIVE_OVERLEAF')),
  commit_oid TEXT NOT NULL CHECK(length(commit_oid)=40),
  tree_prefix TEXT NOT NULL,
  captured_at_utc TEXT NOT NULL,
  note TEXT NOT NULL
);
CREATE TABLE manuscript_file (
  source_id TEXT NOT NULL REFERENCES source_revision(source_id),
  document_role TEXT NOT NULL CHECK(document_role IN ('MAIN','SI')),
  repository_path TEXT NOT NULL,
  blob_oid TEXT NOT NULL CHECK(length(blob_oid)=40),
  sha256 TEXT NOT NULL CHECK(length(sha256)=64),
  size_bytes INTEGER NOT NULL CHECK(size_bytes>=0),
  PRIMARY KEY(source_id, document_role)
);
CREATE TABLE included_asset (
  source_id TEXT NOT NULL REFERENCES source_revision(source_id),
  document_role TEXT NOT NULL CHECK(document_role IN ('MAIN','SI')),
  include_order INTEGER NOT NULL CHECK(include_order>=1),
  manuscript_path TEXT NOT NULL,
  include_path TEXT NOT NULL,
  repository_path TEXT NOT NULL,
  blob_oid TEXT NOT NULL CHECK(length(blob_oid)=40),
  sha256 TEXT NOT NULL CHECK(length(sha256)=64),
  size_bytes INTEGER NOT NULL CHECK(size_bytes>=0),
  PRIMARY KEY(source_id,document_role,include_order),
  UNIQUE(source_id,document_role,include_path)
);
CREATE TABLE shared_nonincluded_asset (
  logical_path TEXT PRIMARY KEY,
  submitted_repository_path TEXT NOT NULL,
  submitted_blob_oid TEXT NOT NULL CHECK(length(submitted_blob_oid)=40),
  submitted_sha256 TEXT NOT NULL CHECK(length(submitted_sha256)=64),
  submitted_size_bytes INTEGER NOT NULL CHECK(submitted_size_bytes>=0),
  overleaf_repository_path TEXT NOT NULL,
  overleaf_blob_oid TEXT NOT NULL CHECK(length(overleaf_blob_oid)=40),
  overleaf_sha256 TEXT NOT NULL CHECK(length(overleaf_sha256)=64),
  overleaf_size_bytes INTEGER NOT NULL CHECK(overleaf_size_bytes>=0),
  comparison_status TEXT NOT NULL CHECK(comparison_status='CONTENT_CHANGED'),
  referenced_by_main INTEGER NOT NULL CHECK(referenced_by_main IN (0,1)),
  referenced_by_si INTEGER NOT NULL CHECK(referenced_by_si IN (0,1)),
  interpretation TEXT NOT NULL
);
CREATE TABLE figure_claim_check (
  finding_id TEXT PRIMARY KEY,
  source_id TEXT NOT NULL REFERENCES source_revision(source_id),
  figure_key TEXT NOT NULL,
  included_asset_path TEXT NOT NULL,
  included_asset_sha256 TEXT NOT NULL CHECK(length(included_asset_sha256)=64),
  manuscript_source_path TEXT NOT NULL,
  manuscript_caption_excerpt TEXT NOT NULL,
  rendered_label_excerpt TEXT NOT NULL,
  source_status_counts_json TEXT NOT NULL,
  finding_status TEXT NOT NULL CHECK(finding_status='AUTHOR_REVIEW_REQUIRED'),
  science_status TEXT NOT NULL CHECK(science_status='NOT_ASSESSED'),
  finding_note TEXT NOT NULL
);
CREATE VIEW v_include_asset_identity AS
SELECT m.document_role, m.include_order, m.include_path,
       sr_sub.commit_oid AS submitted_commit,
       s.blob_oid AS submitted_blob_oid,
       s.sha256 AS submitted_sha256,
       sr_ol.commit_oid AS overleaf_commit,
       o.blob_oid AS overleaf_blob_oid,
       o.sha256 AS overleaf_sha256,
       CASE WHEN s.blob_oid=o.blob_oid THEN 'IDENTICAL_BLOB'
            WHEN s.blob_oid IS NULL THEN 'MISSING_SUBMITTED'
            WHEN o.blob_oid IS NULL THEN 'MISSING_OVERLEAF'
            ELSE 'CONTENT_CHANGED' END AS identity_status
FROM included_asset AS m
LEFT JOIN included_asset AS s
  ON s.source_id='submitted_revision1' AND s.document_role=m.document_role
 AND s.include_order=m.include_order AND s.include_path=m.include_path
LEFT JOIN source_revision AS sr_sub ON sr_sub.source_id=s.source_id
LEFT JOIN included_asset AS o
  ON o.source_id='overleaf_main' AND o.document_role=m.document_role
 AND o.include_order=m.include_order AND o.include_path=m.include_path
LEFT JOIN source_revision AS sr_ol ON sr_ol.source_id=o.source_id
WHERE m.source_id='submitted_revision1';
