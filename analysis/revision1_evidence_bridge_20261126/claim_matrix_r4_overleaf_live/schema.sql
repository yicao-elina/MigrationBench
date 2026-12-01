PRAGMA foreign_keys = ON;

CREATE TABLE source_version (
    source_id TEXT PRIMARY KEY,
    source_role TEXT NOT NULL,
    commit_oid TEXT NOT NULL,
    commit_time_utc TEXT NOT NULL,
    tree_prefix TEXT NOT NULL,
    file_count INTEGER NOT NULL CHECK (file_count >= 0)
);

CREATE TABLE source_file (
    source_id TEXT NOT NULL REFERENCES source_version(source_id),
    relative_path TEXT NOT NULL,
    mode TEXT NOT NULL,
    blob_oid TEXT NOT NULL,
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    PRIMARY KEY (source_id, relative_path)
);

CREATE TABLE file_comparison (
    relative_path TEXT PRIMARY KEY,
    comparison_status TEXT NOT NULL CHECK (comparison_status IN
        ('IDENTICAL', 'CONTENT_CHANGED', 'SUBMITTED_ONLY', 'OVERLEAF_ONLY')),
    submitted_blob_oid TEXT,
    submitted_size_bytes INTEGER,
    overleaf_blob_oid TEXT,
    overleaf_size_bytes INTEGER
);

CREATE INDEX idx_comparison_status ON file_comparison(comparison_status);
CREATE INDEX idx_submitted_path ON source_file(source_id, relative_path);

CREATE VIEW v_comparison_summary AS
SELECT comparison_status, COUNT(*) AS path_count,
       SUM(COALESCE(submitted_size_bytes, 0)) AS submitted_bytes,
       SUM(COALESCE(overleaf_size_bytes, 0)) AS overleaf_bytes
FROM file_comparison
GROUP BY comparison_status;
