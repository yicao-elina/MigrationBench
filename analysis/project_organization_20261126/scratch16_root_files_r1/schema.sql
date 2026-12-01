PRAGMA foreign_keys = ON;

CREATE TABLE inventory_snapshot (
    snapshot_id TEXT PRIMARY KEY,
    root_path TEXT NOT NULL,
    captured_utc TEXT NOT NULL,
    collection_method TEXT NOT NULL,
    regular_file_count INTEGER NOT NULL CHECK (regular_file_count >= 0),
    total_logical_bytes INTEGER NOT NULL CHECK (total_logical_bytes >= 0),
    content_read INTEGER NOT NULL CHECK (content_read IN (0, 1)),
    content_hash_scope TEXT NOT NULL
);

CREATE TABLE file_observation (
    snapshot_id TEXT NOT NULL REFERENCES inventory_snapshot(snapshot_id),
    basename TEXT NOT NULL,
    logical_bytes INTEGER NOT NULL CHECK (logical_bytes >= 0),
    mtime_utc TEXT NOT NULL,
    extension TEXT NOT NULL,
    project_role TEXT NOT NULL,
    evidence_basis TEXT NOT NULL,
    mapping_status TEXT NOT NULL CHECK (mapping_status IN ('mapped', 'partial', 'unmapped', 'possible_active_use')),
    disposition TEXT NOT NULL,
    notes TEXT NOT NULL,
    PRIMARY KEY (snapshot_id, basename)
);

CREATE INDEX idx_root_file_status ON file_observation(snapshot_id, mapping_status);
CREATE INDEX idx_root_file_ext ON file_observation(snapshot_id, extension);

CREATE VIEW v_file_status_summary AS
SELECT mapping_status, COUNT(*) AS file_count, SUM(logical_bytes) AS logical_bytes
FROM file_observation
GROUP BY mapping_status;

CREATE VIEW v_file_hold_queue AS
SELECT basename, logical_bytes, project_role, evidence_basis, disposition, notes
FROM file_observation
WHERE mapping_status IN ('partial', 'unmapped', 'possible_active_use')
ORDER BY logical_bytes DESC, basename;
