PRAGMA foreign_keys = ON;

CREATE TABLE source_snapshot (
    source_id TEXT PRIMARY KEY,
    repository_commit TEXT NOT NULL,
    source_path TEXT NOT NULL,
    source_sha256 TEXT NOT NULL CHECK (length(source_sha256) = 64),
    row_count INTEGER NOT NULL CHECK (row_count >= 0),
    source_role TEXT NOT NULL
);

CREATE TABLE fig5_identity_audit (
    fig5_row_key TEXT PRIMARY KEY,
    fig5_source_id TEXT NOT NULL REFERENCES source_snapshot(source_id),
    fig5_source_line INTEGER NOT NULL,
    row_id TEXT NOT NULL,
    family TEXT NOT NULL,
    training_seed INTEGER NOT NULL,
    column_id TEXT NOT NULL,
    column_label TEXT NOT NULL,
    metric_type TEXT NOT NULL,
    raw_value_ev REAL,
    predicted_value_ev REAL,
    error_ev REAL,
    absolute_error_ev REAL,
    fig5_model_sha256 TEXT,
    fig5_context_cell_count INTEGER NOT NULL,
    fig5_context_hash_count INTEGER NOT NULL,
    fig5_context_model_sha256 TEXT,
    fig5_context_cells_json TEXT NOT NULL,
    raw_source_id TEXT NOT NULL REFERENCES source_snapshot(source_id),
    raw_model_family TEXT NOT NULL,
    raw_path_id TEXT NOT NULL,
    raw_record_count INTEGER NOT NULL,
    raw_record_ids_json TEXT NOT NULL,
    raw_model_hash_count INTEGER NOT NULL,
    raw_model_sha256 TEXT,
    raw_path_geometry_hash_count INTEGER NOT NULL,
    raw_path_geometry_sha256 TEXT,
    raw_dft_path_geometry_hash_count INTEGER NOT NULL,
    raw_dft_path_geometry_sha256 TEXT,
    raw_status_values_json TEXT NOT NULL,
    identity_status TEXT NOT NULL CHECK (identity_status IN (
        'IDENTITY_UNRESOLVED_DIFFERENT_HASHES',
        'IDENTITY_UNRESOLVED_MISSING_CONTEXT_HASH',
        'IDENTITY_UNRESOLVED_MISSING_RAW_HASH',
        'IDENTITY_UNRESOLVED_NONUNIQUE_CONTEXT_HASH',
        'IDENTITY_UNRESOLVED_NONUNIQUE_RAW_HASH',
        'IDENTITY_UNRESOLVED_FIGURE_SHA_MISSING',
        'IDENTITY_MATCH_REQUIRES_PRODUCER_LINK'
    )),
    scientific_status TEXT NOT NULL,
    publication_status TEXT NOT NULL,
    source_artifact TEXT NOT NULL,
    UNIQUE (row_id, column_id)
);

CREATE INDEX idx_fig5_identity_audit_group
    ON fig5_identity_audit(family, training_seed, row_id);
CREATE INDEX idx_fig5_identity_audit_status
    ON fig5_identity_audit(identity_status);

PRAGMA user_version = 1;
