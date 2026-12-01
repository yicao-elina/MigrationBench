PRAGMA foreign_keys = ON;

CREATE TABLE source_variant (
    variant_id TEXT PRIMARY KEY,
    variant_kind TEXT NOT NULL CHECK (variant_kind IN ('COMMITTED_OBJECT','MODIFIED_TRACKED','UNTRACKED')),
    description TEXT NOT NULL,
    source_path TEXT NOT NULL,
    git_revision TEXT NOT NULL,
    capture_utc TEXT NOT NULL,
    working_tree_state TEXT NOT NULL,
    source_sha256 TEXT NOT NULL CHECK (length(source_sha256) = 64),
    source_size_bytes INTEGER NOT NULL CHECK (source_size_bytes >= 0),
    calculation_rows INTEGER NOT NULL CHECK (calculation_rows >= 0),
    declared_calculation_rows INTEGER,
    declared_source_counts_json TEXT NOT NULL,
    observed_source_counts_json TEXT NOT NULL,
    source_metadata_json TEXT NOT NULL,
    readme_calculation_count INTEGER NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE calculation_record (
    variant_id TEXT NOT NULL REFERENCES source_variant(variant_id),
    calc_id TEXT NOT NULL,
    source_label TEXT,
    directory_locator TEXT,
    pathway_label TEXT,
    parent_calc_id TEXT,
    n_atoms INTEGER,
    cell_json TEXT,
    metadata_json TEXT NOT NULL,
    qe_version TEXT,
    n_images INTEGER,
    string_method TEXT,
    optimizer_scheme TEXT,
    climbing_image_scheme TEXT,
    path_threshold_ev_ang REAL,
    spring_k_max REAL,
    spring_k_min REAL,
    dft_params_json TEXT NOT NULL,
    is_converged INTEGER CHECK (is_converged IS NULL OR is_converged IN (0,1)),
    iterations_completed INTEGER,
    iterations_max INTEGER,
    final_max_error_ev_ang REAL,
    convergence_ratio REAL,
    stopped_reason TEXT,
    has_scf_warning INTEGER CHECK (has_scf_warning IS NULL OR has_scf_warning IN (0,1)),
    e_forward_final_ev REAL,
    e_reverse_final_ev REAL,
    e_forward_initial_ev REAL,
    e_reverse_initial_ev REAL,
    n_image_records INTEGER,
    n_iteration_records INTEGER,
    missing_inputs_json TEXT NOT NULL,
    file_registry_json TEXT NOT NULL,
    input_reconstruction_json TEXT NOT NULL,
    full_record_sha256 TEXT NOT NULL CHECK (length(full_record_sha256) = 64),
    PRIMARY KEY (variant_id, calc_id)
);

CREATE TABLE record_comparison (
    comparison_id INTEGER PRIMARY KEY,
    baseline_variant_id TEXT NOT NULL,
    compared_variant_id TEXT NOT NULL,
    calc_id TEXT NOT NULL,
    records_equal INTEGER NOT NULL CHECK (records_equal IN (0,1)),
    baseline_record_sha256 TEXT,
    compared_record_sha256 TEXT,
    changed_fields_json TEXT NOT NULL,
    FOREIGN KEY (baseline_variant_id, calc_id)
        REFERENCES calculation_record(variant_id, calc_id),
    FOREIGN KEY (compared_variant_id, calc_id)
        REFERENCES calculation_record(variant_id, calc_id),
    UNIQUE (baseline_variant_id, compared_variant_id, calc_id)
);

CREATE TABLE record_field_difference (
    baseline_variant_id TEXT NOT NULL,
    compared_variant_id TEXT NOT NULL,
    calc_id TEXT NOT NULL,
    field_path TEXT NOT NULL,
    baseline_value_json TEXT NOT NULL,
    compared_value_json TEXT NOT NULL,
    PRIMARY KEY (baseline_variant_id, compared_variant_id, calc_id, field_path),
    FOREIGN KEY (baseline_variant_id, calc_id)
        REFERENCES calculation_record(variant_id, calc_id),
    FOREIGN KEY (compared_variant_id, calc_id)
        REFERENCES calculation_record(variant_id, calc_id)
);

CREATE TABLE source_metadata_difference (
    baseline_variant_id TEXT NOT NULL REFERENCES source_variant(variant_id),
    compared_variant_id TEXT NOT NULL REFERENCES source_variant(variant_id),
    field_path TEXT NOT NULL,
    baseline_value_json TEXT NOT NULL,
    compared_value_json TEXT NOT NULL,
    PRIMARY KEY (baseline_variant_id, compared_variant_id, field_path)
);

CREATE TABLE input_locator (
    locator_id INTEGER PRIMARY KEY,
    variant_id TEXT NOT NULL,
    calc_id TEXT NOT NULL,
    locator_role TEXT NOT NULL,
    locator_path TEXT,
    declared_missing INTEGER NOT NULL CHECK (declared_missing IN (0,1)),
    observed_status TEXT NOT NULL CHECK (observed_status IN (
        'DECLARED_MISSING','NOT_RECORDED','NOT_CHECKED','EXACT_HASH_MATCH',
        'PLANNED_TARGET_NOT_VERIFIED','RECONSTRUCTION_HASH_CAPTURED')),
    note TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (variant_id, calc_id)
        REFERENCES calculation_record(variant_id, calc_id),
    UNIQUE (variant_id, calc_id, locator_role)
);

CREATE TABLE r1_qe_artifact (
    artifact_id INTEGER PRIMARY KEY,
    calc_id TEXT NOT NULL,
    artifact_role TEXT NOT NULL,
    rockfish_source_path TEXT NOT NULL UNIQUE,
    rockfish_source_sha256 TEXT NOT NULL CHECK (length(rockfish_source_sha256) = 64),
    rockfish_source_size_bytes INTEGER NOT NULL CHECK (rockfish_source_size_bytes >= 0),
    migrationbench_relative_path TEXT NOT NULL UNIQUE,
    migrationbench_sha256 TEXT NOT NULL CHECK (length(migrationbench_sha256) = 64),
    migrationbench_size_bytes INTEGER NOT NULL CHECK (migrationbench_size_bytes >= 0),
    migrationbench_commit TEXT NOT NULL,
    observed_utc TEXT NOT NULL,
    identity_status TEXT NOT NULL CHECK (identity_status IN ('EXACT_SHA256_MATCH','MISMATCH')),
    scientific_validation TEXT NOT NULL DEFAULT 'NOT_ASSESSED'
        CHECK (scientific_validation = 'NOT_ASSESSED'),
    note TEXT NOT NULL DEFAULT ''
);

CREATE TABLE r1_qe_identity_bridge (
    variant_id TEXT NOT NULL,
    calc_id TEXT NOT NULL,
    artifact_id INTEGER NOT NULL REFERENCES r1_qe_artifact(artifact_id),
    source_json_sha256 TEXT NOT NULL CHECK (length(source_json_sha256) = 64),
    claim_id TEXT NOT NULL,
    manuscript_target TEXT NOT NULL,
    artifact_pointer TEXT NOT NULL,
    registry_status TEXT NOT NULL,
    reproduction_status TEXT NOT NULL,
    lineage_status TEXT NOT NULL,
    link_scope TEXT NOT NULL DEFAULT 'SOURCE_SET_TO_TABLE_ITEM',
    identity_basis TEXT NOT NULL CHECK (identity_basis = 'SOURCE_PATH_AND_SHA256'),
    scientific_validation TEXT NOT NULL DEFAULT 'NOT_ASSESSED'
        CHECK (scientific_validation = 'NOT_ASSESSED'),
    PRIMARY KEY (variant_id, calc_id, artifact_id),
    FOREIGN KEY (variant_id, calc_id)
        REFERENCES calculation_record(variant_id, calc_id)
);

CREATE TABLE reconstruction_artifact (
    calc_id TEXT PRIMARY KEY,
    actual_scratch16_path TEXT NOT NULL,
    sha256 TEXT NOT NULL CHECK (length(sha256) = 64),
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    intended_data_target TEXT NOT NULL,
    manifest_path TEXT NOT NULL,
    manifest_sha256 TEXT NOT NULL CHECK (length(manifest_sha256) = 64),
    status TEXT NOT NULL DEFAULT 'RECONSTRUCTION'
        CHECK (status = 'RECONSTRUCTION'),
    exact_historical_parity INTEGER NOT NULL DEFAULT 0
        CHECK (exact_historical_parity = 0),
    note TEXT NOT NULL DEFAULT ''
);

CREATE TABLE reconciliation_note (
    note_id TEXT PRIMARY KEY,
    subject TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('UNRESOLVED','DOCUMENTED','VERIFIED')),
    evidence_json TEXT NOT NULL,
    note TEXT NOT NULL
);

CREATE INDEX idx_calculation_record_source ON calculation_record(variant_id, source_label);
CREATE INDEX idx_calculation_record_status ON calculation_record(variant_id, is_converged, stopped_reason);
CREATE INDEX idx_input_locator_status ON input_locator(observed_status, locator_role);
