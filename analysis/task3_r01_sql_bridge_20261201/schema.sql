PRAGMA foreign_keys = ON;
PRAGMA application_id = 1297303633;
PRAGMA user_version = 1;

CREATE TABLE snapshot_metadata (
    metadata_key TEXT PRIMARY KEY,
    metadata_value TEXT NOT NULL
);

CREATE TABLE path_root (
    root_id TEXT PRIMARY KEY,
    root_kind TEXT NOT NULL,
    remote_root TEXT NOT NULL,
    portability_note TEXT NOT NULL
);

CREATE TABLE source_file (
    source_id TEXT PRIMARY KEY,
    source_role TEXT NOT NULL,
    package_relative_path TEXT NOT NULL UNIQUE,
    archive_root_id TEXT NOT NULL REFERENCES path_root(root_id),
    archive_relative_path TEXT NOT NULL,
    byte_size INTEGER NOT NULL,
    sha256 TEXT NOT NULL CHECK(length(sha256)=64),
    rockfish_sha256 TEXT CHECK(rockfish_sha256 IS NULL OR length(rockfish_sha256)=64),
    release_manifest_declared_sha256 TEXT,
    release_manifest_hash_match INTEGER CHECK(release_manifest_hash_match IN (0,1)),
    rockfish_hash_verified INTEGER NOT NULL CHECK(rockfish_hash_verified IN (0,1)),
    verification_scope TEXT NOT NULL
);

CREATE TABLE model_checkpoint (
    model_id TEXT PRIMARY KEY,
    model_family TEXT,
    model_label TEXT,
    model_path_root_id TEXT REFERENCES path_root(root_id),
    model_path_relative TEXT,
    checkpoint_sha256 TEXT NOT NULL CHECK(length(checkpoint_sha256)=64),
    model_head TEXT,
    training_seed TEXT,
    seed_semantics TEXT,
    checkpoint_hash_status TEXT NOT NULL,
    UNIQUE(model_id, checkpoint_sha256)
);

CREATE TABLE evaluation_attempt (
    attempt_key TEXT PRIMARY KEY,
    source_record_id TEXT NOT NULL UNIQUE,
    campaign_id TEXT NOT NULL,
    job_id TEXT,
    attempt_uuid TEXT,
    attempt_locator TEXT,
    attempt_locator_status TEXT NOT NULL,
    run_root_relative TEXT,
    runner_sha256 TEXT,
    environment_manifest_relative TEXT,
    retry_parent TEXT,
    raw_row_json TEXT NOT NULL
);

CREATE TABLE result_record (
    record_id TEXT PRIMARY KEY,
    source_row_number INTEGER NOT NULL UNIQUE,
    source_record_sha256 TEXT NOT NULL CHECK(length(source_record_sha256)=64),
    attempt_key TEXT NOT NULL UNIQUE REFERENCES evaluation_attempt(attempt_key),
    model_id TEXT NOT NULL REFERENCES model_checkpoint(model_id),
    scope_tier TEXT NOT NULL,
    system_id TEXT,
    system_family TEXT,
    atom_count INTEGER,
    path_id TEXT NOT NULL,
    path_class TEXT,
    image_count INTEGER,
    observable TEXT NOT NULL,
    initialization_method TEXT NOT NULL,
    operator_group TEXT NOT NULL CHECK(operator_group IN ('FIXED','SELF','MIC')),
    initialization_source TEXT,
    endpoint_policy TEXT,
    leakage_gate TEXT,
    dft_reference_id TEXT,
    dft_reference_status TEXT,
    endpoint_hashes_raw TEXT,
    path_geometry_sha256 TEXT,
    cell_sha256 TEXT,
    pbc TEXT,
    source_template_root_id TEXT REFERENCES path_root(root_id),
    source_template_relative TEXT,
    input_hashes_raw TEXT,
    optimizer_converged TEXT,
    target_model_convergence TEXT,
    final_max_internal_neb_force_eV_A REAL,
    final_max_neb_residual_eV_A REAL,
    forward_barrier_eV REAL,
    reverse_barrier_eV REAL,
    barrier_proxy_eV REAL,
    profile_root_id TEXT REFERENCES path_root(root_id),
    profile_relative_path TEXT,
    profile_table_coverage TEXT NOT NULL,
    convergence_trace_root_id TEXT REFERENCES path_root(root_id),
    convergence_trace_relative_path TEXT,
    trajectory_sha256 TEXT,
    provenance_status TEXT NOT NULL,
    scientific_status TEXT NOT NULL,
    publication_status TEXT NOT NULL,
    failure_class TEXT,
    declared_figure_refs TEXT,
    declared_claim_refs TEXT,
    raw_row_json TEXT NOT NULL
);

CREATE TABLE image_profile (
    record_id TEXT NOT NULL REFERENCES result_record(record_id),
    image_index INTEGER NOT NULL,
    path_id TEXT NOT NULL,
    path_class TEXT,
    model_id TEXT NOT NULL REFERENCES model_checkpoint(model_id),
    observable TEXT NOT NULL,
    initialization_method TEXT NOT NULL,
    energy_eV REAL,
    relative_energy_eV REAL,
    fmax_eV_A REAL,
    true_force_fmax_eV_A REAL,
    neb_force_fmax_eV_A REAL,
    neb_residual_eV_A REAL,
    is_endpoint TEXT,
    profile_source_root_id TEXT REFERENCES path_root(root_id),
    profile_source_relative TEXT,
    raw_row_json TEXT NOT NULL,
    PRIMARY KEY(record_id, image_index)
);

CREATE TABLE result_input_hash (
    record_id TEXT NOT NULL REFERENCES result_record(record_id),
    input_ordinal INTEGER NOT NULL,
    input_sha256 TEXT NOT NULL CHECK(length(input_sha256)=64),
    hash_status TEXT NOT NULL,
    PRIMARY KEY(record_id, input_ordinal)
);

CREATE TABLE result_endpoint_hash (
    record_id TEXT NOT NULL REFERENCES result_record(record_id),
    endpoint_ordinal INTEGER NOT NULL,
    endpoint_sha256 TEXT NOT NULL CHECK(length(endpoint_sha256)=64),
    hash_status TEXT NOT NULL,
    PRIMARY KEY(record_id, endpoint_ordinal)
);

CREATE TABLE release_artifact (
    release_artifact_id INTEGER PRIMARY KEY,
    release_manifest_source_id TEXT NOT NULL REFERENCES source_file(source_id),
    archive_root_id TEXT REFERENCES path_root(root_id),
    archive_relative_path TEXT,
    source_path_text TEXT NOT NULL,
    declared_exists INTEGER NOT NULL CHECK(declared_exists IN (0,1)),
    declared_sha256 TEXT,
    path_portability_status TEXT NOT NULL,
    raw_manifest_entry_json TEXT NOT NULL
);

CREATE TABLE figure_manifest (
    figure_id TEXT PRIMARY KEY,
    figure_name TEXT NOT NULL,
    manifest_source_id TEXT NOT NULL REFERENCES source_file(source_id),
    status TEXT NOT NULL,
    claim_boundary TEXT NOT NULL,
    grammar TEXT,
    declared_model_count INTEGER,
    raw_manifest_json TEXT NOT NULL
);

CREATE TABLE figure_manifest_dimension (
    figure_id TEXT NOT NULL REFERENCES figure_manifest(figure_id),
    dimension_type TEXT NOT NULL CHECK(dimension_type IN ('MODEL','PATH','OBSERVABLE')),
    dimension_value TEXT NOT NULL,
    dimension_order INTEGER,
    PRIMARY KEY(figure_id, dimension_type, dimension_value)
);

CREATE TABLE figure_input (
    figure_id TEXT NOT NULL REFERENCES figure_manifest(figure_id),
    source_id TEXT NOT NULL REFERENCES source_file(source_id),
    input_role TEXT NOT NULL,
    input_sha256 TEXT NOT NULL CHECK(length(input_sha256)=64),
    PRIMARY KEY(figure_id, input_role)
);

CREATE TABLE figure_output (
    figure_id TEXT NOT NULL REFERENCES figure_manifest(figure_id),
    output_role TEXT NOT NULL,
    archive_root_id TEXT NOT NULL REFERENCES path_root(root_id),
    archive_relative_path TEXT NOT NULL,
    declared_sha256 TEXT NOT NULL CHECK(length(declared_sha256)=64),
    byte_content_copied INTEGER NOT NULL DEFAULT 0 CHECK(byte_content_copied=0),
    hash_verification_status TEXT NOT NULL,
    PRIMARY KEY(figure_id, output_role)
);

CREATE TABLE result_figure_scope_link (
    record_id TEXT NOT NULL REFERENCES result_record(record_id),
    figure_id TEXT NOT NULL REFERENCES figure_manifest(figure_id),
    link_status TEXT NOT NULL,
    link_basis TEXT NOT NULL,
    exact_figure_cell_id TEXT,
    PRIMARY KEY(record_id, figure_id)
);

CREATE TABLE claim_reference (
    claim_id TEXT PRIMARY KEY,
    claim_text_status TEXT NOT NULL,
    claim_source_note TEXT NOT NULL
);

CREATE TABLE result_claim_link (
    record_id TEXT NOT NULL REFERENCES result_record(record_id),
    claim_id TEXT NOT NULL REFERENCES claim_reference(claim_id),
    link_status TEXT NOT NULL,
    source_field TEXT NOT NULL,
    PRIMARY KEY(record_id, claim_id)
);

CREATE TABLE artifact_pointer (
    pointer_id INTEGER PRIMARY KEY,
    record_id TEXT NOT NULL REFERENCES result_record(record_id),
    artifact_role TEXT NOT NULL,
    archive_root_id TEXT REFERENCES path_root(root_id),
    archive_relative_path TEXT,
    declared_sha256 TEXT,
    path_status TEXT NOT NULL,
    content_copied INTEGER NOT NULL DEFAULT 0 CHECK(content_copied=0),
    note TEXT NOT NULL
);

CREATE INDEX idx_result_model_path_observable ON result_record(model_id, path_id, observable, initialization_method);
CREATE INDEX idx_result_status ON result_record(scientific_status, publication_status, provenance_status);
CREATE INDEX idx_attempt_job ON evaluation_attempt(job_id);
CREATE INDEX idx_profile_record ON image_profile(record_id, image_index);
CREATE INDEX idx_pointer_role ON artifact_pointer(artifact_role, path_status);
CREATE INDEX idx_claim_link_id ON result_claim_link(claim_id);

CREATE VIEW v_result_evidence AS
SELECT r.record_id, r.scope_tier, r.system_id, r.system_family, r.atom_count,
       r.model_id, m.model_family, m.model_label, m.checkpoint_sha256,
       r.path_id, r.path_class, r.observable, r.initialization_method,
       r.operator_group, r.dft_reference_status,
       a.job_id, a.attempt_uuid, a.attempt_locator, a.attempt_locator_status,
       r.source_template_root_id, r.source_template_relative, r.input_hashes_raw,
       r.scientific_status, r.publication_status, r.provenance_status,
       r.failure_class, r.forward_barrier_eV, r.reverse_barrier_eV,
       r.barrier_proxy_eV, r.profile_table_coverage,
       r.declared_figure_refs, r.declared_claim_refs
FROM result_record r
JOIN model_checkpoint m USING(model_id)
JOIN evaluation_attempt a USING(attempt_key);

CREATE VIEW v_provenance_gaps AS
SELECT record_id, model_id, path_id, observable, initialization_method,
       CASE WHEN a.attempt_uuid IS NULL THEN 'ATTEMPT_UUID_NOT_RECORDED' END AS attempt_gap,
       CASE WHEN trajectory_sha256 IS NULL THEN 'TRAJECTORY_SHA256_NOT_RECORDED' END AS trajectory_gap,
       CASE WHEN path_geometry_sha256 IS NULL THEN 'PATH_GEOMETRY_SHA256_NOT_RECORDED' END AS geometry_gap,
       CASE WHEN declared_figure_refs IS NULL THEN 'ROW_FIGURE_REFS_NOT_DECLARED' END AS figure_gap,
       profile_table_coverage, dft_reference_status,
       scientific_status, publication_status
FROM result_record r
JOIN evaluation_attempt a USING(attempt_key);
