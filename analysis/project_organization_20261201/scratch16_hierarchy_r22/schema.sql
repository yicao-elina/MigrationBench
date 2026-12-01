PRAGMA foreign_keys = ON;

CREATE TABLE snapshot_metadata (
    snapshot_id TEXT PRIMARY KEY,
    derived_utc TEXT NOT NULL,
    source_root TEXT NOT NULL CHECK (source_root = '/scratch16/pclancy3/yi'),
    source_inventory_path TEXT NOT NULL,
    source_inventory_sha256 TEXT NOT NULL CHECK (length(source_inventory_sha256) = 64),
    source_inventory_snapshot_id TEXT NOT NULL,
    source_scan_started_utc TEXT NOT NULL,
    source_scan_finished_utc TEXT NOT NULL,
    source_entry_count INTEGER NOT NULL CHECK (source_entry_count >= 1),
    source_directory_count INTEGER NOT NULL CHECK (source_directory_count >= 1),
    source_root_logical_bytes INTEGER NOT NULL CHECK (source_root_logical_bytes >= 0),
    source_root_file_allocated_path_sum_bytes INTEGER NOT NULL CHECK (source_root_file_allocated_path_sum_bytes >= 0),
    source_root_file_allocated_unique_inode_bytes INTEGER NOT NULL CHECK (source_root_file_allocated_unique_inode_bytes >= 0),
    source_root_non_directory_allocated_bytes INTEGER NOT NULL CHECK (source_root_non_directory_allocated_bytes >= 0),
    directory_rows INTEGER NOT NULL CHECK (directory_rows >= 1),
    max_depth INTEGER NOT NULL CHECK (max_depth >= 1),
    navigation_classification_sha256 TEXT NOT NULL CHECK (length(navigation_classification_sha256) = 64),
    classified_top_level_dirs INTEGER NOT NULL CHECK (classified_top_level_dirs >= 0),
    unclassified_top_level_dirs INTEGER NOT NULL CHECK (unclassified_top_level_dirs >= 0),
    scan_error_count INTEGER NOT NULL CHECK (scan_error_count >= 0),
    source_method TEXT NOT NULL,
    measurement_boundary TEXT NOT NULL
);

CREATE TABLE directory_entry (
    relative_path TEXT NOT NULL,
    parent_path TEXT,
    depth INTEGER NOT NULL CHECK (depth >= 0),
    top_level_path TEXT NOT NULL,
    direct_child_directories INTEGER NOT NULL CHECK (direct_child_directories >= 0),
    direct_regular_files INTEGER NOT NULL CHECK (direct_regular_files >= 0),
    direct_symlinks INTEGER NOT NULL CHECK (direct_symlinks >= 0),
    direct_special_entries INTEGER NOT NULL CHECK (direct_special_entries >= 0),
    direct_logical_bytes INTEGER NOT NULL CHECK (direct_logical_bytes >= 0),
    direct_non_directory_allocated_bytes INTEGER NOT NULL CHECK (direct_non_directory_allocated_bytes >= 0),
    recursive_logical_bytes INTEGER NOT NULL CHECK (recursive_logical_bytes >= 0),
    recursive_non_directory_allocated_bytes INTEGER NOT NULL CHECK (recursive_non_directory_allocated_bytes >= 0),
    PRIMARY KEY (relative_path),
    FOREIGN KEY (parent_path) REFERENCES directory_entry(relative_path)
);

CREATE INDEX directory_entry_by_parent ON directory_entry(parent_path, relative_path);
CREATE INDEX directory_entry_by_depth ON directory_entry(depth, relative_path);
CREATE INDEX directory_entry_by_top_level ON directory_entry(top_level_path, relative_path);

CREATE TABLE top_level_navigation_label (
    relative_path TEXT PRIMARY KEY,
    navigation_group TEXT NOT NULL,
    label_basis TEXT NOT NULL,
    label_note TEXT NOT NULL,
    label_scope TEXT NOT NULL CHECK (label_scope = 'PATH_NAVIGATION_ONLY'),
    project_identity_status TEXT NOT NULL CHECK (project_identity_status = 'NOT_ASSESSED'),
    campaign_identity_status TEXT NOT NULL CHECK (campaign_identity_status = 'NOT_ASSESSED'),
    science_provenance_status TEXT NOT NULL CHECK (science_provenance_status = 'NOT_ASSESSED'),
    classification_source_version TEXT NOT NULL,
    FOREIGN KEY (relative_path) REFERENCES directory_entry(relative_path)
);

CREATE VIEW v_scratch16_directory_tree AS
SELECT d.relative_path, d.parent_path, d.depth, d.top_level_path,
       c.navigation_group, c.label_basis, c.label_note, c.label_scope,
       c.project_identity_status, c.campaign_identity_status,
       c.science_provenance_status, d.direct_child_directories,
       d.direct_regular_files, d.direct_symlinks, d.direct_special_entries,
       d.direct_logical_bytes, d.direct_non_directory_allocated_bytes,
       d.recursive_logical_bytes, d.recursive_non_directory_allocated_bytes
FROM directory_entry AS d
LEFT JOIN top_level_navigation_label AS c
  ON c.relative_path = d.top_level_path;
