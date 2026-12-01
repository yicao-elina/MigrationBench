-- Standalone schema for LEGACY_PATH_ALIASES.tsv.
-- Historical source paths remain preserved; archive locations are recoverable copies.
CREATE TABLE legacy_path_alias (
  alias_id TEXT PRIMARY KEY,
  artifact_role TEXT NOT NULL,
  legacy_path_alias TEXT NOT NULL,
  hardlink_peer_path TEXT NOT NULL,
  archive_host TEXT NOT NULL,
  archive_uri TEXT NOT NULL CHECK (archive_uri LIKE 'file:///%'),
  archive_relative_path TEXT NOT NULL,
  byte_size INTEGER NOT NULL CHECK (byte_size >= 0),
  sha256 TEXT NOT NULL CHECK (length(sha256) = 64),
  source_device INTEGER NOT NULL,
  source_inode INTEGER NOT NULL,
  hardlink_peer_device INTEGER NOT NULL,
  hardlink_peer_inode INTEGER NOT NULL,
  archive_device INTEGER NOT NULL,
  archive_inode INTEGER NOT NULL,
  captured_utc TEXT NOT NULL,
  referenced_archive_manifest_path TEXT NOT NULL,
  referenced_archive_manifest_sha256 TEXT NOT NULL CHECK (length(referenced_archive_manifest_sha256) = 64),
  alias_relation TEXT NOT NULL CHECK (alias_relation = 'HARDLINK_PEER_PLUS_VERIFIED_ARCHIVE_COPY'),
  source_path_status TEXT NOT NULL CHECK (source_path_status = 'HISTORICAL_PRESERVED'),
  hash_verification_status TEXT NOT NULL
);

CREATE INDEX legacy_path_alias_sha256_idx ON legacy_path_alias(sha256);
CREATE INDEX legacy_path_alias_legacy_path_idx ON legacy_path_alias(legacy_path_alias);
