PRAGMA foreign_keys=ON;
CREATE TABLE snapshot (
  snapshot_id TEXT PRIMARY KEY,
  root_path TEXT NOT NULL UNIQUE CHECK(root_path IN ('/data/pclancy3/yi','/scratch4/pclancy3/yi')),
  captured_utc TEXT NOT NULL,
  method TEXT NOT NULL,
  inventory_sha256 TEXT NOT NULL,
  inventory_entries INTEGER NOT NULL,
  scan_errors INTEGER NOT NULL,
  logical_bytes INTEGER NOT NULL,
  allocated_file_bytes INTEGER NOT NULL,
  content_hash_scope TEXT NOT NULL CHECK(content_hash_scope='NONE')
);
CREATE TABLE entry (
  snapshot_id TEXT NOT NULL REFERENCES snapshot(snapshot_id),
  path TEXT NOT NULL,
  entry_type TEXT NOT NULL,
  size_bytes INTEGER NOT NULL,
  allocated_bytes INTEGER NOT NULL,
  uid INTEGER NOT NULL,
  gid INTEGER NOT NULL,
  mode_octal TEXT NOT NULL,
  inode INTEGER NOT NULL,
  device INTEGER NOT NULL,
  nlink INTEGER NOT NULL,
  mtime_ns INTEGER NOT NULL,
  basename TEXT NOT NULL,
  PRIMARY KEY(snapshot_id,path)
);
CREATE INDEX entry_size_idx ON entry(snapshot_id,size_bytes DESC);
CREATE INDEX entry_inode_idx ON entry(snapshot_id,device,inode);
CREATE INDEX entry_type_idx ON entry(snapshot_id,entry_type);
CREATE INDEX entry_owner_idx ON entry(snapshot_id,uid,gid);
CREATE TABLE scan_error (
  snapshot_id TEXT NOT NULL REFERENCES snapshot(snapshot_id),
  path TEXT,
  error TEXT NOT NULL
);
CREATE TABLE queue_snapshot (
  captured_utc TEXT PRIMARY KEY,
  query TEXT NOT NULL,
  owner_job_rows INTEGER NOT NULL,
  workdirs_in_authorized_roots INTEGER NOT NULL,
  scope TEXT NOT NULL,
  deletion_candidates_cleared INTEGER NOT NULL
);
