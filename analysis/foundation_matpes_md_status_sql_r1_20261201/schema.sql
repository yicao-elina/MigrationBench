PRAGMA foreign_keys = ON;

CREATE TABLE audit_snapshot (
  snapshot_id TEXT PRIMARY KEY,
  captured_utc TEXT NOT NULL,
  acceptance_status TEXT NOT NULL,
  audit_disposition TEXT NOT NULL,
  project_root TEXT NOT NULL,
  archive_root TEXT NOT NULL,
  target_step INTEGER NOT NULL,
  reached_step INTEGER NOT NULL,
  expected_frames INTEGER NOT NULL,
  r1_audit_frames INTEGER NOT NULL,
  r1_audit_last_step INTEGER NOT NULL,
  r1_audit_target_gate TEXT NOT NULL,
  notes TEXT NOT NULL
);

CREATE TABLE source_snapshot (
  source_id TEXT PRIMARY KEY,
  source_path TEXT NOT NULL,
  source_sha256 TEXT NOT NULL,
  source_role TEXT NOT NULL
);

CREATE TABLE scheduler_job (
  job_id TEXT PRIMARY KEY,
  job_name TEXT NOT NULL,
  state TEXT NOT NULL,
  exit_code TEXT NOT NULL,
  started TEXT NOT NULL,
  ended TEXT NOT NULL,
  snapshot_id TEXT NOT NULL REFERENCES audit_snapshot(snapshot_id)
);

CREATE TABLE asset (
  asset_id TEXT PRIMARY KEY,
  asset_kind TEXT NOT NULL,
  path TEXT NOT NULL,
  bytes INTEGER,
  sha256 TEXT,
  exists_at_capture INTEGER NOT NULL CHECK (exists_at_capture IN (0,1)),
  first_step INTEGER,
  last_step INTEGER,
  frames INTEGER,
  fields_observed TEXT,
  status TEXT NOT NULL,
  snapshot_id TEXT NOT NULL REFERENCES audit_snapshot(snapshot_id)
);

CREATE TABLE metric_segment (
  metric_id TEXT PRIMARY KEY,
  path TEXT NOT NULL,
  bytes INTEGER,
  sha256 TEXT,
  exists_at_capture INTEGER NOT NULL CHECK (exists_at_capture IN (0,1)),
  rows INTEGER NOT NULL,
  unique_steps INTEGER,
  first_step INTEGER,
  last_step INTEGER,
  max_force_ev_a REAL,
  status TEXT NOT NULL,
  snapshot_id TEXT NOT NULL REFERENCES audit_snapshot(snapshot_id)
);

CREATE TABLE evidence_gate (
  gate_id TEXT PRIMARY KEY,
  gate_name TEXT NOT NULL,
  gate_status TEXT NOT NULL,
  evidence TEXT NOT NULL,
  snapshot_id TEXT NOT NULL REFERENCES audit_snapshot(snapshot_id)
);

CREATE INDEX idx_asset_kind ON asset(asset_kind);
CREATE INDEX idx_gate_status ON evidence_gate(gate_status);
