-- Run against provenance_catalog_20261130_r17.sqlite.
-- Returns preserved local deltas plus exact source paths under the authorized
-- /data/pclancy3/yi scope and two previously archived refresh files.
SELECT
    a.project_id,
    a.artifact_key,
    a.artifact_kind,
    a.semantic_role,
    a.owner_status,
    a.scientific_status,
    a.sha256,
    a.byte_size,
    sr.scoped_path || '/' || sp.relative_path AS archived_or_source_path,
    al.first_verified_utc,
    al.last_verified_utc,
    a.notes
FROM artifact AS a
JOIN artifact_location AS al ON al.artifact_id = a.artifact_id
JOIN storage_path AS sp ON sp.path_id = al.path_id
JOIN storage_root AS sr ON sr.root_id = sp.root_id
WHERE (sp.root_id = 'RF-SCRATCH16-YI'
       AND (sp.relative_path LIKE
               'MigrationBench_data_archive/legacy_worktree_deltas_20261130/%'
            OR sp.relative_path LIKE
               'MigrationBench_data_archive/storage_audits/data_pclancy3_yi_refresh_20261125/%'))
   OR (sp.root_id = 'RF-DATA-YI'
       AND sp.relative_path LIKE
           'flare-data/1-Cr-Sb2Te3/4.md/md_path_search/%')
ORDER BY sp.root_id, sp.relative_path, a.sha256;

-- Immutable JSONL manifests describe exact hashes and source comparisons.
SELECT source_key, source_path, registry_kind, sha256, captured_utc,
       immutable_snapshot, authority_note, notes
FROM registry_source
WHERE source_key LIKE 'MB-LEGACY-WORKTREE-DELTA-20261130-%'
   OR source_key = 'MB-CANONICAL-CONSOLIDATION-FIG1-R06-RERUN-20261130'
ORDER BY source_key;
