-- Root-file inventory summary; metadata only, not a scientific result catalog.
SELECT * FROM v_file_status_summary ORDER BY mapping_status;

-- Largest files whose project/run lineage is not fully mapped.
SELECT basename, logical_bytes, mapping_status, disposition
FROM file_observation
WHERE snapshot_id = 'scratch16_root_20261201_r2'
  AND mapping_status <> 'mapped'
ORDER BY logical_bytes DESC
LIMIT 25;

-- Files that remain held because their exact campaign or reference is unclear.
SELECT * FROM v_file_hold_queue;

-- Totals by extension for deciding where structured archive landing zones belong.
SELECT extension, COUNT(*) AS file_count, SUM(logical_bytes) AS logical_bytes
FROM file_observation
WHERE snapshot_id = 'scratch16_root_20261201_r2'
GROUP BY extension
ORDER BY logical_bytes DESC, extension;
