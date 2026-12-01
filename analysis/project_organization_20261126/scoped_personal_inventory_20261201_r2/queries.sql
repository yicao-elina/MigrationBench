-- QSR01: owner-root totals and traversal state.
SELECT r.root_id, r.root_path, r.file_count, r.directory_count, r.symlink_count,
       r.error_count, r.logical_bytes, r.allocated_path_sum_bytes,
       r.allocated_unique_inode_bytes
FROM inventory_root AS r
ORDER BY r.root_id;

-- QSR02: first-level project/campaign/archive sizes under Scratch16.
SELECT top_level_name,
       SUM(entry_type='FILE') AS file_paths,
       SUM(entry_type='DIR') AS directory_paths,
       SUM(entry_type='SYMLINK') AS symlink_paths,
       SUM(logical_bytes) AS logical_bytes,
       SUM(COALESCE(allocated_bytes,0)) AS allocated_path_sum_bytes
FROM inventory_entry
WHERE root_id='scratch16_yi'
GROUP BY top_level_name
ORDER BY logical_bytes DESC, top_level_name;

-- QSR03: immediate child rollups for selected large campaign/archive roots.
WITH paths AS (
  SELECT top_level_name, relative_path, entry_type, logical_bytes, allocated_bytes,
         substr(relative_path, length(top_level_name)+2) AS tail
  FROM inventory_entry
  WHERE root_id='scratch16_yi'
), child AS (
  SELECT top_level_name,
         CASE WHEN instr(tail,'/')=0 THEN tail
              ELSE substr(tail,1,instr(tail,'/')-1) END AS child_name,
         entry_type, logical_bytes, allocated_bytes
  FROM paths
  WHERE tail<>''
)
SELECT top_level_name, child_name,
       SUM(entry_type='FILE') AS file_paths,
       SUM(entry_type='DIR') AS directory_paths,
       SUM(logical_bytes) AS logical_bytes,
       SUM(COALESCE(allocated_bytes,0)) AS allocated_path_sum_bytes
FROM child
WHERE top_level_name IN (
  'cross_element_generalization_seeds_20261004',
  'cross_element_generalization_final_20261004',
  'dualx_al_20261129', 'intercalation_switch_audit_20261130',
  'MigrationBench_data_archive', 'X-FORCE_data_archive'
)
GROUP BY top_level_name, child_name
ORDER BY top_level_name, logical_bytes DESC;

-- QSR04: largest regular files, metadata only, no content hash.
SELECT relative_path, logical_bytes, allocated_bytes, link_count, mode_octal, mtime_ns
FROM inventory_entry
WHERE root_id='scratch16_yi' AND entry_type='FILE'
ORDER BY logical_bytes DESC, relative_path
LIMIT 100;

-- QSR05: traversal errors, expected to return no rows for this snapshot.
SELECT root_id, path, error_class, error_message
FROM inventory_error
ORDER BY root_id, path;
