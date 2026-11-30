-- Read-only exact lstat rows for the Scratch16 root and its direct children.
-- Run against the immutable 2026-11-30 R2 inventory snapshot.
SELECT relative_path,
       entry_type,
       logical_bytes,
       allocated_bytes,
       uid,
       gid,
       mode_octal,
       link_count,
       mtime_ns,
       top_level_name
FROM inventory_entry
WHERE root_id = 'scratch16_yi'
  AND depth <= 1
ORDER BY depth, relative_path;
