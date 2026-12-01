-- QH22_01: snapshot identity, input inventory, and classification coverage.
SELECT m.*, d.direct_child_directories AS root_direct_child_directories,
       d.direct_regular_files AS root_loose_regular_files,
       d.direct_symlinks AS root_loose_symlinks,
       d.direct_special_entries AS root_loose_special_entries,
       d.direct_logical_bytes AS root_loose_logical_bytes,
       d.recursive_logical_bytes AS full_root_logical_bytes
FROM snapshot_metadata AS m
JOIN directory_entry AS d ON d.relative_path = '.';

-- QH22_02: direct children and recursive counts/sizes. Nested names are not emitted.
SELECT top.relative_path,c.navigation_group,c.label_basis,c.label_note,
       c.label_scope,c.project_identity_status,c.campaign_identity_status,
       c.science_provenance_status,top.direct_child_directories,
       sum(all_dirs.direct_child_directories) AS nested_real_directories,
       count(all_dirs.relative_path) AS directory_rows_in_tree,
       top.direct_regular_files,sum(all_dirs.direct_regular_files) AS recursive_regular_files,
       top.direct_symlinks,sum(all_dirs.direct_symlinks) AS recursive_symlinks_not_followed,
       top.direct_special_entries,sum(all_dirs.direct_special_entries) AS recursive_special_entries,
       top.direct_logical_bytes,top.recursive_logical_bytes,
       top.recursive_non_directory_allocated_bytes
FROM directory_entry AS top
JOIN top_level_navigation_label AS c ON c.relative_path=top.relative_path
JOIN directory_entry AS all_dirs ON all_dirs.top_level_path=top.relative_path
WHERE top.depth=1
GROUP BY top.relative_path,c.navigation_group,c.label_basis,c.label_note,
         c.label_scope,c.project_identity_status,c.campaign_identity_status,
         c.science_provenance_status,top.direct_child_directories,
         top.direct_regular_files,top.direct_symlinks,top.direct_special_entries,
         top.direct_logical_bytes,top.recursive_logical_bytes,
         top.recursive_non_directory_allocated_bytes
ORDER BY top.recursive_logical_bytes DESC,top.relative_path;

-- QH22_03: folder family totals. Groups are navigation labels, not project identity.
SELECT c.navigation_group, count(*) AS direct_child_directories,
       sum(d.recursive_logical_bytes) AS recursive_logical_bytes,
       sum(d.recursive_non_directory_allocated_bytes) AS recursive_non_directory_allocated_bytes
FROM directory_entry AS d
JOIN top_level_navigation_label AS c ON c.relative_path = d.relative_path
WHERE d.depth = 1
GROUP BY c.navigation_group
ORDER BY recursive_logical_bytes DESC, c.navigation_group;

-- QH22_04: every directory and its top-level navigation label; no scientific status implied.
SELECT relative_path, parent_path, depth, top_level_path, navigation_group,
       label_basis, label_note, label_scope, project_identity_status,
       campaign_identity_status, science_provenance_status,
       direct_child_directories, direct_regular_files, direct_symlinks,
       direct_special_entries, direct_logical_bytes, direct_non_directory_allocated_bytes,
       recursive_logical_bytes, recursive_non_directory_allocated_bytes
FROM v_scratch16_directory_tree
ORDER BY relative_path;

-- QH22_05: one top-level directory and all nested directories. Bind ? to its relative path.
SELECT relative_path, parent_path, depth, navigation_group, label_basis, label_note,
       direct_child_directories, direct_regular_files, direct_symlinks,
       direct_special_entries, direct_logical_bytes, direct_non_directory_allocated_bytes,
       recursive_logical_bytes, recursive_non_directory_allocated_bytes
FROM v_scratch16_directory_tree
WHERE top_level_path = ?
ORDER BY relative_path;

-- QH22_06: ensure every direct-child directory has one navigation label.
SELECT d.relative_path
FROM directory_entry AS d
LEFT JOIN top_level_navigation_label AS c ON c.relative_path = d.relative_path
WHERE d.depth = 1 AND c.relative_path IS NULL
ORDER BY d.relative_path;
