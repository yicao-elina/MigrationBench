-- Snapshot counts by authorized root
SELECT s.root_path, COUNT(*) AS entries,
       SUM(e.entry_type='file') AS files,
       SUM(e.entry_type='directory') AS directories,
       SUM(e.entry_type='symlink') AS symlinks,
       SUM(CASE WHEN e.entry_type='file' THEN e.size_bytes ELSE 0 END) AS logical_file_path_sum_bytes
FROM snapshot s JOIN entry e USING(snapshot_id)
GROUP BY s.root_path ORDER BY s.root_path;

-- Large regular files for review; size is not a deletion signal
SELECT s.root_path,e.path,e.size_bytes,e.allocated_bytes,e.mtime_ns,e.uid,e.gid
FROM entry e JOIN snapshot s USING(snapshot_id)
WHERE e.entry_type='file' AND e.size_bytes >= 104857600
ORDER BY e.size_bytes DESC;

-- First-level directory rollup under each exact root (snapshot path groups)
WITH relative_paths AS (
  SELECT s.root_path,e.entry_type,e.size_bytes,
         substr(e.path,length(s.root_path)+2) AS relative_path
  FROM entry e JOIN snapshot s USING(snapshot_id)
), grouped AS (
  SELECT root_path,
         CASE WHEN instr(relative_path,'/')=0 THEN '.'
              ELSE substr(relative_path,1,instr(relative_path,'/')-1) END AS first_level,
         entry_type,size_bytes
  FROM relative_paths
)
SELECT root_path,first_level,
       SUM(entry_type='file') AS files,
       SUM(entry_type='directory') AS directories,
       SUM(entry_type='symlink') AS symlinks,
       SUM(CASE WHEN entry_type='file' THEN size_bytes ELSE 0 END) AS logical_file_bytes
FROM grouped
GROUP BY root_path,first_level
ORDER BY root_path,logical_file_bytes DESC,first_level;

-- Strict Quantum ESPRESSO-style WFC/mixing basenames
SELECT s.root_path,e.path,e.size_bytes,e.mtime_ns
FROM entry e JOIN snapshot s USING(snapshot_id)
WHERE e.entry_type='file' AND (
  (lower(e.basename) LIKE 'wfc%.dat' AND length(e.basename)>7 AND
   substr(lower(e.basename),4,length(e.basename)-7) NOT GLOB '*[^0-9]*') OR
  lower(e.basename) = '.wfc' OR
  (lower(e.basename) LIKE '.mix%' AND length(e.basename)>4 AND
   substr(lower(e.basename),5) NOT GLOB '*[^0-9]*')
)
ORDER BY s.root_path,e.path;

-- Potential hardlink groups within each root snapshot (inspect before interpreting)
SELECT s.root_path,e.device,e.inode,COUNT(*) AS paths,
       SUM(e.size_bytes) AS logical_path_sum_bytes,MAX(e.size_bytes) AS inode_size_bytes
FROM entry e JOIN snapshot s USING(snapshot_id)
WHERE e.entry_type='file'
GROUP BY s.root_path,e.device,e.inode HAVING COUNT(*)>1
ORDER BY paths DESC,logical_path_sum_bytes DESC;

-- Dated queue overlap receipt (workdir scope only)
SELECT * FROM queue_snapshot ORDER BY captured_utc;
