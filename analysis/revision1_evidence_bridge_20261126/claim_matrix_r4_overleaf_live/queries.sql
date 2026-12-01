-- QOL01: Exact captured source commits and path prefixes.
SELECT source_id, source_role, commit_oid, commit_time_utc, tree_prefix, file_count
FROM source_version ORDER BY source_id;

-- QOL02: Relative-path comparison totals. Blob OIDs identify exact Git content.
SELECT comparison_status, path_count, submitted_bytes, overleaf_bytes
FROM v_comparison_summary ORDER BY comparison_status;

-- QOL03: Changed or absent files; no scientific acceptance is inferred.
SELECT relative_path, comparison_status, submitted_blob_oid, submitted_size_bytes,
       overleaf_blob_oid, overleaf_size_bytes
FROM file_comparison
WHERE comparison_status <> 'IDENTICAL'
ORDER BY comparison_status, relative_path;

-- QOL04: Manuscript source files and the only changed paper figure.
SELECT relative_path, comparison_status, submitted_blob_oid, submitted_size_bytes,
       overleaf_blob_oid, overleaf_size_bytes
FROM file_comparison
WHERE relative_path IN (
  'sn-article-final.tex', 'sn-article-SI.tex', 'response_to_reviewers.tex',
  'figures/main/fig5_NEB_main_figure (2).pdf'
)
ORDER BY relative_path;

-- QOL05: Submitted-only evidence and release assets, grouped by folder.
SELECT substr(relative_path, 1, instr(relative_path || '/', '/') - 1) AS first_folder,
       COUNT(*) AS path_count, SUM(submitted_size_bytes) AS submitted_bytes
FROM file_comparison
WHERE comparison_status = 'SUBMITTED_ONLY'
GROUP BY first_folder ORDER BY submitted_bytes DESC;
