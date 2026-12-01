-- QS301: 24 publication cells joined by their reviewed row/column vocabulary.
SELECT c.matrix_id,c.source_object_id,c.source_location,c.table_row,c.table_col,
       c.observable,c.path_class,c.group_name,c.submitted_value,c.claim_lineage_status,
       l.result_key,l.result_source_row_key,l.r02_source_row_id,l.r02_line,
       l.r02_n_models,l.r02_status,r.r4_evidence_status,r.r4_object_link_status,
       r.r4_scientific_status,r.r4_source_publication_status,
       l.r05_comparison_status,l.r05_source_row_id,
       l.r05_line,l.r05_n_models,l.r05_status,l.link_grain,
       l.scientific_acceptance,l.run_attempt_linkage
FROM publication_cell c JOIN publication_cell_source_link l USING(matrix_id)
JOIN r4_result_pointer r
  ON r.result_key=l.result_key AND r.source_row_key=l.result_source_row_key
ORDER BY c.table_row,c.table_col;

-- QS302: source and comparison counts. These are provenance-link counts, not pass rates.
SELECT r05_comparison_status,count(*) AS cells,
       'SOURCE_COMPARISON_ONLY_NOT_SCIENTIFIC_ACCEPTANCE' AS interpretation
FROM publication_cell_source_link
GROUP BY r05_comparison_status
ORDER BY r05_comparison_status;

-- QS303: exact source pins and their granularity boundaries.
SELECT source_id,source_role,source_path,byte_size,sha256,grain,status_boundary
FROM source_pin ORDER BY source_id;

-- QS304: validate key uniqueness and linkage completeness (all counts should be 24, 0, 0).
SELECT (SELECT count(*) FROM publication_cell) AS cells,
       (SELECT count(DISTINCT matrix_id) FROM publication_cell_source_link) AS linked_cells,
       (SELECT count(*) FROM publication_cell c LEFT JOIN publication_cell_source_link l USING(matrix_id) WHERE l.matrix_id IS NULL) AS missing_links,
       (SELECT count(*) FROM (SELECT observable,path_class,group_name FROM r02_coverage_source_row GROUP BY 1,2,3 HAVING count(*)<>1)) AS nonunique_r02_keys,
       (SELECT count(*) FROM (SELECT observable,path_class,group_name FROM r05_comparison_row GROUP BY 1,2,3 HAVING count(*)<>1)) AS nonunique_r05_keys;
