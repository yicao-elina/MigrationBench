-- QCE10: normalized panel-registry rows and group-summary objects with preserved source statuses.
SELECT object_id,release_id,object_type,figure_id,panel_id,group_id,source_claim_matrix_id,
       source_crosswalk_key,source_status,lineage_status,registry_status,
       reproduction_status,scientific_acceptance,publication_status,mapping_grain,limitation
FROM publication_object
ORDER BY figure_id,panel_id,group_id;

-- QCE11: all evidence links. Filter by object_id for one registry row/group-summary object.
SELECT o.object_id,o.figure_id,o.panel_id,o.group_id,o.source_status,
       l.source_snapshot_id,l.source_role,l.source_row_key,l.source_file_path,
       l.source_line,l.artifact_sha256,l.source_status AS evidence_status,
       l.link_grain,l.run_attempt_linkage,l.notes
FROM publication_object o JOIN evidence_link l USING(object_id)
ORDER BY l.source_role,l.source_snapshot_id,l.source_row_key;

-- QCE12: coverage by figure and status; this is mapping coverage, not science pass rate.
SELECT figure_id,object_type,source_status,lineage_status,count(*) AS objects,
       'MAPPING_COVERAGE_ONLY_SCIENTIFIC_ACCEPTANCE_NOT_ASSESSED' AS interpretation
FROM publication_object
GROUP BY figure_id,object_type,source_status,lineage_status
ORDER BY figure_id,object_type,source_status,lineage_status;

-- QCE13: show Fig. 4 missing profile slots together with coverage/R4 pointers.
SELECT o.object_id,o.panel_id,o.group_id,o.source_status,
       max(CASE WHEN l.source_role='R4_LINEAGE_SUMMARY' THEN l.source_row_key END) AS r4_result_key,
       max(CASE WHEN l.source_role='R05_COVERAGE_ROW' THEN l.source_row_key END) AS r05_coverage_key,
       max(CASE WHEN l.source_role='R05_PROFILE_ROW' THEN l.source_row_key END) AS r05_profile_key,
       max(CASE WHEN l.source_role='R05_PROFILE_ROW' THEN l.source_status END) AS profile_row_status,
       max(CASE WHEN l.source_role='R4_LINEAGE_SUMMARY' THEN l.notes END) AS scientific_boundary
FROM publication_object o JOIN evidence_link l USING(object_id)
WHERE o.figure_id='Fig4' AND o.object_type='FIGURE_GROUP_SUMMARY'
GROUP BY o.object_id,o.panel_id,o.group_id,o.source_status
ORDER BY o.panel_id,o.group_id;

-- QCE14: source pins and scope boundaries for the overlay.
SELECT * FROM snapshot_pin ORDER BY snapshot_id;
