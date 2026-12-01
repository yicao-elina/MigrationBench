-- QS401: all 52 source-cell objects and their TABLE_OBJECT containment anchors.
-- The value is intentionally omitted: values are not keys in this bridge.
SELECT c.table_id,c.registry_panel_id,c.table_row_ordinal,c.table_row_key,
       c.table_column_ordinal,c.table_column_key,c.r4_cell_key,
       c.r4_manuscript_object_id,c.r4_object_key,c.r4_result_id,c.r4_result_key,
       c.r4_source_row_key,c.r4_object_evidence_status,c.r4_object_scientific_status,
       c.r4_result_evidence_status,c.r4_result_scientific_status,c.relation,
       c.parent_matrix_id,c.claim_cell_matrix_id,c.science_assessment,c.attempt_linkage
FROM cell_source_link c
ORDER BY c.table_id,c.table_row_ordinal,c.table_column_ordinal;

-- QS402: explicit scope and key-integrity counts. Expected: 28 + 24; 52 unique;
-- zero claim-cell IDs; zero duplicate row/column keys; zero missing table anchors.
SELECT table_id,count(*) AS source_cells,count(DISTINCT r4_cell_key) AS unique_cell_keys,
       count(DISTINCT r4_source_row_key) AS unique_source_row_keys,
       sum(claim_cell_matrix_id IS NOT NULL) AS cell_claim_ids,
       count(*)-count(DISTINCT table_row_key||char(31)||table_column_key) AS duplicate_row_column_keys,
       sum(parent_matrix_id IS NULL) AS missing_parent_anchors
FROM cell_source_link GROUP BY table_id
UNION ALL
SELECT 'ALL',count(*),count(DISTINCT r4_cell_key),count(DISTINCT r4_source_row_key),
       sum(claim_cell_matrix_id IS NOT NULL),
       count(*)-count(DISTINCT table_id||char(31)||table_row_key||char(31)||table_column_key),
       sum(parent_matrix_id IS NULL)
FROM cell_source_link;

-- QS403: R4 statuses are preserved verbatim; expected S4=28 PROVISIONAL,
-- S5=12 PROVISIONAL and 12 PROVENANCE_PARTIAL. These are not science approvals.
SELECT table_id,r4_object_evidence_status,r4_object_scientific_status,
       r4_result_evidence_status,r4_result_scientific_status,count(*) AS cells,
       science_assessment,attempt_linkage
FROM cell_source_link
GROUP BY table_id,r4_object_evidence_status,r4_object_scientific_status,
         r4_result_evidence_status,r4_result_scientific_status,
         science_assessment,attempt_linkage
ORDER BY table_id,r4_result_scientific_status;

-- QS404: output artifact boundary. Expected S5=12/24 cells with OUTPUT links,
-- six distinct OUTPUT files, and 12/24 without one. S4 has no OUTPUT role.
SELECT c.table_id,count(DISTINCT c.r4_manuscript_object_id) AS total_cells,
       count(DISTINCT CASE WHEN l.artifact_id IS NOT NULL THEN c.r4_manuscript_object_id END) AS cells_with_output,
       count(DISTINCT l.artifact_id) AS distinct_output_artifacts,
       count(DISTINCT CASE WHEN l.artifact_id IS NULL THEN c.r4_manuscript_object_id END) AS cells_without_output
FROM cell_source_link c LEFT JOIN cell_output_artifact_link l USING(r4_manuscript_object_id)
GROUP BY c.table_id ORDER BY c.table_id;

-- QS405: the two source inventory rows and five exact source pins.
SELECT a.table_id,a.matrix_id,a.registry_panel_id,a.source_document,a.source_location,
       a.source_object_id,a.manuscript_sha256,a.claim_lineage_status,a.claim_cell_id
FROM table_object_anchor a ORDER BY a.table_id;
SELECT source_id,source_role,source_path,byte_size,sha256,grain,status_boundary
FROM source_pin ORDER BY source_id;

-- QS406: R4 result-to-run links are absent for this set; expected 0.
-- This does not claim that no Slurm/job evidence exists elsewhere.
SELECT count(DISTINCT c.r4_result_id) AS result_cells,
       count(DISTINCT CASE WHEN c.r4_result_run_link_count>0 THEN c.r4_result_id END) AS result_cells_with_run_link,
       sum(c.r4_result_run_link_count) AS source_run_link_rows
FROM cell_source_link c;

-- QS407: compare keys and source identities only. This is not an acceptance query.
SELECT table_id,table_row_key,table_column_key,r4_cell_key,r4_source_row_key,
       manuscript_source_path,manuscript_table_sha256
FROM cell_source_link
ORDER BY table_id,table_row_ordinal,table_column_ordinal;

-- QS408: exact existing R4 OUTPUT artifact pointers/hashes; no payload is copied here.
SELECT c.table_id,c.table_row_key,c.table_column_key,c.r4_result_key,
       a.artifact_key,a.source_path,a.sha256,a.byte_size,a.availability_status,
       a.scientific_status,l.evidence_status AS output_link_status
FROM cell_source_link c JOIN cell_output_artifact_link l USING(r4_manuscript_object_id)
JOIN output_artifact a USING(artifact_id)
ORDER BY c.table_id,c.table_row_ordinal,c.table_column_ordinal,a.artifact_key;
