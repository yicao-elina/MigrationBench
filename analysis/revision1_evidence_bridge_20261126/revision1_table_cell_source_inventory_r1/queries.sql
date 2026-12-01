-- Q1: All 202 remaining table-cell claims, source mapping rules, pins, and explicit gaps.
SELECT c.matrix_id,c.table_panel,c.source_document,c.source_location,c.table_row,c.table_col,
       c.row_label,c.submitted_cell_text,c.claim_lineage_status,c.source_mapping_status,
       c.source_key_rule,c.known_gap,p.source_role,p.source_path,p.sha256,p.expected_sha256,p.verification_status,p.source_grain
FROM publication_cell c
LEFT JOIN cell_source_pin l USING(matrix_id)
LEFT JOIN source_pin p USING(source_id)
ORDER BY c.table_panel,c.table_row,c.table_col,p.source_role,p.source_path;

-- Q2: Coverage counts by table and status. These are inventory counts, not acceptance rates.
SELECT table_panel,source_mapping_status,count(*) AS cells
FROM publication_cell GROUP BY table_panel,source_mapping_status ORDER BY table_panel,source_mapping_status;

-- Q3: Known unresolved conditions. Do not treat an empty gap as a science pass.
SELECT matrix_id,table_panel,table_row,table_col,row_label,submitted_cell_text,source_mapping_status,known_gap
FROM publication_cell WHERE known_gap<>'' ORDER BY table_panel,table_row,table_col;

-- Q4: Generator and evidence-manifest pins.
SELECT * FROM table_generator ORDER BY table_panel;

-- Q4b: Source files whose current repository bytes differ from archived evidence pins.
SELECT table_panel,source_role,source_path,expected_sha256 AS evidence_sha256,sha256 AS observed_sha256
FROM source_pin WHERE verification_status<>'PIN_MATCH';

-- Q5: Integrity counts; expected claim status remains PARTIAL and no run/attempt table is present.
SELECT count(*) AS cells,
       sum(claim_lineage_status<>'PARTIAL') AS status_changes,
       sum(source_mapping_status='SOURCE_PRECISION_GAP') AS precision_gaps,
       count(DISTINCT table_panel) AS tables
FROM publication_cell;
