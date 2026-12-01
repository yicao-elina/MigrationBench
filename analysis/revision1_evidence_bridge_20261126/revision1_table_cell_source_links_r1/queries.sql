-- Q1: Exact cell classifications and their pinned row/aggregate source keys.
SELECT c.matrix_id,c.table_panel,c.table_row,c.table_col,c.row_label,c.submitted_cell_text,
       c.claim_evidence_status,c.mapping_status,c.science_status,c.run_attempt_status,
       r.relation,r.evidence_kind,r.query_key_json,r.source_rows_json,r.verification_status,
       p.source_path,p.expected_sha256,p.observed_sha256,p.pin_status
FROM publication_cell c
LEFT JOIN cell_source_ref r USING(matrix_id)
LEFT JOIN source_pin p USING(source_id)
ORDER BY c.table_panel,c.table_row,c.table_col,r.relation,p.source_path;

-- Q1b: Materialized exact source file rows. This contains only source line numbers and key columns, not result values.
SELECT c.matrix_id,c.table_panel,c.table_row,c.table_col,r.relation,p.source_path,
       l.source_line,sr.row_key_json,r.verification_status
FROM publication_cell c JOIN cell_source_ref r USING(matrix_id)
JOIN source_pin p USING(source_id)
JOIN cell_source_row_link l USING(source_ref_id)
JOIN source_row_ref sr USING(source_id,source_line)
ORDER BY c.table_panel,c.table_row,c.table_col,r.relation,p.source_path,l.source_line;

-- Q2: The required denominator: 152 exact keyed/aggregate memberships, 17 blocked/check-only, 33 labels/text.
SELECT mapping_status,count(*) AS cells FROM publication_cell GROUP BY mapping_status ORDER BY mapping_status;

-- Q3: Blocked cells and exact subreason/query key.
SELECT c.matrix_id,c.table_panel,c.table_row,c.table_col,c.row_label,c.mapping_status,c.mapping_note,
       r.relation,r.query_key_json,r.source_rows_json,r.verification_status,p.source_path,p.expected_sha256,p.observed_sha256,p.pin_status
FROM publication_cell c LEFT JOIN cell_source_ref r USING(matrix_id) LEFT JOIN source_pin p USING(source_id)
WHERE c.mapping_status IN ('BLOCKED_PIN_HASH_MISMATCH','BLOCKED_INPUT_MISSING','SOURCE_PRECISION_GAP')
ORDER BY c.table_panel,c.table_row,c.table_col,p.source_path;

-- Q3b: The four R11 max-difference cells link to stored check records only; no rerun CSVs are stored.
SELECT c.matrix_id,c.table_row,c.table_col,c.submitted_cell_text,r.query_key_json,r.source_rows_json,r.verification_status,p.source_path,p.expected_sha256
FROM publication_cell c JOIN cell_source_ref r USING(matrix_id) JOIN source_pin p USING(source_id)
WHERE c.mapping_status='RESOLVED_STORED_CHECK' ORDER BY c.table_row;

-- Q4: Source files whose current bytes match/mismatch the archived evidence pin.
SELECT table_panel,source_role,source_path,expected_sha256,observed_sha256,pin_status,byte_size
FROM source_pin ORDER BY table_panel,source_path;

-- Q5: Stored validation records: links are not scientific acceptance or attempt links.
SELECT mapping_status,claim_evidence_status,science_status,run_attempt_status,count(*) AS cells
FROM publication_cell GROUP BY 1,2,3,4 ORDER BY 1;

-- Q6: Generator/evidence-manifest pins.
SELECT * FROM table_generator ORDER BY table_panel;
