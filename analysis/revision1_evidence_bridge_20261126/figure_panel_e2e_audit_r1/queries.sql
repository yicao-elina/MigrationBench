-- FPA01: strict completeness counts.  This is a completeness audit, not a science pass rate.
SELECT strict_status, count(*) AS panel_claim_rows
FROM strict_e2e_assessment GROUP BY strict_status ORDER BY strict_status;

-- FPA02: each original panel claim, registry pointers, and strict gap.
SELECT c.source_row_number, c.sql_item_id, c.sql_panel, c.source_document,
       c.source_location, c.source_object_id, c.assertion_or_panel,
       c.registry_content, c.artifact_pointer, c.artifact_sha256,
       c.generator_or_query, c.registry_status, c.reproduction_status,
       c.lineage_status, c.gap_reason, a.strict_status,
       a.explicit_attempt_link_present, a.scientific_acceptance, a.strict_gap
FROM figure_panel_claim c JOIN strict_e2e_assessment a USING(source_row_key)
ORDER BY c.source_row_number;

-- FPA03: legacy claim inventory labels versus strict E2E result.
SELECT c.registry_status, c.reproduction_status, c.lineage_status,
       a.strict_status, count(*) AS rows
FROM figure_panel_claim c JOIN strict_e2e_assessment a USING(source_row_key)
GROUP BY 1,2,3,4 ORDER BY 1,2,3,4;

-- FPA04: evidence boundaries of the supporting independent audits.
SELECT snapshot_id, source_path, source_sha256, database_path, database_bytes,
       database_sha256, record_counts_json, status_boundary
FROM related_audit_snapshot ORDER BY snapshot_id;

-- FPA05: rows that have a direct output hash in the claim inventory (does not
-- imply the asset was produced by a specific attempt).
SELECT sql_item_id, sql_panel, artifact_pointer, artifact_sha256,
       strict_status, explicit_attempt_link_present
FROM figure_panel_claim JOIN strict_e2e_assessment USING(source_row_key)
WHERE exact_artifact_sha256_present=1 ORDER BY sql_item_id, sql_panel;
