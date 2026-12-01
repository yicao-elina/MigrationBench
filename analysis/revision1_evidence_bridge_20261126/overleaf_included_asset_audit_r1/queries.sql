-- QIA01: Source commits and exact TeX file identities.
SELECT r.source_role, r.commit_oid, f.document_role, f.repository_path,
       f.blob_oid, f.sha256, f.size_bytes
FROM source_revision r JOIN manuscript_file f USING(source_id)
ORDER BY r.source_role, f.document_role;

-- QIA02: Direct figure-file includes and byte identity across source versions.
SELECT document_role, include_order, include_path,
       submitted_blob_oid, overleaf_blob_oid, submitted_sha256, overleaf_sha256,
       identity_status
FROM v_include_asset_identity
ORDER BY document_role, include_order;

-- QIA03: Changed shared PDF whose path is not included by either manuscript or SI.
SELECT * FROM shared_nonincluded_asset ORDER BY logical_path;

-- QIA04: Figure 5 caption/graphic/status mismatch for author review; no science status promotion.
SELECT finding_id, figure_key, included_asset_path, included_asset_sha256,
       manuscript_source_path, manuscript_caption_excerpt, rendered_label_excerpt,
       source_status_counts_json, finding_status, science_status, finding_note
FROM figure_claim_check;
