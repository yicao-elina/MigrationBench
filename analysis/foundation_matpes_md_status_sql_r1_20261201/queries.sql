-- Q01: acceptance and job outcome are separate operational/scientific fields.
SELECT acceptance_status, target_step, reached_step, r1_audit_target_gate
FROM audit_snapshot;

-- Q02: registered run segments. The continuation metrics file is explicitly missing.
SELECT asset_kind, path, exists_at_capture, first_step, last_step, frames,
       status
FROM asset ORDER BY asset_kind, first_step;

-- Q03: metrics coverage and observed force maxima; no force value is imputed.
SELECT path, exists_at_capture, rows, unique_steps, first_step, last_step,
       max_force_ev_a, status
FROM metric_segment ORDER BY first_step;

-- Q04: explicit evidence blockers.
SELECT gate_id, gate_name, gate_status, evidence
FROM evidence_gate ORDER BY gate_id;

-- Q05: independently verify source snapshot pins.
SELECT source_id, source_path, source_sha256, source_role
FROM source_snapshot ORDER BY source_id;
