# Revision 1 figure-panel strict E2E audit R1

This additive SQLite sidecar makes the 30 `FIGURE_PANEL` rows in the pinned claim inventory queryable alongside a stricter completeness assessment. The result is **0 complete / 29 partial / 1 missing**. It preserves every source inventory field, including the legacy statuses and the original source gap text.

## Strict completeness rule

A panel is complete only when its manuscript claim is linked to the exact input and model identity, the producing run/attempt, processing code and environment, hashed output, caption/visual validation, and an assessed scientific acceptance gate. A registry pointer or legacy `TRACEABLE` status alone does not satisfy this chain.

The source claim inventory has no explicit run/attempt-link field. This sidecar records that limitation at this grain; it does not assert that no related evidence exists elsewhere. All scientific acceptance values remain `NOT_ASSESSED`. `source_row_key` is a deterministic key for a source TSV row, **not a new manuscript claim ID**.

## Related source snapshots

- The separately versioned R2 overlay contains 13 panel-registry rows, which may describe panel ranges, and 30 Fig. 4/R05 summary slots (29 present; one missing/excluded). Its 145 evidence links include 56 `NOT_LINKED` and 89 `SUMMARY_ONLY` run/attempt states. Those are registry or group-summary grain, not proof of complete per-panel provenance. The missing slot is not interpreted as zero attempts.
- The separate Fig. 5 identity audit contains 24 fixed-sliding rows with `IDENTITY_UNRESOLVED_DIFFERENT_HASHES`. No labels or values are used to infer which model produced the plotted cells.

The two external snapshots remain separate in the database; exact paths, hashes, counts, and scope boundaries are queryable in `related_audit_snapshot` and are pinned in `snapshot_manifest.json`.

## Build and query

From the repository root, build the immutable database and package checksums:

```sh
python3 analysis/revision1_evidence_bridge_20261126/figure_panel_e2e_audit_r1/build_audit.py
```

The builder verifies exact source hashes and expected inventory counts, refuses to overwrite an existing database or manifest, creates the database with mode `0600`, and checks SQLite integrity and foreign keys. Git does not preserve that Unix mode in a checkout; the manifest records the build-time mode and the committed snapshot is queryable read-only:

```sh
sqlite3 -readonly analysis/revision1_evidence_bridge_20261126/figure_panel_e2e_audit_r1/figure_panel_e2e_audit_r1.sqlite \
  < analysis/revision1_evidence_bridge_20261126/figure_panel_e2e_audit_r1/queries.sql
```

`FPA01` gives the strict count; `FPA02` returns each exact claim row, pointers, legacy statuses, and strict gap; `FPA03` compares legacy labels with the strict result; `FPA04` lists supporting snapshot pins; `FPA05` returns rows carrying an exact 64-hex artifact hash in the original hash field. An exact artifact hash is not an attempt link.

This sidecar is a traceability audit, not a scientific pass rate. It does not edit the submitted manuscript, promote status, resolve Fig. 5 identity conflicts, or claim that the current Overleaf tip was checked.
