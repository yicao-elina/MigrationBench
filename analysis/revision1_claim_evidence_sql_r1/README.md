# Revision 1 claim-to-evidence SQL snapshot — R1

This versioned SQLite snapshot makes the submitted Revision 1 claim evidence inventory directly queryable. It also pins the submitted-release/Overleaf tree comparison and distinguishes the Figure 5 asset included by the main TeX from a changed auxiliary renderer page.

## Scope

- 639 rows from `MIGRATIONBENCH_R1_CLAIM_EVIDENCE_MATRIX_20261125.tsv`: prose assertion segments, figure panels, numeric table cells/objects and separately typed reviewer questions.
- Exact source hashes for the submitted main text, SI, reviewer response, reviewer evidence ledger and asset registry.
- Submitted Revision 1 release commit `f924ca6c11236c4b75469e290a0abff884c56c02` and live Overleaf commit `de5adab0f53f0161878d12eb87a7b58b9196a8d4`, captured in the versioned tree-comparison sidecar.
- A separate row for the actual included Figure 5 asset (`fig5_NEB_main_figure_new.pdf`, same Git blob in both trees) and the auxiliary script-page PDF whose label/footer changed.

This database indexes **artifact lineage**, not scientific validation. It does not supply a complete measured model-by-task matrix or attempt-level raw input/output evidence. Its source matrix has 13 `TRACEABLE`, 313 `PARTIAL` and 313 `MISSING` rows overall; all 227 numeric table-cell rows remain `PARTIAL` because registry-level mappings do not provide cell-to-source-row keys. It also stores all 120 Figure 5 task observations at `(row_id,column_id)` grain, plus two source-record corrections with model hashes and original record IDs; numeric values, references, corrections and scientific/publication status remain separate fields.

## Figure 5 source distinction

The submitted main manuscript includes `paper/revision1/figures/main/fig5_NEB_main_figure_new.pdf` at `paper/revision1/sn-article-final.tex:118`; its blob is identical across submitted and live Overleaf trees. The changed `fig5_NEB_main_figure (2).pdf` is an auxiliary renderer/script page, not the included figure. The paper's SI defines the plotted metric as the forward peak relative to image 0. The released 120-row input retains 75 finite diagnostics, 40 optimizer-converged rows and five nonconverged rows; the reference profiles retain SCF warnings. The final Canva composition has not been independently pixel-verified by the renderer's script-page check.

See `QCE09` for the included/auxiliary version distinction and `analysis/revision1_evidence_bridge_20261126/claim_matrix_r4_overleaf_live/README.md` for the full source-tree capture. This resolves the former R47 question about which of those two labels appears in the included manuscript asset; it does not resolve broader prose that calls the first-principles paths fully converged.

## Query

The database is `claim_evidence_r1.sqlite`. `SNAPSHOT_MANIFEST.json` pins source hashes, versions, row counts, SQLite checks, and database SHA-256. `schema.sql` defines the schema and `queries.sql` has stable query IDs QCE01–QCE09.

```sh
python3 analysis/revision1_claim_evidence_sql_r1/query_claim_evidence.py
python3 analysis/revision1_claim_evidence_sql_r1/query_claim_evidence.py --query-id QCE01
python3 analysis/revision1_claim_evidence_sql_r1/query_claim_evidence.py --query-id QCE09 --format json
python3 analysis/revision1_claim_evidence_sql_r1/query_claim_evidence.py --query-id QCE10
python3 analysis/revision1_claim_evidence_sql_r1/query_claim_evidence.py --query-id QCE11
python3 analysis/revision1_claim_evidence_sql_r1/query_claim_evidence.py --query-id QCE12
python3 analysis/revision1_claim_evidence_sql_r1/validate_claim_evidence.py
```

To rebuild as a new immutable snapshot, first copy the current package to a new dated directory or pass a new output path. The importer refuses to overwrite the SQLite or its manifest:

```sh
python3 analysis/revision1_claim_evidence_sql_r1/import_claim_evidence.py --output /tmp/claim_evidence_r1.sqlite
```

It verifies the pinned TSV/source hashes, validates the Overleaf comparison database and required Figure 5 file identities, creates a SQLite snapshot, runs `quick_check` and `foreign_key_check`, and emits an adjacent manifest. Raw trajectory files and model weights remain in project archives; this compact snapshot contains no large payloads.
