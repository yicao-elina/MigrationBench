# Task3 TIER1 R01 evidence bridge

This additive, immutable SQLite snapshot indexes one Task3 R01 campaign subset from the user's Scratch16 archive. It stores the compact 171-row result matrix, the compact per-image profile table, their R01 release/figure manifests and QA records, plus source-declared model, input, attempt, figure-scope and claim-reference links. It is **not** the complete MigrationBench model-by-task matrix and does not merge or modify the central asset catalog.

## Source verification

The source hashes below were read from Rockfish and the local bridge copies were checked against those values. The result matrix was taken from the already tracked paper-figure archive in the canonical checkout after its exact SHA matched the Rockfish file; the remaining compact Rockfish files were copied from Scratch16. The matrix and profile hashes also match their SHA declarations in the release/figure manifests. The additional local validation-report variant is described separately below.

| Source file | Bytes | SHA-256 | Source check |
|---|---:|---|---|
| `derived_r01/TIER1_RESULT_MATRIX.tsv` | 290,948 | `9c5fcfa7fe6e57bf5c1a37cee57d3f86e2f635d21ad60a834536a9a571711ca2` | Rockfish + release manifest |
| `derived_r01/TIER1_IMAGE_PROFILES.tsv` | 487,689 | `431afb77043fee4104ed691c0de0a46eb8645fa3d21458f167fb4f2ed4bb5a4c` | Rockfish + figure manifests |
| `RELEASE_MANIFEST_r01.json` | 12,626 | `457cb4c092fe060785b128418010f2cf38dd090b94c5985c7e756706ac511d91` | Rockfish |
| `RELEASE_QA_REPORT_r01.json` | 1,430 | `114f4f6e6fa47b30f9d091bac408154551ae85abe43c157fced0b4a26c22b740` | Rockfish; `pass=true` |
| `derived_r01/TIER1_VALIDATION_REPORT.json` (current Rockfish copy) | 1,302 | `ff21a10b2d08ec888111650f28b408cb8c66478f7e47f52c79eb5339c26e45d3` | Rockfish |
| `figures/FIGURE_MANIFEST_r01.json` | 3,017 | `09713f7fb61b410ae28ed618d920fdef9413ae6d899558c740b2d7bf118347b2` | Rockfish |
| `figures/FIGURE_A1_BARRIER_MATRIX_r01.manifest.json` | 1,885 | `fc729d1f919b66e5d47b492c2ffff445175f6999a4aeccefec3723b33d93dd2a` | Rockfish |
| `figures/FIGURE_A1_OPERATOR_PROFILES_r01.manifest.json` | 1,382 | `03e55f63c24dfd552baf9d8770142103e1eee4569f702019ea644b7f09bcf198` | Rockfish |

The release manifest declares the validation report SHA as `647045b9943097219349ceb3cba6589caf0389ce4a5f6d071d02a668dfce8b76`. That exact local variant is also preserved at `sources/derived_r01/TIER1_VALIDATION_REPORT_local_manifest_variant.json` and separately pinned in SQLite. A JSON comparison shows the local and current Rockfish reports differ only at `/code/path`: the local report points to the desktop script path, while the Rockfish report points to the cluster script path. All other JSON fields, including metric/status counts, match. The bridge records both copies and hashes; it does not infer a metric change.

See `ROCKFISH_HASH_VERIFICATION.json` for the captured Rockfish hashes and `SNAPSHOT_MANIFEST.json` for the SQLite hash, row counts, integrity checks, source pins and the validation-report path-only difference.

## Included grain and status

- 171 `result_record` rows across 19 model IDs, three paths, and three separated operators: 57 fixed-path single-point rows, 57 self-relaxed IDPP rows, and 57 self-relaxed MIC-linear rows.
- 171 source-row job/run-root records. Each job ID matches the final `attempt_<job_id>` path component, but no attempt UUID is present and scheduler-to-run verification was not repeated here.
- 1,590 profile rows for 159 result IDs (ten image rows per represented result). Twelve explicit failure rows have no corresponding record in the compact profile TSV. The release QA reports 171 derived profile outputs; this bridge preserves both statements and does not inspect per-run profile files to decide whether those twelve file paths exist.
- All 171 result rows retain `dft_reference_status=COMPLETED_BUT_SCF_WARNING`. Fixed, self/IDPP and self/MIC remain distinct; there is no pooled fixed/self statistic.
- 342 figure-manifest scope links (two figures per result) identify matching model/path/observable scope only. Source rows have `figure_refs=NA`, and the manifests do not declare exact result-to-cell IDs or distinguish IDPP from MIC for self-relaxed rows. These links are therefore `MANIFEST_SCOPE_MATCH_NOT_CELL_BINDING`.
- 513 links retain the three claim identifiers recorded in each matrix row (`A1-C1`, `A1-C2`, `A2-C2`). Claim text and cross-document claim equivalence are not imported; links are `SOURCE_ROW_REFERENCE_ONLY`.
- Model/input/endpoint SHA values are retained as declared by the result matrix. The bridge does not hash model weights or raw inputs, so these are not presented as independently reverified payload hashes.

## Path portability and payload boundary

`path_root` separates a root identifier from a relative path. Campaign run roots, input templates, profile outputs, convergence traces and figure outputs are stored relative to `task3_archive`; model paths outside the campaign are relative to `scratch16_owner`. The single local validation-report variant is under `legacy_local_source`, explicitly marked noncanonical. Consumers can map each root to the corresponding authorized storage root without parsing a machine-specific home directory.

Only compact TSV/JSON source files and the SQLite index are included. The bridge does **not** copy raw runs, model weights, the convergence trace payloads (including the approximately 50 MB trace), per-run profile files, or figure PDF/PNG/SVG payloads. Trace and figure paths/hashes are pointer metadata only; figure outputs are marked `DECLARED_IN_FIGURE_MANIFEST_NOT_REHASHED_OR_COPIED`. Missing trajectory hashes, attempt UUIDs, exact figure-cell links and profile-table coverage remain explicit.

The source release status is `PROVISIONAL_REVIEW_WITH_EXPLICIT_FAILURES_AND_DFT_REFERENCE_WARNING`; the figure manifests say `PROVISIONAL_UNTIL_DFT_REFERENCE_GATE`. QA passing verifies its declared coverage, identity, hash and artifact gates. It does not remove the DFT SCF warnings or upgrade diagnostic rows to accepted scientific evidence.

## Build and query

Build in a checkout that contains the hash-verified `sources/` files:

```sh
python3 analysis/task3_r01_sql_bridge_20261201/import_task3_r01_bridge.py
```

The importer refuses to overwrite an existing snapshot. It verifies source hashes, checks result/profile joins against the release QA scope, creates a `0600` SQLite database, runs `integrity_check` and `foreign_key_check`, and records a SHA-256 manifest. The database is a frozen source snapshot; the CLI below opens it read-only and denies writes.

```sh
python3 analysis/task3_r01_sql_bridge_20261201/query_task3_r01_bridge.py --list-queries
python3 analysis/task3_r01_sql_bridge_20261201/query_task3_r01_bridge.py --query-id QTC01 --format csv
python3 analysis/task3_r01_sql_bridge_20261201/query_task3_r01_bridge.py --query-id QTC06 --format json
```

Registered SQL IDs are in `queries.sql`:

| ID | Returns |
|---|---|
| `QTC01` | Result rows with model, job, input, statuses, figure-scope and claim references |
| `QTC02` | Fixed/self/MIC status counts |
| `QTC03` | Compact per-image profiles |
| `QTC04` | Figure manifest scope links and declared output hashes |
| `QTC05` | Source-declared claim identifiers and explicit text/link status |
| `QTC06` | Missing attempt UUID, trajectory/path hashes, row figure refs and profile-table rows |
| `QTC07` | Source pins, Rockfish verification and preserved report hash difference |
| `QTC08` | Profile-table coverage by individual result |
| `QTC09` | Non-copied convergence-trace path pointers |
| `QTC10` | DFT-reference status separate from MLIP status |

The federated Revision 1 launcher is unchanged; this campaign snapshot is queried through the dedicated read-only CLI to keep it independent from the existing attachment set.
