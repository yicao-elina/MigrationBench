# Revision 1 legacy path alias sidecar

This additive sidecar resolves one shared initial structure from its historical `/data` paths to the verified Rockfish Scratch16 archive copy. It does not edit `ARCHIVE_MANIFEST.tsv`, any run manifest, or any scientific-status field.

## Recorded relationship

- The legacy path and the historical Slurm work-directory peer were observed with the same size, device, and inode at `captured_utc`; they are two hardlinks to one `/data` file.
- The archive path is on a different device. Its byte size and SHA-256 match the existing central archive manifest and the prior streamed source-hash audit.
- The existing manifest's `source_path` remains the historical source path. `source_path_status=HISTORICAL_PRESERVED` records that no source pointer or source path was rewritten.
- The archive is recoverable on Rockfish at the `file://` URI in `LEGACY_PATH_ALIASES.tsv`; `archive_relative_path` is relative to the root below.

Archive root: `/scratch16/pclancy3/yi/MigrationBench_data_archive/revision1_md_fig6_table_s8_20261124/`

The archive manifest row has role `shared_initial_structure`, size `320656648` bytes, SHA-256 `e2f72e149940af7fd9016d2e1d58545cbe4734f935d91d9e4dc84c2e7645e454`, and `source_copy_verification=PASS_SIZE_SHA256`. Its SHA-256 is recorded in the sidecar row. No payload was copied or changed for this sidecar.

The `/data` hardlink relationship is captured by `(device=52, inode=393620412)` for both paths. The archive copy is a separate file `(device=50, inode=57446694)`. Device and inode values are filesystem-local observations, not portable artifact identifiers; use SHA-256 and byte size for content identity.

## Files and use

- `LEGACY_PATH_ALIASES.tsv`: one path-to-archive mapping row.
- `legacy_path_alias.sqlite`: query-ready SQLite database with the one exact alias row (created by the builder with mode `0600`; integrity and foreign-key checks recorded in `SIDECAR_MANIFEST.json`). Git does not preserve the Unix mode in a checkout.
- `schema.sql`: standalone SQLite table matching the TSV columns.
- `queries.sql`: lookup by alias ID, legacy path, or SHA-256.
- `SIDECAR_MANIFEST.json`: sidecar identity, referenced archive-manifest identity, and file inventory.
- `SHA256SUMS`: checksums for all sidecar files except this checksum list.
- `validate_sidecar.py`: checks the one-row contract, field constraints, URI, and checksum list.

To rebuild the query-ready database from the pinned TSV, run:

```text
python3 build_sqlite.py
```

Then query it read-only, for example:

```text
sqlite3 -readonly legacy_path_alias.sqlite < queries.sql
```

To recover the data on Rockfish, use the `archive_uri` from the sidecar. Run manifests and the existing registry continue to describe the historical `/data` input path used by the jobs; they are not rewritten to claim that the archive path was used at run time.

This is a storage-location/provenance mapping only. It does not change the scientific status or acceptance of any MD result.
