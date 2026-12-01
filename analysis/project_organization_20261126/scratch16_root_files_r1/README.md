# Scratch16 project-root loose files — R1

This is an additive, metadata-only inventory of the 108 regular files directly under `/scratch16/pclancy3/yi`, captured at `2026-12-01T05:46:45.290101Z`. The direct-child scan did not recurse, open payload contents, or hash files. The 108 paths total **636,384,960 logical bytes**. This is not allocated quota usage.

`SCRATCH16_ROOT_FILES_R1.tsv` keeps one row per basename and records the observed size/mtime alongside a conservative project role, evidence basis, mapping status, and hold/disposition. `possible_active_use` means retain pending workflow/reference review; it does not assert a running job. Status counts are 6 mapped, 52 partial, 7 unmapped, and 43 possible-active-use holds.

Follow-up pointer checks found 34 current exact-owner Slurm jobs and none used this root as the working directory or invoked the checked root launchers. This does not establish absence of historical use. Exact SHA evidence already available from the prior R2 archive inventory confirms four duplicates: `MANIFEST.tsv`, `SHA256SUMS.txt`, and `archive_verification.json` match X-FORCE archive sidecars; `compute_soap_pca.py` matches the tracked MigrationBench analysis source. They remain in place until a path-reference closure and archive-retirement receipt are recorded.

Large or scientifically relevant candidates remain held: the 256 MB Git bundle, 343 MB container image, 33 MB PDOS output, basin-switch input tar, six MSD/VACF exports, and workflow scripts/launchers. No data, model, or script was moved or deleted in R1. The two potentially destructive scripts (`0-rm_r.sh`, `clean_up.sh`) were not run.

The SQLite snapshot is a queryable index of this root-file inventory, not a replacement for the scientific provenance catalog and not evidence that any manuscript result is accepted. It deliberately stores no content hashes. Rebuild it with:

```sh
python import_inventory.py
```

It refuses to overwrite an existing snapshot and checks row count, logical-byte sum, `quick_check`, and foreign keys. Read-only examples are in `queries.sql`; the schema is in `schema.sql`.
