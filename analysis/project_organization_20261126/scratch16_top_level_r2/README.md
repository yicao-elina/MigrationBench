# Scratch16 direct-child map — R2

This is a metadata-only map of `/scratch16/pclancy3/yi` at the R2 cutoff on
2026-11-30. The inventory window was 15:40:39–16:04:37 UTC. It is a dated
snapshot, not a live directory listing.

## What is mapped

- The TSV has **330 rows**: one root aggregate (`.`) and **329 direct
  children** (223 directories and 106 files). No direct symlinks or special
  files appeared at the root level in R2.
- The exact `entry_type`, mode, owner/group IDs, allocated bytes, link count,
  and modification time come from root/direct-child `lstat` records queried
  read-only from the R2 SQLite snapshot. No symlink was followed and no file
  payload was read.
- `files`, `descendant_directories`, `symlinks`, and `logical_bytes` are the
  R2 recursive aggregate for each direct child. For a direct file, `files=1`
  and its `logical_bytes` is that file's size. The `.` row is the root entry,
  not a child.
- **328 existing children** carry forward their family label and original
  basis/note from `SCRATCH16_FOLDER_CLASSIFICATION_20261126_R21.tsv` (SHA-256
  `d93d32a7196595d56b74533cdef6a693088e12d346655b14378fc0ca3ea83354`). The
  output marks them `CARRIED_FORWARD_R21` with confidence `NOT_REASSESSED`;
  their earlier classifications are not represented as newly audited.
- The 30 rows that R21 had left unclassified now have a separate, auditable
  review in `UNCLASSIFIED_REVIEW_R2.tsv`. It records project family, artifact
  purpose, confidence, status, and the supporting evidence. Confidence counts
  for those 30 are 6 HIGH, 16 MEDIUM, 6 LOW, and 2 UNRESOLVED. Four items have
  exact hash corroboration (three X-FORCE archive sidecars and one
  task-conditioned SOAP/PCA source script). Eight MD/preflight files have a
  project/source association but not a complete file-to-run hash link. The two
  version-like files `=0.4.0` and `=3.1.0` remain fully `UNRESOLVED`.
- Two bootstrap scripts, the Cr compact-extraction helper, and a generic
  `compute_soap_pca.py` are only medium-confidence name-based associations;
  their exact source or producing run was not found. Six low-confidence items
  are empty audit logs, cleanup/removal scripts, the Br-distance table, and a
  generic README updater. Eight rows have no project-family assignment, while
  their purpose hints remain in `artifact_purpose`; only the two version-like
  files are fully unresolved.
- The root-level `MANIFEST.tsv`, `SHA256SUMS.txt`, and
  `archive_verification.json` are exact SHA-256 matches to the metadata
  sidecars for `/scratch16/pclancy3/yi/X-FORCE_data_archive/dualx_research_data_20261123/`.
  The receipt describes 652 verified payload files (320 extxyz, 197 npz) and
  preserves its diagnostic-only scientific scope. The large Git bundle and
  R container image are classified by filename/type only; their payloads were
  not opened and their current usefulness is not asserted.
- The four `2-naive-fine-tuning` / `3-multi_T-fine-tuning` MSD/VACF exports are
  associated with the MigrationBench MACE 1 ns publication analysis by model
  label/date and `figure_manifest.json`; the root-level exports are not claimed
  hash-identical to the processed figure tables or complete attempt lineage.
- The training-repair preflight logs map to the tracked Rockfish Slurm script
  by name, but job ID `32211668` was not found in the pinned 2026-11-24
  provenance catalog. Empty C8 logs and potentially destructive cleanup
  scripts are left unresolved and were not executed.
- `dualx_al_20261129/` is the sole R2 child absent from R21. It is grouped as
  the DUAL-X active-learning campaign from its path name and the already
  reviewed R29 project audit; its R2 metadata reports 10,348 files, 1,410
  descendant directories, 4 nested symlinks, and 74,228,501,098 logical
  bytes. No payload was re-read to make this assignment.

## Source and reproduction

The R2 recursive aggregate TSV was captured at:

`/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/scoped_personal_root_inventories/20261130_r2/SCRATCH16_TOP_LEVEL_R2.tsv`

Its SHA-256 is `ad99542f17ce13b29e96f910cb8531d277f49753104c8718bb57bc3c47d99e9f`.
The accompanying path-level SQLite database is
`/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/scoped_personal_root_inventories/20261130_r2/scoped_personal_root_inventory_r2.sqlite`
(SHA-256 `741e163e5995c4ea72b199c40c857ae5de6f4654f1fe887bd1760aa27a6c0b7e`).
The two small source snapshots used for this map are copied into
`source_inputs/`; their hashes are included in this directory's
`SHA256SUMS`. The exact read-only SQLite query is in
[`query_direct_children.sql`](query_direct_children.sql).

Rebuild the map from this directory with:

```sh
python3 build_top_level_map.py \
  --r2-rollup source_inputs/SCRATCH16_TOP_LEVEL_R2.tsv \
  --r2-lstat source_inputs/SCRATCH16_R2_DIRECT_CHILD_LSTAT.psv \
  --r21-classification ../SCRATCH16_FOLDER_CLASSIFICATION_20261126_R21.tsv \
  --review UNCLASSIFIED_REVIEW_R2.tsv \
  --output SCRATCH16_TOP_LEVEL_PROJECT_MAP_R2.tsv
```

The builder checks the 330-row R2 rollup/lstat match, the 329-child count,
all 328 R21 carry-forward names, exact coverage of the 30 R21-unclassified
entries, and the one R2-only child. It stops on unexpected names, missing
review rows, or a type change relative to the R21 classification. The output
contains `classification_confidence`, `classification_status`, and
`evidence_summary` columns for every row. R21 carry-forwards use
`NOT_REASSESSED` confidence so the output does not imply a fresh audit.

## Snapshot boundary

The R2 scan is sequential and non-atomic. Later archive additions, Git
checkout changes, and other paths created after 16:04:37 UTC are not present
in this TSV. The project status report records those as dated deltas rather
than folding them into the R2 totals. Use the per-file archive manifests for
post-R2 payloads and do not treat this direct-child map as their inventory.
