# Exact-root metadata refresh comparison (2026-12-01)

Scope: `/data/pclancy3/yi` and `/scratch4/pclancy3/yi` only. No owner-wide or mount-wide scans. The Rockfish walk used no-follow filesystem metadata; no file contents or payload hashes were read. No files were moved or deleted.

## `/data/pclancy3/yi`

Captured 2026-12-01 03:25:23 UTC; traversal completed in 1,062.437 seconds with 0 errors. It recorded 673,601 regular-file paths, 79,149 directories, 22,992 symlinks, 257,588,816,651 logical bytes, and 270,846,348,800 allocated regular-file bytes. Ownership was consistently uid 3901/gid 3001.

All 31 paths over 500 MiB match the 2026-11-25 list exactly. No path was added or missing, and size, allocated bytes, owner, mode, mtime, device, inode, and link count match after normalizing the octal-mode formatting. The 575 current paths at least 100 MiB include all 200 rows in the prior top-200 catalog-linked list. Their metadata is unchanged; those same 200 paths have prior catalog artifact/location references. The earlier inventory did not preserve a full comparable list of all 575, so the other 375 cannot be path-diffed against that prior snapshot from existing records.

A strict basename check found **0 current QE-style `wfc<number>.dat`, `.wfc`, or `.mix<number>` paths**. The 2026-11-23 post-delete exact-name scan had eight `.mix1`-`.mix4` zero-byte placeholders; all eight are absent now. This is a metadata/name check, not payload inspection. The broad `wfc`/`mix` substring heuristic returns 712 non-specific names and must not be treated as QE restart files.

## `/scratch4/pclancy3/yi`

Captured 2026-12-01 03:34:03 UTC; completed in 4.725 seconds with 0 errors. It recorded 2,875 regular files and 58 directories, 382,958,312 logical bytes and 403,117,056 allocated regular-file bytes, all observed files uid 3901/gid 3001. There were 0 files at least 100 MiB and no exact QE WFC/mixing restart basenames.

## Queue overlap and cleanup disposition

At 2026-12-01 03:44:20 UTC, `squeue` was queried for `ycao73` only: 36 owner jobs, 0 working directories under the two authorized roots. This says nothing about open file handles or non-Slurm consumers. **No current deletion candidate is cleared by this audit.** No new cleanup target is proposed; candidate deletion still requires the existing project/provenance and exact-list gates.

## Preserved evidence

Full path stream, summaries, selected large-file lists, candidate-name list, and errors are adjacent to this report. Comparison details: `comparison_20261201.json`. This report intentionally does not infer deletion or release from missing names.
