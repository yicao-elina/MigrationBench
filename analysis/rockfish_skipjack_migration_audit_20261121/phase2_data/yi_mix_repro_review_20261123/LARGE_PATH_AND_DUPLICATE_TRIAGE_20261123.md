# Large-file, duplicate, and Git-pack triage — 2026-11-23

Read-only review of completed scoped inventories and SQL receipts. No Rockfish paths or SQLite rows were changed in this review.

## Findings

- `/data/pclancy3/yi` has 636 files above 100 MB (178,616,965,922 logical / 178,371,428,352 allocated bytes), including 31 above 500 MiB (59,142,123,982 logical / 59,143,356,416 allocated bytes). No new deletion candidate is supported by the evidence reviewed here.
- The R04 ledger has 1,976 exact QE `*.mixN` name matches (16,737,075,072 logical bytes) and no WFC-name matches. None exceeds 100 MB. The separate run review and SQL batch cover 384 proven-path `.mixN` candidates; 48 candidates with a sacct WorkDir mismatch remain held. The rest still need per-run lineage review.
- Large QE projection outputs (`atomic_proj.xml`) account for 12 files / 28,326,380,225 logical bytes. They are retained calculation outputs that may feed band projections or figures; no exact output-to-claim/consumer audit authorizes removal.
- The >100 MB ML/NEB trajectory and dataset classes remain research evidence: 20 trajectory-named files / 9,414,008,189 bytes, 27 `relax_maceMD` files / 9,928,045,961 bytes, and 14 `.extxyz` files / 3,489,918,758 bytes. Similar names or metadata do not establish duplicate content or safe regeneration.
- Two model checkpoints under `other/AI/results/checkpoint-2500` total 1,314,369,686 bytes (`optimizer.pt` and `model.safetensors`). No workflow or recovery manifest proves either is obsolete, so keep them.
- Nine `.git` files above 100 MB total 11,924,564,975 logical bytes. Six are ordinary object packs; three are temporary pack/object writes totaling 648,300,116 logical bytes (648,413,184 allocated). The three temporary files remain `HOLD_NOT_SAFE_TO_DELETE`: object reachability was not checked and their repositories have dirty/untracked worktrees. The ordinary packs are repository history, not cleanup targets.
- The same Git pack filename/hash appears in both `yi/ONCVPseudoPack` and `yi/cyqe/data/pseudos/ONCVPseudoPack` (273,764,786 bytes each). This suggests shared pack content, but no byte hash or per-repository reachability check was performed. Keep both until refs, objects, and any submodule/vendor relationship are audited.
- The large-file inventory contains 11 verified same-inode pairs (22 paths) among Conda environment/package-cache libraries, totaling 2,661,548,032 allocated bytes across unique inodes. The environment and package-cache path are hardlinks; unlinking one alias would release no blocks and may impair cache reuse. No additional package tree was proven unused by this review.
- `/data/pclancy3/ycao73_home` has four files above 100 MB: Git packs totaling 528,191,351 logical / 528,285,696 allocated bytes. Keep them until object reachability and a clean replacement/backup are established. The `flare` repository is 110 commits behind its cached `origin/development` and has three untracked paths; the cached remote may be stale. `for-victor` and `for-yuqi` have no file above 100 MB. Their prior nine formation-energy and 65 UPF exact duplicates were deleted and receipted under the same pipeline; only a small unique postprocessor/symlink and empty directory remain.
- `/scratch4/pclancy3/yi` has 2,875 files / 382,958,312 logical / 403,117,056 allocated bytes, no file above 100 MiB, and no QE WFC or mixing restart candidates. Three incomplete/failed charge-density files remain as evidence. No new space-recovery target was found there.
- Three verified duplicate QE XML pairs in `/scratch4/pclancy3/yi` total 733,571 bytes. The catalog disposition is `KEEP_BOTH` because the original calculation layout or parsers may refer to both paths; this offers no material cleanup benefit.

## Disposition

No additional file beyond the already-staged 384 QE `.mixN` paths met the available evidence threshold for deletion. Keep the other large outputs, dataset trajectories, model checkpoints, normal Git packs, temporary Git objects, hardlinked environment/cache files, and partially traced charge densities. Continue with path-to-run and consumer mapping before considering further cleanup.

## Evidence used

- `yi_full_inventory_20261123_r04/R04_REPORT.md`, `yi_large_files_over_100MB_current_r04.tsv`, `yi_git_related_large_files_over_100MB_r04.tsv`, and `yi_wfc_mix_name_candidates_current_r04.tsv`.
- `yi_git_temp_object_candidate_review_r04_20261123.tsv` and `yi_git_repository_state_r04_20261123.tsv`.
- `collab_home_refresh_report_20261123.md` and `collab_home_git_repository_state_r04_20261123.tsv`.
- `/scratch4` scoped inventory evidence and the complete `/scratch4/pclancy3/yi` snapshot summary in `PHASE2_REPORT.md`.
- Read-only duplicate-catalog query: verified duplicate groups 1–3 (Scratch4 QE XML aliases) and 78–79 (Conda SHA/inode aliases).
