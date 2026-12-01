# Cross-element broad-roster provenance overlay R2

This additive sidecar connects the three broad-roster MACE fine-tuning runs to their Foundation input, shared train/validation/test inputs, epoch-999 checkpoints, model exports, compiled exports, validation metrics, log-reported test metrics, configuration warnings, and downstream scientific-status boundary. It does not modify the frozen registry or the R1 checkpoint inventory.

## Scope and hierarchy

```text
cross_element_generalization_final_20261004/
└── broad_roster_ft_seed123_final_epoch/       seed 123; R1 reports 31584299

cross_element_generalization_seeds_20261004/
├── broad_roster_ft_seed456_final_epoch/       seed 456; R1 reports 31585322_456
└── broad_roster_ft_seed789_final_epoch/       seed 789; R1 reports 31585322_789

shared training inputs:
/scratch16/pclancy3/yi/revision1_migrationbench_runs/multit_grouped_A2_20261001/data_grouped_multiT/
├── train.xyz
├── valid.xyz
└── test.xyz

shared initialization:
/data/pclancy3/yi/flare-data/1-Cr-Sb2Te3/3.fine-tuning/2-layer/X-FORCE/xforce/models/
└── Foundation-MACE-matpes-pbe-omat-ft.model
```

The overlay has 3 run rows, 4 model identities (Foundation plus the three seed outputs), 13 hashed linked payload identities (4 shared inputs plus 9 final outputs), 21 run-to-artifact links, 12 metric rows, 15 warning rows, and 12 source rows. The three small remote training logs (136,441 bytes each) are SHA-256 pinned in the source table. The 3,000 checkpoint paths and 2,997 intermediate-file sizes remain represented only by the aggregate R1 inventory reference. R2 does not duplicate the path inventory.

## Status boundaries

- The R1 source importer transcribed `COMPLETED` / exit `0:0` from a historical Slurm capture. R2 records this as `R1_REPORTED_COMPLETED_NOT_RAW_VERIFIED`; the captured source file was not available for direct reinspection in this checkout. Seed 456 also has an unresolved job-ID conflict: the local plan and R1 transcription identify array task `31585322_456` (parent `31585322`), while an earlier source-log audit reported token `31585681`. Both values and the conflict state are retained; the scheduler status is not promoted to independently verified.
- The three final checkpoint and exported-model pairs have exact state-dict match evidence (90 keys, zero reported tensor difference). Byte hashes remain distinct artifact identities; compiled exports are separate artifacts.
- Validation values come from the compact seed metrics CSV. Test RMSE values are linked to exact read-only Rockfish log lines 1079–1084 (the `Error-table on TEST`), with the 767-configuration test scope at line 22. The three 136,441-byte logs have SHA-256 values in `xe_source`. They are log-reported values, not independently recomputed metrics.
- Downstream model profiles remain `diagnostic_only_dft_scf_gate_failed`; the overlay does not upgrade the three runs to accepted scientific claims.
- Epochs 0–998 have no content hashes and remain `HOLD_PENDING_USER_POLICY`. The importer does not enumerate, read, or hash those payloads. Equal sizes do not establish duplicates.
- The available Slurm file is a seed-123 script template. It documents an `hidden_irreps`/`num_channels` discrepancy and ASE key arguments, but is not asserted to be the exact final three-run submission script. Prior run-log warnings are retained with that evidence limitation.

## Build the local SQLite snapshot

From the MigrationBench repository root:

```sh
python3 analysis/revision1_evidence_bridge_20261126/cross_element_checkpoint_r2/import_cross_element_campaign.py
```

This creates `cross_element_campaign_r2.sqlite` and its `.manifest.json` beside this README, refusing to replace an existing snapshot unless `--force` is supplied. Compact local JSON/CSV/script sources and the three small Rockfish log files are SHA-256 hashed. Model, checkpoint, and XYZ payload hashes are carried from prior verification and existing manifests; payloads are never opened by this importer. No epoch 0–998 checkpoint was read or hashed.

## Read-only SQL

Use the included [queries.sql](queries.sql). On Rockfish, for example:

```sh
sqlite3 -readonly /scratch16/pclancy3/yi/MigrationBench_data_archive/training_checkpoint_inventory_snapshots/20261130_r2/cross_element_campaign_r2.sqlite \
  < /scratch16/pclancy3/yi/MigrationBench/analysis/revision1_evidence_bridge_20261126/cross_element_checkpoint_r2/queries.sql
```

QXE01 reports each run with separate scheduler, provenance, configuration, and scientific status. QXE02 resolves each run to its input and output artifacts. QXE03 returns metrics alongside their evidence status and source locator. QXE04 follows fine-tuned model lineage to the Foundation identity. QXE05 surfaces warnings and source limitations. QXE06 reports only the aggregate intermediate-checkpoint boundary.

## Validation

The importer rejects inconsistent seed/job/epoch relationships, manifest hash disagreement, nonmatching checkpoint/model tensor evidence, missing compact sources, and unexpected row counts. It runs SQLite `quick_check` and `foreign_key_check`, then verifies counts: 3 runs, 4 models, 13 artifacts, 21 links, 12 metrics, 15 warnings, and 12 source records. These importer checks are the release integrity validation; no separate test suite is included.

## Evidence sources

- `source_map.json` pins exact Scratch16/data paths and the previously verified 13 payload hashes.
- `analysis/task2_cross_element_broad_roster_final_20261006/manifests/model_manifest.json`
- `analysis/task2_cross_element_broad_roster_final_20261006/manifests/seed_replica_training_plan_20261004.json`
- `analysis/task2_cross_element_broad_roster_final_20261006/results/provenance/seed{123,456,789}_final_model_provenance.json`
- `analysis/task2_cross_element_broad_roster_final_20261006/results/broad_roster/seed_validation_metrics.csv`
- `analysis/revision1_evidence_bridge_20261126/cross_element_checkpoint_r1/snapshot_manifest.json` and the pinned R1 SQLite path recorded in `source_map.json`
- The three remote run logs recorded in `source_map.json`; test metric table is at lines 1079–1084 and test file scope is at line 22.
- `analysis/cross_element_generalization_repair_20261002/run_broad_roster_finetune.slurm` (template/configuration evidence only)
