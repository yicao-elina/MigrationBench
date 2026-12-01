# Cross-element broad-roster evidence sidecar R3

R3 adds a compact, queryable evidence view for the three completed broad-roster MACE runs (seeds 123, 456, 789). It is a **three-seed subset for one task**, not the full model-by-task matrix, and it does not represent scientific acceptance. The linked models remain diagnostic evidence only.

## Rockfish organization

```text
/scratch16/pclancy3/yi/MigrationBench_data_archive/campaigns/cross_element_generalization_20261004/
├── cross_element_generalization_final_20261004/
│   └── broad_roster_ft_seed123_final_epoch/
├── cross_element_generalization_seeds_20261004/
│   ├── broad_roster_ft_seed456_final_epoch/
│   └── broad_roster_ft_seed789_final_epoch/
└── ARCHIVE_MOVE_RECEIPT_R1.json
```

The prior `/scratch16/pclancy3/yi/cross_element_generalization_{final,seeds}_20261004` paths are compatibility symlinks. The move receipt records a same-filesystem rename and matching pre/post file counts and logical bytes. No scientific payload was copied into Git.

## What the SQLite contains

`cross_element_campaign_r3.sqlite` has normalized campaign, source, run, shared input, run-input, epoch-999 checkpoint, model artifact, and result metric tables. It records exact SHA256s for the shared train/valid/test datasets and Foundation input, all three epoch-999 checkpoint files, and three distinct model outputs per seed. SQL access patterns are in [queries.sql](queries.sql); compact table exports are provided as TSV for review.

Each run links to:

- Exact train, validation, and test paths/SHA256s and Foundation model path/SHA256.
- Preflight job/array identifiers and the 1000-epoch configuration, with the final epoch set to 999.
- The epoch-999 checkpoint hash.
- The canonical `broad_roster_ft_seed{seed}_final_epoch.model` alias, the separately named model actually written in the training log (`..._run-{seed}.model`), and the compiled model.
- Log-reported train, validation, and test energy/force/relative-force RMSE values.

### Distinct model basenames and checksums

The canonical alias SHA values match the previous checked-in model manifest and R2 snapshot exactly. The run-log output is a different path and size, so R3 represents it as a separate artifact rather than treating it as a changed canonical model:

| Seed | Canonical alias path (79,472,817 B) | SHA256 | Log-written output path (79,473,617 B) | SHA256 |
|---:|---|---|---|---|
| 123 | `cross_element_generalization_final_20261004/broad_roster_ft_seed123_final_epoch/broad_roster_ft_seed123_final_epoch.model` | `f4e280e7d7fd36921f84a911575245911f74dccf354c94e13cb3c9bf62101d7c` | same run directory, `broad_roster_ft_seed123_final_epoch_run-123.model` | `49d9cf7eb20f306e4ef90a5b9651eab9e4695995a5f677ec52428f01be3c0f30` |
| 456 | `cross_element_generalization_seeds_20261004/broad_roster_ft_seed456_final_epoch/broad_roster_ft_seed456_final_epoch.model` | `a4193dc8049fa3f19d187cb6b8332710a992e1cc4d755568d27d6f48215ccc3c` | same run directory, `broad_roster_ft_seed456_final_epoch_run-456.model` | `e12494ad83528e84cf27d8e428573e4f1210c38e7846c5451aadd9ebb3958f74` |
| 789 | `cross_element_generalization_seeds_20261004/broad_roster_ft_seed789_final_epoch/broad_roster_ft_seed789_final_epoch.model` | `ad6a4d416d051619c68f3be7f148725af421337703e6752643e47f44b91e659f` | same run directory, `broad_roster_ft_seed789_final_epoch_run-789.model` | `8635713a42ff113e4bb9e329e903db223ac2291e60a46b6172684dcac83d2278` |

The log lines identify the `_run-{seed}.model` paths as the immediate checkpoint export. The canonical alias is separately named and matches the prior manifest. R3 does not assert whether the two files are byte-identical or equivalent; their hashes are different, and both identities are preserved. The compiled model SHA values match prior per-seed provenance.

## Job and training evidence

- Seed 123 preflight: actual `SLURM_JOB_ID=31584299`.
- Seed 456 preflight: actual `SLURM_JOB_ID=31585681`, `array_task=456`. The task plan/log filename also encode array parent `31585322`; R3 retains both parent and actual job ID instead of carrying forward the earlier unresolved conflict.
- Seed 789 preflight: actual `SLURM_JOB_ID=31585322`, `array_task=789`.
- Each preflight states `max_epochs=1000`, the three dataset hashes, Foundation hash and target atomic numbers. The seed plan supplies the intended MACE hyperparameters. The only checked-in Slurm script is an earlier template, not the exact final submission script, so R3 marks that limitation rather than claiming command-line-level execution proof.
- Current archived logs were read directly. Lines 1061–1067 show epoch 999 training completion, checkpoint load, model export and compiled export; lines 1071–1084 report train/valid/test metrics, and line 1085 records `Done`. The R3 metric rows are log-reported, not independently recomputed. Test scope is 767 configurations (log line 22); train/validation sample counts are not asserted.
- No fresh Slurm accounting query was available at packaging time. Log completion is an execution signal only.

## Metrics and status limits

Metric units are RMSE energy in meV/atom, RMSE force in meV/angstrom, and relative force RMSE in percent. All 27 metric observations are preserved. A run finishing epoch 999, finite metrics, hashes, and model exports do not establish scientific acceptance. Broad-roster values should not be generalized beyond this one task or pooled as a complete matrix.

Intermediate epochs 0–998 are intentionally not enumerated, read, or hashed here; their retention/deletion is outside this sidecar. The database includes only compact metadata. No checkpoint, model, dataset, or trajectory payload is tracked in Git.

## Build and validation

From the repository root:

```sh
python3 analysis/revision1_evidence_bridge_20261126/cross_element_checkpoint_r3_20261201/build_snapshot.py
```

The builder uses embedded compact metadata and creates only SQLite/TSV/manifest files; it never opens raw payloads. It checks `PRAGMA quick_check`, `PRAGMA foreign_key_check`, and expected row counts. Do not rerun it to refresh payload hashes: the recorded payload SHA values came from one-time external verification and preflight/manifests as indicated in each row.
