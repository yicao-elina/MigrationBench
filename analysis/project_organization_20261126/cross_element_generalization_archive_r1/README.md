# Cross-element broad-roster MACE run archive R1

The three completed Revision 1 broad-roster fine-tunes are centralized under:

`/scratch16/pclancy3/yi/MigrationBench_data_archive/campaigns/cross_element_generalization_20261004/`

The former top-level paths remain as relative symlinks, so scripts and recorded paths continue to resolve:

- `/scratch16/pclancy3/yi/cross_element_generalization_seeds_20261004` → `MigrationBench_data_archive/campaigns/cross_element_generalization_20261004/cross_element_generalization_seeds_20261004`
- `/scratch16/pclancy3/yi/cross_element_generalization_final_20261004` → `MigrationBench_data_archive/campaigns/cross_element_generalization_20261004/cross_element_generalization_final_20261004`

The same-filesystem move did not copy or delete the 3,036 files. Counts and logical bytes were checked after the move against the 2026-12-01 owner-only inventory; full details are in [`ARCHIVE_MOVE_RECEIPT_R1.json`](ARCHIVE_MOVE_RECEIPT_R1.json) and the receipt at the archive destination. Original run scripts, preflight hashes, Slurm logs, all epoch checkpoints, final `.pt` checkpoints, `.model` exports and compiled exports remain together.

## Run lineage

All runs use the same `multit_grouped_A2_20261001/data_grouped_multiT` train/valid/test split and Foundation MACE input. Preflight SHA-256 values:

| Input | SHA-256 |
|---|---|
| `train.xyz` | `b240052d557fb27b41af6fb31ad80b25261d96f9667050ca83fcbdb922694f9b` |
| `valid.xyz` | `44d2877ccd9d4ddbf3c470d7a6c5f2b794802a9b03444d211b89237df99dd117` |
| `test.xyz` | `5adcf16c7220eae90bd2d9a9f792e2dce281e1300bdbb86054ef94e255188648` |
| Foundation model | `e618ad582b84239905b9c3b77ce6e9ce111b0ecd1533223a1a6aac7a696b8aa0` |

Configuration in both Slurm scripts: MACE, 32 channels, `max_L=1`, `r_max=6.0`, `128x0e + 128x1o`, batch size 32 (validation 16), 1,000 epochs, EMA 0.99, forces weight 10, energy weight 1, stress weight 0, seeds 123/456/789, and atomic numbers `[3,11,23,24,25,29,35,42,51,52,55,82]`. `save_all_checkpoints` and `keep_checkpoints` were explicitly enabled.

| Seed | Job evidence | Final checkpoint used | Test RMSE E (meV/atom) | Test RMSE F (meV/Å) | Run log |
|---:|---|---|---:|---:|---|
| 123 | job `31584299` | epoch 999 | 27.8 | 492.5 | `cross_element_generalization_final_20261004/logs/mb-broad-final-31584299.out` |
| 456 | array task 456; preflight records job `31585681` | epoch 999 | 25.8 | 310.8 | `cross_element_generalization_seeds_20261004/logs/mb-broad-seed-31585322_456.out` |
| 789 | array task 789; preflight records job `31585322` | epoch 999 | 31.8 | 1069.7 | `cross_element_generalization_seeds_20261004/logs/mb-broad-seed-31585322_789.out` |

All three logs say training completed, loaded epoch 999 for evaluation, exported a model, computed train/validation/test metrics, and ended `Done`. The test metrics differ materially across seeds; this is evidence for one broad-roster task slice, not a complete MigrationBench matrix or a universal model ranking. The run/evaluation values still need exact output-model hashes and integration into the main SQL bridge before they are described as fully queryable results.
