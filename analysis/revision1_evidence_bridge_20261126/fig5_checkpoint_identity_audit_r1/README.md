# Figure 5 fixed-sliding checkpoint identity audit — R1

This additive, read-only sidecar audits 24 submitted Figure 5 fixed-sliding cells whose `model_sha256` is NULL. It preserves that NULL and compares two independent identity observations: the single checkpoint SHA recorded for the same Figure 5 model/seed in its other six task cells, and the checkpoint SHA recorded by the source fixed-path sliding campaign for the matching family, seed, and path.

## Result

- The 24 cells are 12 model/seed groups × two fixed-sliding paths.
- Every group has six non-sliding Figure 5 cells with one consistent SHA.
- The matching raw fixed-path source group has 10 image records, one checkpoint SHA, and one path-geometry SHA.
- In all 12 groups, the fixed-path checkpoint SHA differs from the SHA in the other six Figure 5 cells.
- All 24 rows are therefore recorded as `IDENTITY_UNRESOLVED_DIFFERENT_HASHES`.

This result does **not** establish which checkpoint generated the Figure 5 sliding values. Model label, family, and seed do not resolve that identity conflict. The sidecar does not backfill the Figure 5 input, change any scientific or publication status, or promote the fixed-path raw rows into Figure 5 evidence.

## Pinned sources

| Source | Last-change commit | SHA-256 | Rows |
|---|---|---|---:|
| `paper/revision1/data_processed/current_release/fig5_corrected_input.tsv` | `cf18023f12c91850e95aa94495a076213e84e9f5` | `ee9d43cbb4f6141fb50730a073b25d0a71f6963379ab54614ebe4b17a5019ead` | 120 |
| `analysis/neb_seed_paired_heatmap_20261031/raw_input/NEB_FIXED_PATH_CAMPAIGN_20261024.tsv` | `8346a1998e7eb0794c00ec144d49a4a0f0841cbd` | `b4eba10181b7d2111681b1810370108bfd0038636034389c1513cfed09549bb4` | 240 |

The SQLite database stores the 24 Figure 5 cells, all six contextual cell IDs/column names/source lines and their common SHA, the raw path checkpoint and model/DFT geometry SHAs, the 10 raw source record IDs, the source-native status values, and immutable source pins. Its complete database identity and integrity results are in `snapshot_manifest.json`.

## Queries and rebuild

`queries.sql` provides:

- `QI01`: all 24 cells and their three distinct identity slots;
- `QI02`: counts by identity-audit status;
- `QI03`: exact source pins.

Rebuild into a new output path from the repository root:

```sh
python3 analysis/revision1_evidence_bridge_20261126/fig5_checkpoint_identity_audit_r1/build_identity_audit.py \
  --repo-root . \
  --output /tmp/fig5_checkpoint_identity_audit_r1.sqlite
```

The builder verifies both input hashes and source-file commits, expected input row counts, 12 groups, six contextual records per group, 10 raw records per path, one raw checkpoint and geometry hash per group, and the unresolved-different-hash outcome. It refuses to overwrite an existing output. `SHA256SUMS` covers the builder, schema, queries, README, database, and snapshot manifest.
