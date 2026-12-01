# NEB data infrastructure visualization tools

This MigrationBench package contains a small, portable subset of the animation pipeline captured from Rockfish `/scratch16/pclancy3/yi/neb_data_infra/pp/`. It is intended for interactive **preview rendering** of a selected NEB trajectory. It does not provide the source database, original QE inputs/outputs, geometry payloads, or a scientific acceptance check.

## Provenance and source boundary

[`SOURCE_CAPTURE_MANIFEST.json`](SOURCE_CAPTURE_MANIFEST.json) records the Rockfish source checkout commit (`2c3e46adf17e3c17b0e7695dfbfb330809635827`), the source-file SHA-256 and byte size for each imported file, and the checkout state at capture time. The source checkout had no Git remote. Its README, database JSON, and three notebooks were modified; the database-updated JSON, `pp/`, reconstructed inputs, and tutorial plots/CSVs were untracked. Only the listed `pp/scripts` and `pp/configs/pov_settings.json` files were imported. Portability edits are enumerated in the manifest.

The 10 MB JSON database variants, raw NEB/QE files, five reconstructed `neb.in` files, generated GIF/frames, tutorial PNG/CSV outputs, original source README, and example shell wrapper were excluded. The three database source hashes and the existing compact SQL reconciliation remain available from MigrationBench; the SQL snapshot contains summaries and identity bridges, not the source JSON or full trajectory arrays.

See [`analysis/neb_data_infra_reconciliation_r1/`](../../analysis/neb_data_infra_reconciliation_r1/README.md) for the versioned SQLite reconciliation of the three JSON snapshots, 15 exact QE-file identity links, and five reconstructed-input hashes. The SQL package preserves the source variants separately and leaves scientific acceptance `NOT_ASSESSED`.

The Rockfish checkout's broader `collectors/`, `orchestrator.py`, `db_utils.py`, `schema.py`, upload utilities, and modified tutorial notebooks are not migrated here. They define a larger ingest/data-model workflow and need a separate ownership and schema review before being folded into MigrationBench. The notebook edits are recorded as source-boundary evidence only; their outputs and end-to-end behavior were not validated by this import.

## Usage

Select an explicit JSON snapshot, an exact calculation ID, and the source NEB directory. Put generated assets in an output directory outside the repository:

```sh
python3 tools/neb_data_infra/scripts/full_animation_pipeline.py \
  --db-path /path/to/selected/neb_database.json \
  --calc-id '2layer/2D_421_neb_1' \
  --neb-dir /path/to/neb_1 \
  --output-base /path/to/preview_output
```

The POV-Ray renderer reads [`configs/pov_settings.json`](configs/pov_settings.json). It uses the configured canvas, camera, color, bond-cutoff, lighting, and quality fields. The existing `fill_light` and `materials.finish` entries are retained from the source config but are not currently applied by the renderer. If POV-Ray is unavailable, the pipeline uses the Matplotlib renderer.

The scripts require Python plus NumPy, ASE, and Matplotlib; GIF assembly additionally requires FFmpeg or ImageIO and Pillow. Exact environment versions are not pinned here. Keep all generated images and metadata under the chosen output root; this repository package does not import or regenerate the captured Rockfish outputs.

Verify the imported package files with `cd tools/neb_data_infra && shasum -a 256 -c SHA256SUMS`. The source-file hashes in the capture manifest refer to the unmodified Rockfish files; the package checksum list refers to this imported/refactored version.

## Provenance limits

The generated metadata currently records database IDs, paths, frame indices, energy values, render settings, and the selected POV configuration hash. It does **not** hash the source XYZ/DAT files, database snapshot, renderer source at execution, generated frames/GIF, or software environment. It does not join a plotted mark to a Slurm job or attempt. A clean render is therefore a preview artifact, not evidence of NEB convergence, barrier validity, or a manuscript result. Add those links in the MigrationBench SQL/provenance layer before relying on any rendering scientifically.
