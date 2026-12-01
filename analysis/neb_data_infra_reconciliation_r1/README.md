# `neb_data_infra` source reconciliation R1

This additive sidecar preserves three distinct versions of
`/scratch16/pclancy3/yi/neb_data_infra/neb_database.json`. It does not select a
canonical JSON, modify the Rockfish checkout, copy raw NEB payloads into Git,
or make a scientific-acceptance decision. The SQLite snapshot stores a compact
row summary, source hashes, field-level variant differences, file locators,
and exact identity links; it omits `images`, `iterations`, and trajectory arrays.

## Pinned source variants

| Variant | Rockfish source | SHA-256 | Bytes | JSON rows | State |
|---|---|---|---:|---:|---|
| `COMMITTED_HEAD` | `neb_data_infra@2c3e46adf17e3c17b0e7695dfbfb330809635827:neb_database.json` | `09e571828271a81ebcdedc013b434a194243b6f3f60e68c641bc347af2e30e7a` | 10,744,360 | 45 | committed object |
| `WORKING_TRACKED` | `/scratch16/pclancy3/yi/neb_data_infra/neb_database.json` | `0e11b08022e5c6a8af863bf0ac728996762110b81d54ecef8b57563282f62052` | 10,745,148 | 45 | modified tracked file |
| `UNTRACKED_UPDATED` | `/scratch16/pclancy3/yi/neb_data_infra/neb_database_updated.json` | `f11208b25bc536259d4709ff6d9ef0e8b7a360561cacc97fb2ceb4f1fe8e1237` | 10,744,481 | 45 | untracked file |

The hashes and source metadata are in `SOURCE_CAPTURE_MANIFEST.json`; the
queryable copies of each calculation summary are in `neb_data_infra_reconciliation_r1.sqlite`.
The original JSON files remain on Rockfish. No raw 10 MB JSON database is
checked into MigrationBench.

## Reconciliation findings

- The committed object and both live JSON files each contain 45 calculation
  rows. The README says 48 calculations, including 14 `2layer` records; each
  JSON version declares 45 rows and has 11 `2layer` records. The 3-row gap is
  unresolved; no rows are synthesized.
- The README reports 7 calculations with missing inputs. The current tracked
  JSON has 7 rows whose `missing_inputs` list is non-empty. Its JSON also
  enumerates 18 missing file locators (six each for `neb_in`, `pw_1_in`, and
  `pw_2_in`); these are different counting grains, not a 7-versus-18 row gap.
- `HEAD` versus the current tracked JSON differs in five records:
  `2layer/2D_421_neb_1..5` change `input_reconstruction.reconstructed` and add a
  `reconstructed_file` locator. The only other change is
  `metadata.last_saved`.
- `HEAD` versus `neb_database_updated.json` has no calculation-record changes;
  its metadata differs in `last_modified`, `last_saved`, and the declared
  `sources.my_source: 1` tally. That tally has no matching calculation row.
- Across the current tracked database, 43 of 45 rows have
  `is_converged=false`, two have no value, and five rows report
  `SCF_FAILED` with SCF warnings. Empty inputs, unverified locators, and
  convergence states remain explicit.

These are separate source snapshots and diagnostic outputs. A stored barrier,
`JOB DONE`, or exact byte identity does not establish convergence or publication
acceptance.

## Exact Revision 1 QE file bridge

`ROCKFISH_QE_HASH_BRIDGE.tsv` records the `/data/pclancy3/yi/.../neb_1..5`
`neb.out`, `sb2te3.dat`, and `sb2te3.xyz` files. All 15 current Rockfish files
were SHA-256 and size matched against the 15 tracked MigrationBench files under
`data/raw_compact/revision1/81_atom_2D_421_Diffusion_traj/neb_N/`; the same
hashes occur in `registry/artifacts.sha256`. The bridge is `EXACT_SHA256_MATCH`
for identity only. It does not validate input completeness, QE convergence,
barriers, geometry claims, or a Table S5 cell. Its link scope is the source set
to the Table S5 claim-matrix item: registry `FULL_VALUES`, reproduction
`PASS`, lineage `PARTIAL`. The sidecar records that exact item and its existing
source pointer, but does not create cell-level claim links.

Five small reconstructed `neb.in` files remain in the Rockfish
`neb_data_infra/reconstructed_inputs/2D_421_Diffusion_traj/` folder. Their
hashes and intended `/data` target paths are in
`ROCKFISH_RECONSTRUCTION_HASHES.tsv` and the SQLite table
`reconstruction_artifact`. The README calls the Scratch16 copies authoritative
until they are copied back; the current JSON instead records the planned `/data`
target. This sidecar keeps those locations distinct and labels each input
`RECONSTRUCTION`, with `exact_historical_parity=0`.

## Build from the Rockfish sources

The builder needs temporary JSON copies outside the repository; it validates
their exact SHA-256 and size against the capture manifest before extracting
compact rows. The source JSON files are never added to this repository.

```bash
mkdir -p /tmp/neb-data-infra-r1-inputs
ssh rockfish 'source /etc/profile.d/modules.sh && module load git/2.42.0 && git -C /scratch16/pclancy3/yi/neb_data_infra show HEAD:neb_database.json' \
  > /tmp/neb-data-infra-r1-inputs/committed_head_neb_database.json
scp rockfish:/scratch16/pclancy3/yi/neb_data_infra/neb_database.json \
  /tmp/neb-data-infra-r1-inputs/working_neb_database.json
scp rockfish:/scratch16/pclancy3/yi/neb_data_infra/neb_database_updated.json \
  /tmp/neb-data-infra-r1-inputs/untracked_neb_database_updated.json
python3 analysis/neb_data_infra_reconciliation_r1/build_snapshot.py \
  --source-dir /tmp/neb-data-infra-r1-inputs \
  --mb-root /path/to/MigrationBench \
  --output /tmp/neb_data_infra_reconciliation_r1.sqlite
```

`--output` must be a new path; the builder refuses to overwrite an existing
snapshot. It validates all 15 MB file hashes against both the Rockfish hash
manifest and `registry/artifacts.sha256`, verifies all three row sets and
records, and runs `PRAGMA quick_check` plus `PRAGMA foreign_key_check`.

The exact source artifact files and reconstruction inputs are not needed to
query the checked-in summary snapshot. To independently refresh their hashes,
run `sha256sum` on only the 15 paths in
`ROCKFISH_QE_HASH_BRIDGE.tsv` and the six small files in
`ROCKFISH_RECONSTRUCTION_HASHES.tsv`, then create a new date-stamped capture
instead of replacing this R1 record.

## Schema boundary

The Rockfish checkout's `schema.py` defines the Python/Pydantic domain model for individual NEB calculations; it is not a relational database schema and does not supply a SQLite catalog for cross-variant lineage. The sidecar SQL schema below is an additive reconciliation schema for these three captured observations. It preserves the source model fields needed for comparison and keeps workflow locators and scientific status separate; it does not replace or declare a canonical upstream schema.

## SQL queries and schema

`schema.sql` defines the additive query schema; `queries.sql` contains Q01–Q10:
source versions, per-protocol status, row-level changes, metadata changes,
unresolved locators, the exact R1 file bridge, and reconstruction inputs. To
query the committed snapshot:

```bash
sqlite3 analysis/neb_data_infra_reconciliation_r1/neb_data_infra_reconciliation_r1.sqlite \
  < analysis/neb_data_infra_reconciliation_r1/queries.sql
```

The MigrationBench paper asset registry only previously recorded this directory
as a partial storage location. `data/collaborator_dft_neb/` is a different
source dataset and is not used here. This sidecar is the isolated, queryable
reconciliation layer; future integration should retain `variant_id` and exact
source hashes rather than overwrite the paper's existing NEB records.
