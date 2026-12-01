# MatPES-PBE-OMAT-FT 1 ns status SQL sidecar (R1)

This additive sidecar records the 2026-12-01 Rockfish status refresh for the
1 ns MD campaign. It is a compact status/provenance index; raw model, input,
trajectory and metric payloads remain at the absolute Rockfish paths in the
database.

## Status boundary

The final status file says the run reached step 1,000,000, and both recorded
Slurm jobs ended `COMPLETED` with exit `0:0`. Those are operational results.
The scientific acceptance state remains `NOT_ACCEPTED_EVIDENCE_INCOMPLETE`.
The preserved R1 chain audit omitted the final segment, treated an absent
force array as zero force, and could not establish finite energy. The R2
capture records the final 82-frame segment and confirms the continuation
metrics file is absent. None of these records supports promotion of Dxy or a
claim of transport acceptance.

## Package contents

- `source_snapshots/`: byte-preserved JSON status and historical R1 audit.
- `schema.sql`: normalized snapshot, assets, jobs, metrics and evidence gates.
- `build_database.py`: deterministic logical rebuild from the pinned JSON.
- `matpes_md_status_r1.sqlite`: generated queryable database.
- `queries.sql`: example inspection queries.
- `snapshot_manifest.json`, `SHA256SUMS`: content identities and checks.

## Rebuild and verify

Run `python3 build_database.py`, then use Python's standard `sqlite3` module
to check `PRAGMA quick_check` and `PRAGMA foreign_key_check`. The database
contains four registered trajectory segments, model/input hashes, four
metrics-file records (including the missing continuation metrics path), two
Slurm job records and explicit gate outcomes. It intentionally does not
invent missing energies, forces, metric rows or acceptance links.

The SQLite file is an auxiliary snapshot and is not attached to the existing
federation because that federation is at the SQLite attachment cap.
