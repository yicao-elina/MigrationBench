# Rockfish canonical Git sync — R2

**Applied:** 2026-12-01 02:41 UTC.
**Scope:** only the existing canonical checkouts `/scratch16/pclancy3/yi/MigrationBench` and `/scratch16/pclancy3/yi/X-FORCE`.

| Repository | Prior main | Merged PR | New main |
|---|---|---|---|
| MigrationBench | `c102bed04ab20ee4a924b84552bd8d19a681f934` | [#55](https://github.com/yicao-elina/MigrationBench/pull/55), CI passed | `5dc899f4b5b5a5617fca55c2d81b463f71f5d694` |
| X-FORCE | `c617a6732ec1687a4c11042ffaa759a808613bfa` | [#15](https://github.com/yicao-elina/X-FORCE/pull/15), no checks were reported | `47fa8fd825a426daf75c906059644803cce0275e` |

Both targets were clean before synchronization, with only their `main` branch. Each bundle was verified against its expected old-main prerequisite, imported, and applied by `--ff-only`; no conflict or checkout overwrite occurred. Final Rockfish status was clean `main...origin/main`, with one local branch (`main`) in each repository.

## Transfer artifacts

Retained under:

`/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/canonical_mainline_sync_20261201_r2/`

| Bundle | Bytes | SHA-256 |
|---|---:|---|
| `migrationbench_update_20261201.bundle` | 51,377 | `fe50451030942f803385d1b8e7259ce8a57d6b6b20ffb40368dd200afb14d0f5` |
| `xforce_update_20261201.bundle` | 2,544 | `f9fe8aac194bcb51d380538535b83706ae3e01ce2a13543b8c5da5153a5dea76` |

Rockfish had no Git executable or module. A temporary Git 2.45.2 was built from `git-2.45.2.tar.xz` (source SHA-256 `51bfe87eb1c02fed1484051875365eeab229831d30d0cec5d89a14f9e40e9adb`) inside this audit directory solely to import the bundles and fast-forward the checkouts. The temporary `build/` and `git-install/` directories were removed after verification. The tiny bundles and this receipt remain as the synchronization evidence.
