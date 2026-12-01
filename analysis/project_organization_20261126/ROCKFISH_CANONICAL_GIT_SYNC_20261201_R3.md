# Rockfish canonical Git sync — R3

**Applied:** 2026-12-01 UTC.
**Scope:** only `/scratch16/pclancy3/yi/MigrationBench` and `/scratch16/pclancy3/yi/X-FORCE`.

| Repository | Prior main | Merged PRs in bundle | New main | Local status after update |
|---|---|---|---|---|
| MigrationBench | `eb50cc99cb55fc191248218ab6df479ad881e2e0` | #57, #58 | `bceb342aa538d557549f1409c00fb1cac60daecf` | clean `main...origin/main`; only local branch `main` |
| X-FORCE | `47fa8fd825a426daf75c906059644803cce0275e` | #16, #17 | `8e7be2d461152a3c2bfcc7a6a2a3c86fd482f18b` | clean `main...origin/main`; only local branch `main` |

Before updating, both checkouts were verified clean on `main`, and each bundle's prerequisite matched the checkout's old main. Git 2.42.0 was loaded from the Rockfish module system. The bundles were verified in each target repository, fetched into `origin/main`, and applied with `git merge --ff-only`. The final branch, commit, status, and local-branch checks passed. No force update or checkout overwrite was used.

## Transfer artifacts

Stored in `/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/canonical_mainline_sync_20261201_r3/`:

| Bundle | Bytes | SHA-256 |
|---|---:|---|
| `migrationbench_update_20261201_r3.bundle` | 5,276 | `d87579ec84d48537259b79617f48f3aa6f1b0b4b5b70d43dda616bee6c1fa301` |
| `xforce_update_20261201_r3.bundle` | 5,270 | `f313f0d2e85f15874228f64217b63d822ee92be909403b77b8e60085d8052bb5` |

The MigrationBench bundle includes the current project-map root pointer and QMB08; the X-FORCE bundle includes the refreshed MigrationBench main pin and QMB08 reuse guide. After synchronization, the canonical MigrationBench checkout executed its registered QMB08 against the pinned read-only federation: 120 unique Figure 5 cells; 40 primary, 5 diagnostic-only, 75 supporting; 42 exact-SHA match rows across six DUAL-X models; 24 missing-SHA rows; and 54 rows without an exact DUAL-X model match. All source status fields were populated. This is a cell-preserving crosswalk to the submitted 15×8 slice, not a complete MigrationBench matrix.

## Scope and limits

This receipt certifies Git synchronization, not scientific acceptance or a complete data inventory. It does not claim a current recursive filesystem scan. The canonical archive databases and science payloads were not modified by this Git update. The smaller R1/R2 receipts remain historical records of their own prior ref updates.
