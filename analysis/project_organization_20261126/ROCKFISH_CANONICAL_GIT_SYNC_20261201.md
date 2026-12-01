# Rockfish canonical Git synchronization (2026-12-01)

## Scope and procedure

Only the two canonical repositories under `/scratch16/pclancy3/yi/` were inspected. Both had a clean worktree before synchronization. The Rockfish login image had no Git executable or module, so a temporary Git 2.45.2 binary was built under the personal Scratch16 audit directory from the official `git/git` v2.45.2 source archive (source tar SHA-256 `8422abc4a16e389220d8da15e12d712f4e6219846ddd8b112e9b31f3087ddf9b`). The binary was used for native Git bundle verification, fast-forward fetch/merge, status and `fsck`; it was not installed into either project.

The source commits were fetched from the local clones already tracking GitHub `main`, packaged as incremental Git bundles with the prior Rockfish heads as prerequisites, transferred to Scratch16, verified there, and applied with `git fetch` plus `git merge --ff-only`. No archive payload or tracked worktree content was overwritten by a file copy.

| Canonical checkout | Rockfish head before | GitHub source head in this sync | Rockfish head after | Final worktree/refs |
|---|---|---|---|---|
| MigrationBench | `2e1931fdb17396b64f5361f7032c6a8de9eb3117` | `d1f2c58080b0f23b17eb4fb153ef6f0c0b93b9ec` | `d1f2c58080b0f23b17eb4fb153ef6f0c0b93b9ec` | clean; local `main` and `origin/main` agree; only branch ref is `main` |
| X-FORCE | `d838c170d549f85a5d2f58b974596c16b14d29fe` | `c617a6732ec1687a4c11042ffaa759a808613bfa` | `c617a6732ec1687a4c11042ffaa759a808613bfa` | clean; local `main` and `origin/main` agree; only branch ref is `main` |

## Transfer evidence

The incremental bundles are retained under `/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/canonical_mainline_sync_20261201/transfer_bundles/`. Both passed `git bundle verify` on Rockfish and had their required old commit already present.

| Bundle | Bytes | SHA-256 |
|---|---:|---|
| `MigrationBench_main_20261201.bundle` | 80,504 | `06772046e7ece0512f01670db6bc23195bfcb1c877f6fc6afd04ef2f8f451a32` |
| `X-FORCE_main_20261201.bundle` | 2,126,095 | `5b5b62a9658357203d232bce26650f1a518e9d396b50439141a10ed9093cff5d` |

`git fsck --full --no-reflogs` reported no corrupt or missing objects. It surfaced two unreachable commits, both mapped before branch cleanup:

- MigrationBench `c413a47b87aa30a1f300ef17469dc4457512de05`, “Add Revision 1 lineage overlay R2 interface”: the exact four-file subtree matches the later merged `feb32884` (`#23`) content. It has no unique delta and remains only as an unreachable historical object.
- X-FORCE `2072e430d97aab2a2a836077919df924d25df108`, “docs: map MigrationBench evidence reuse in DUAL-X”: its sole file is in `main` at `xforce/docs/revision1_dualx/MB_REUSE_AND_DIAGNOSTIC_LOOP.md`, updated by `1a96e17` with the current Q35–Q43 query mapping. The older query ranges are superseded; no unique file needs import. The object remains unreachable and was not pruned.

X-FORCE also had two stale branch configuration sections after all branch refs were gone; those config entries were removed. No `git gc` or pruning was run.

This is a dated sync receipt: GitHub and Rockfish can advance independently after the recorded heads. The corresponding post-report sync receipt and retained bundle manifest are stored beside the bundles on Scratch16.
