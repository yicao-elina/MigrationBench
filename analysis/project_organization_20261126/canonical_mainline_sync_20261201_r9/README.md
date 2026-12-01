# Canonical Scratch16 sync R8/R9

The MigrationBench and X-FORCE Scratch16 canonical checkouts were fast-forwarded from their prior main heads to the GitHub heads after PR #85, #86 and X-FORCE PR #29 merged. Each incremental bundle was verified remotely, applied with `git merge --ff-only`, and checked for clean worktree, exact head/tree, local `main` only and Git connectivity. The temporary Git 2.45.2 build was deleted after use; its source archive and checksummed cleanup receipt remain.

See the two repository sync receipts and temporary tool cleanup receipt. Bundle files remain next to the Rockfish checkouts in their project data archives.
