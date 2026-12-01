# Legacy workspace comparison R50

Read-only expanded comparison of the dirty desktop checkout `/Users/alina/Documents/ChatGPT/Wiley-MigrationBench` against verified GitHub MigrationBench `main` at `967c440b5841dde567951ef442cf8fb604d9a115`.

- `legacy_expanded_path_inventory.tsv`: one row per expanded path, status group, byte count, coarse class, canonical relation and canonical counterpart where matched.
- `legacy_226_groups_inventory.json`: group-level rollups.

The 12,739 paths include 12,732 regular files. For text/source files at or below 20 MB, the audit used safe content hashing to identify byte-identical files at the same or different paths. Large scientific payloads, images and PDFs were not content-hashed. Therefore absent-path counts and unhashed overlaps do not establish unique or duplicate scientific content. This is an at-capture comparison; the legacy working tree may continue changing. Do not use it as deletion authorization.
