# Scratch16 hierarchy and environment archive delta — R41

**Direct-root scan:** 2026-12-01T06:39:01Z. **Git synchronization checkpoint:** after PR #70 and R15 at 2026-12-01T06:40:40Z. R41 records the fresh direct-root scan after relocating one unmapped SIF container and adds its archive receipt to the code-side inventory.

## Current hierarchy and mainlines

Use [R37](PROJECT_AND_FOLDER_STATUS_20261201_R37.md) for the project folder tree and [R40](PROJECT_AND_FOLDER_STATUS_20261201_R40.md) for the current root-file ledger and divergent bundle disposition. The current Scratch16 project roots include the two canonical code repositories and data archives, dated campaign workspaces, and a new neutral software area:

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                    canonical MigrationBench main
├── MigrationBench_data_archive/       evidence, SQL snapshots, model/run archive, receipts
├── X-FORCE/                           canonical DUAL-X main
├── X-FORCE_data_archive/              DUAL-X payloads and SQL snapshots
├── shared_infrastructure/
│   └── software_environments/
│       └── unmapped_r1_20261201/      retained R 4.4.2 container; exact project unresolved
├── dualx_al_20261129/                 indexed DUAL-X workspaces
├── revision1_migrationbench_runs/     MB Revision 1 campaign outputs
├── cross_element_generalization_*/    shared training/evaluation campaign
├── NEB/, DFT/, grouped-A2/, MD/, Scratch-Lmax1/
├── intercalation_r0r1_20261130/       active physical campaign
├── intercalation_switch_audit_20261130/ frozen audit and held pilots
└── other separate material/tool project roots
```

At the R15 checkpoint, MigrationBench main was `bec8fcf6a6036b9b27a5036f67b2709237f9adf8` after PR #70; X-FORCE main was `dcf4d7a7567481347b6aac0106aceacf6dfee8bb` after PR #23. PR #70 adds the missing archive README and does not change the direct-root inventory. The Scratch16 fast-forward receipt is MB R15; the X-FORCE pointer sync is R9.

## Current direct-root snapshot and this relocation

The direct-child-only metadata scan at `2026-12-01T06:39:01.325435Z` found **104 regular files / 36,844,706 logical bytes** under `/scratch16/pclancy3/yi`. The row-level TSV, SQLite and read-only queries are in [`scratch16_root_files_r4/`](scratch16_root_files_r4/README.md): 6 mapped, 50 partial, 5 unmapped and 43 conservative possible-active-use holds. SQLite has 104 rows, matching byte sum, `quick_check=ok`, and zero foreign-key violations. Remaining root payload contents were not read or hashed.

After the earlier cleanup-script and divergent-bundle archives, the 343,195,648-byte `r-base_4.4.2.sif` was moved from the direct root to `/scratch16/pclancy3/yi/shared_infrastructure/software_environments/unmapped_r1_20261201/`. The change was a same-filesystem rename after size/SHA validation, not deletion. SHA-256 is `455710d1efd608719ef88ed78f69451544c03bf217fd1068979bcf7a9f58dd14`; mode `0755` and mtime were retained. The direct root count fell by one and its logical path sum by 343,195,648 bytes; the payload still occupies Scratch16 and quota release was not measured.

No exact filename reference was found in tracked MigrationBench or X-FORCE source, and the root Jupyter launcher uses the cluster `jupyterlab` module. Historical use is not ruled out, so the image remains in an `unmapped` retention area. The source path, new path, hash, mode, and mtime are in [`software_environment_archive_r1/ARCHIVE_RECEIPT.json`](software_environment_archive_r1/ARCHIVE_RECEIPT.json).

## Unresolved root-level science objects

The remaining direct-root evidence is smaller but not yet fully linked. It includes the 32.98 MB QE-style PDOS output, six MSD/VACF exports, NEB/MACE/Scratch-Lmax1 scripts and launchers, and the basin-switch tar containing a manifest, job table, submit script, trajectories, extxyz and logs. Four exact-SHA duplicates (three X-FORCE sidecars and the MB SOAP/PCA helper) also remain in place pending direct-reference closure. These items stay held until exact run, input, source, and current-path mappings are resolved.

The PDOS filename contains `wfc`, but the archived November 24 restart inventory explicitly marks this file `wfc_restart_exact=false`; it is not part of the deleted or held restart pool on that basis. No scientific result or claim status changes in R41.

## Continuing decisions

The remaining owner-level decisions listed in R36/R40 are unchanged: 2,997 un-hashed intermediate MACE checkpoint retention; eight intercalation WFC restart retention; three grouped-A2 duplicate path retirement after process checks; authoritative Overleaf source; dirty desktop-worktree reconciliation; and whether to archive the separate DUAL-X repository. The divergent MigrationBench bundle remains archived for selective evidence reconciliation, not wholesale merge.
