# Remaining QE .mixN candidate triage — 2026-11-23

## Scope and result

This read-only follow-up covers /data/pclancy3/yi and excludes the 432 paths already in yi_qe_mix_reproduction_manifest_20261123.json. The remaining exact QE .mixN set contains **1,544 files in 18 output directories**, with **8,313,215,328 logical bytes** and **8,342,470,656 allocated bytes**. **392 files are empty**; the other 1,152 files contain all of the potential storage return.

**No remaining group is deletion-eligible now.** All 1,544 paths have catalog artifact rows classified UNCLASSIFIED, but there are **0 run_artifact links and 0 cleanup-batch links** for them. The existing DFT-NEB SQLite and November MigrationBench asset-registry snapshot have no matching source paths for these roots.

## Highest-confidence follow-up groups

Two single-image groups have the clearest fresh-start route: V_ql_mid_te-ql_deep_primary-primary/out/sb2te3_4 (job 25090139) and V_ql_shallow-ql_mid_high_primary-primary/out/sb2te3_4 (job 25090135). Together they contain **192 .mixN files, 1,847,381,184 logical bytes, and 1,849,688,064 allocated bytes**. For each, sacct WorkDir exactly matches the run directory, the submit line is sbatch slurm-neb.slurm, the state is COMPLETED/0:0, and the submitted neb.in and sibling neb.dat both set restart_mode=from_scratch. The Slurm script, endpoint inputs, path input, NEB input, QE 7.2 module command, and SG15 PBE pseudopotential directory remain present.

These two groups remain **HOLD pending SQL recipe registration and a scientific quality boundary**. Both neb.out files say JOB DONE but warn that SCF convergence was not achieved on image 4; the image-4 PW.out says convergence was not achieved after 400 iterations. The .mixN histories may be useful for continuing that exact failed image. If discarded under the user's fresh-start policy, retain the convergence warning in the run status and quality-gate rows; do not describe this NEB result as converged or publication-ready.

## Hold groups

- **Restart-mode NEB candidates:** 14 directories have neb.in with restart_mode=restart, including the 0-data-collection paths and the multi-attempt 3.neb/1.Gap-Center workflow. The candidate .mixN files are in NEB image output trees. Current input/scripts depend on restart state, and multiple logs or neb_runN outputs share some out/ trees. These need exact run-version, inputs, dependencies, downstream use, and clean-start recipe mapping before cleanup. One candidate's separate neb.dat says from_scratch while the submitted neb.in says restart; the Slurm script uses neb.in.
- **Cr-in-gap empty restart placeholders:** charged_4/spin/out and spin/mag1/out each have four zero-byte .mixN files. They produce no storage release; their exact run and output relation is not cataloged.
- **No exact .mixN path references were found in the selected per-run input, script, or manifest-style text files**, but the restart setting is direct evidence that most folders are continuing existing NEB state. Absence of a literal pathname reference does not prove an intermediate is disposable.

## Method

Candidate paths and sizes are from yi_wfc_mix_name_candidates_current_r04.tsv; current R04 metadata confirms the candidate groups. Read-only per-run scans captured nearby inputs, Slurm scripts, job logs, NEB outputs, path files, and retained structures. A selected text search checked inputs/scripts/manifest-style files for literal .mixN paths, restart_mode, and manifest references. The provenance catalog was queried by exact artifact key; every remaining candidate is UNCLASSIFIED and has no run or cleanup edge. The existing DFT-NEB database and November registry snapshot were searched for these roots and returned no match.

Jobs 25090135 and 25090139 were checked with date-bounded UTC sacct. Their WorkDirs and SubmitLine match. neb.out contains JOB DONE and the SCF warning, while image 4 PW.out reports failure to converge after 400 iterations. No full SHA-256 has been computed for these remaining .mixN files; hash verification is required before any future cleanup batch.

No deletion, SQL write, Git change, or rerun was performed. Path-level evidence is in remaining_mix_candidate_triage_20261123.tsv, remaining_mix_directory_evidence_20261123.json, remaining_mix_rerun_evidence_20261123.json, and remaining_mix_reference_search_20261123.json.
