# QE `*.mixN` reproducibility review — `/data/pclancy3/yi`

Review date: 2026-11-23 UTC. Read-only review. Candidate membership and sizes come from the R04 metadata-only inventory. Small input, script, log, output, and pseudopotential files were hashed with `sha256sum` on Rockfish; large `.mixN` payloads were not read or hashed. No remote files were changed.

## Candidate matrix

| Run | `mixN` files | Logical bytes | Allocated bytes | Successful job / exact script | Input and completed output |
|---|---:|---:|---:|---|---|
| Benchmark 441 | 96 | 511,786,080 | 515,899,392 | `6567243`, `sl-emr.scr` | `supercell_4x4x1.in`; `relax.out` |
| Edge move 2 | 192 | 4,192,995,456 | 4,202,692,608 | `5990677`, `sbatch-workflow-rf.slurm` | `relax.in`; QE output `relax.out`; retained derived file `relax.xyz` |
| Edge move up | 96 | 2,795,387,616 | 2,799,697,920 | `5614979`, `sbatch-workflow-rf.slurm` | `relax.in`; QE output `relax.out`; retained derived file `relax.xyz` |
| Raw discovery relax | 48 | 923,690,592 | 924,844,032 | candidate copy contains log `6181656`; `sbatch-relax.slurm` | `relax.in`; `relax.out` |
| **Total** | **432** | **8,423,859,744** | **8,443,133,952** |  |  |

The selected batch scripts write `relax.out`; they do not generate the retained edge `relax.xyz` files. The exact absolute candidate directories, successful input/script/log/output paths, and their SHA256 values are in [`mix_candidate_reproducibility_matrix.tsv`](mix_candidate_reproducibility_matrix.tsv). The hash/size manifest includes each pseudopotential and the benchmark post-processing scripts in [`small_evidence_sha256.tsv`](small_evidence_sha256.tsv). The four scheduler accounting rows are in [`sacct_successful_jobs.tsv`](sacct_successful_jobs.tsv); the command and unmodified raw output are preserved in [`sacct_successful_jobs_20250601_20250701.attempt4.raw.txt`](sacct_successful_jobs_20250601_20250701.attempt4.raw.txt).

## Slurm accounting confirmation

A read-only, date-bounded `sacct` query for 2025-06-01 through 2025-07-01 returned all four jobs as `COMPLETED`, exit code `0:0`. Start/end fields were rendered in UTC by setting `TZ=UTC` because this `sacct` client did not accept `--utc`.

| Job ID | State / exit code | Start UTC | End UTC |
|---|---|---|---|
| 6567243 | COMPLETED / 0:0 | 2025-06-25 21:24:36 | 2025-06-27 07:19:16 |
| 5990677 | COMPLETED / 0:0 | 2025-06-20 15:03:07 | 2025-06-21 08:25:50 |
| 5614979 | COMPLETED / 0:0 | 2025-06-18 14:26:14 | 2025-06-20 14:21:13 |
| 6181656 | COMPLETED / 0:0 | 2025-06-22 03:31:06 | 2025-06-22 03:52:51 |

For benchmark job 6567243, the `sacct` job name is `sl-emr.scr`, and the successful script is `/data/pclancy3/yi/flare-data/1-Cr-Sb2Te3/1.pwrelax/0.benchmark/0-size-effect/1.PBE/441/sl-emr.scr`. It loads `intel/2023a` and runs the QE executable from `/scratch16/jcombar1/QE731/2023/qe-emr/bin`, using `supercell_4x4x1.in` and writing `relax.out`. The alternative file `sbatch-relax.slurm` is not the script for job 6567243; it uses QE 7.2 and, after QE, calls a post-processing shell script under `/scratch16`.

The two edge jobs have matching `sacct` WorkDir values, successful scripts, and completion logs. The raw-discovery candidate directory has a copy named `slurm.6181656` and its output mtime matches that job end, but `sacct` records a different, now-missing WorkDir. Keep this linkage `PROVENANCE_PARTIAL` until the path movement/copy is evidenced. Its current input and script can be used for a fresh rerun, but they do not prove the current `.mixN` set belongs to job 6181656. All four current inputs omit `restart_mode='restart'`; a clean fresh calculation can be run if external executable and pseudopotential dependencies remain available and are recorded.

## Pseudopotential dependencies and scope

- Benchmark 441 sets `pseudo_dir='~/pseudo'`; the account home resolves to `/home/ycao73/pseudo`. The referenced Te, Cr, and Sb UPF files all exist. Exact sizes and hashes are in the evidence manifest.
- Edge move 2, edge move up, and raw discovery point to `/home/ycao73/ONCVPseudoPack/SG15_v1.2/UPF/PBE/`. The referenced Cr/Sb/Te UPFs exist; raw discovery requires Cr only. Exact sizes and hashes are in the evidence manifest.
- These pseudo files are outside `/data/pclancy3/yi` and outside the `/data` and `/scratch4` roots in the current cleanup scope. The benchmark's QE 7.3.1 executable and post-processing scripts are also outside that scope under `/scratch16`.

## Benchmark post-processing pointer

The alternate `sbatch-relax.slurm` contains a separate post-processing call:

`sh /scratch16/pclancy3/yi/FLARE/sb2te3-cr2te4/01_py/1.vc-relax_pp.sh`

That shell script invokes `1.out2in.py`, `1.vdw_distance_vcrelax.py`, and `plot_energy_vcrelax.py`. They read `relax.out` in the current working directory and write derived structure/CSV/plot files there. None reads `.mixN`. The successful job 6567243 via `sl-emr.scr` did not invoke this post-processing chain; the script remains an external optional post-processing path, not evidence that it was part of that exact job. Removing only `.mixN` does not remove an input to either the QE fresh rerun recipe or this post-processing chain, provided `relax.out` is retained.

## Catalog status and recommendation

The pre-import catalog query found no exact `workflow_run` or `reproduction_recipe` rows for these four directories. Register the canonical project/run identities, the successful Slurm IDs, exact input/script/log/output locations and hashes, module/QE executable versions, and external pseudo dependencies before cleanup. Preserve the small scheduler logs and completed outputs. Treat the 384 benchmark/edge `.mixN` files as cleanup candidates after recipe registration. Hold the 48 raw-discovery `.mixN` files until the accounting WorkDir mismatch is reconciled or the files are registered as an independently reproducible, provenance-partial artifact set. This review does not authorize removing `out/*.save`, `*.bfgs`, other restart files, density data, logs, or any other outputs.
