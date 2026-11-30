# QE `*.mixN` external dependency review

Review date: 2026-11-23 UTC. Read-only `stat`/small-text inspection on Rockfish. The small input, script, scheduler log, completion output, post-processing source, and pseudopotential files were hashed; large `.mixN` payloads were not read or hashed. No files were changed.

## Pseudopotentials

| Run(s) | Input `pseudo_dir` | Exact species files referenced by the input | Current status and size | Scope |
|---|---|---|---|---|
| Benchmark 441 | `~/pseudo`, resolving for `ycao73` to `/home/ycao73/pseudo` | `te_pbe_v1.uspp.F.UPF` (459,469 B); `cr_pbe_v1.5.uspp.F.UPF` (584,698 B); `sb_pbe_v1.4.uspp.F.UPF` (601,579 B) | Directory and all three regular files exist; owner UID:GID 3901:3001 | Outside the audited `/data/pclancy3/yi` subtree and outside `/data` and `/scratch4` roots |
| Edge move 2, edge move up | `/home/ycao73/ONCVPseudoPack/SG15_v1.2/UPF/PBE/` | `Cr_PBE_FR.SG15v1.2.UPF` (370,450 B); `Sb_PBE_FR.SG15v1.2.UPF` (356,202 B); `Te_PBE_FR.SG15v1.2.UPF` (320,714 B) | Directory and all three regular files exist; owner UID:GID 3901:3001 | Outside the audited `/data/pclancy3/yi` subtree and outside `/data` and `/scratch4` roots |
| Raw discovery relax Cr | `/home/ycao73/ONCVPseudoPack/SG15_v1.2/UPF/PBE/` | `Cr_PBE_FR.SG15v1.2.UPF` (370,450 B) | Directory and referenced regular file exist; owner UID:GID 3901:3001 | Outside the audited `/data/pclancy3/yi` subtree and outside `/data` and `/scratch4` roots |

All QE inputs and the selected Slurm scripts for these runs are within `/data/pclancy3/yi`. The pseudopotential files are external dependencies and should be registered by exact path, species, size, and hash before asserting reproducibility. This review confirmed path existence and size and captured their SHA256 values in `small_evidence_sha256.tsv`; it did not inspect their contents.

## QE executable locations and scope

- Edge move 2, edge move up, and raw discovery scripts call `/data/apps/extern/qe/7.2/bin/pw.x`. That shared executable is a 32,383,312 B regular file, UID:GID 1218:1002, with SHA256 `e893e4835199422ac09218709bab451b6d47620fdfaa873d135c582da028cb81` from the independent QE binary identity capture. It is shared software outside `/data/pclancy3/yi`; it is not a cleanup target.
- Successful benchmark job 6567243 prepends `/scratch16/jcombar1/QE731/2023/qe-emr/bin` to `PATH`. Its `pw.x` entry resolves to `/scratch16/jcombar1/QE731/2023/qe-emr/PW/src/pw.x`; the 95,592,408 B target is readable and executable, UID:GID 1003:0, SHA256 `3dbd5ddd59833bcc22f123e9b79ed734a287eed3ec140900c94309dbdce845e7`. This shared executable is outside the authorized `/data` and `/scratch4` roots. Its `QE731` path suggests QE 7.3.1, but the binary version string was not queried.
- Exact paths, sizes, hashes, permissions, and scope classifications are recorded in [`runtime_dependency_inventory.tsv`](runtime_dependency_inventory.tsv) and [`benchmark_pw_x_identity_20261123.json`](benchmark_pw_x_identity_20261123.json).

## Benchmark 441 post-processing pointer

The successful QE script for job 6567243 is `/data/pclancy3/yi/flare-data/1-Cr-Sb2Te3/1.pwrelax/0.benchmark/0-size-effect/1.PBE/441/sl-emr.scr`. It loads `intel/2023a`, adds `/scratch16/jcombar1/QE731/2023/qe-emr/bin` to `PATH`, and runs `pw.x` on `supercell_4x4x1.in`, writing `relax.out`. Job 6567243 is `COMPLETED` with exit `0:0` in the date-bounded `sacct` record. The separate `sbatch-relax.slurm` file is an alternative QE 7.2 recipe, not the script used by job 6567243. After its own QE command it restores the `lammps-flare` modules, activates `flare-b`, and calls:

`sh /scratch16/pclancy3/yi/FLARE/sb2te3-cr2te4/01_py/1.vc-relax_pp.sh`

That shell script exists, is 501 B, and is owned by UID:GID 3901:3001. It invokes three Python programs in `/scratch16/pclancy3/yi/FLARE/sb2te3-cr2te4/01_py/`:

1. `1.out2in.py` reads `relax.out` from the current working directory and writes `after_relax.xyz`, `after_relax.in`, and `after_relax.cif` there.
2. `1.vdw_distance_vcrelax.py` reads `relax.out` and writes `vdw_gaps_frames.csv` and `vdw_gap_plot.png` there.
3. `plot_energy_vcrelax.py` reads `relax.out` and writes `energy_plot.png`, `lattice_param_a_plot.png`, `lattice_param_c_plot.png`, and `lattice_parameters.csv` there.

These Python scripts and `1.vc-relax_pp.sh` are under `/scratch16`, outside the current authorized `/data/pclancy3/yi` plus `/scratch4` audit roots. The optional Python post-processing commands consume the benchmark's retained `relax.out`; they do not read `out/*.mixN`. The successful QE job 6567243 did not invoke this optional chain, but it can be run against `relax.out` later. Deleting only the 96 `.mixN` files does not remove an input to or alter these post-processing commands, provided the completed `relax.out` remains. The commented `0.extract_all_info.py` command in `1.vc-relax_pp.sh` is not executed by that script.

The successful input, `sl-emr.scr`, job log and `relax.out` have SHA256 evidence in `small_evidence_sha256.tsv`; the optional alternative script and post-processing sources are separately hashed there. The raw Rockfish `sha256sum` output is preserved in [`small_evidence_sha256.raw.txt`](small_evidence_sha256.raw.txt).

## Cleanup implication

The current external pseudo files and the benchmark post-processing chain exist, but this is a path/size check rather than full environment validation. Keep them outside the `/data/pclancy3/yi` cleanup batch. Record their external locations and hashes in the SQL recipe before marking the four QE calculations reproducible. Removing only the reviewed `.mixN` files leaves the recorded calculation inputs, completed logs, and benchmark post-processing source `relax.out` intact.
