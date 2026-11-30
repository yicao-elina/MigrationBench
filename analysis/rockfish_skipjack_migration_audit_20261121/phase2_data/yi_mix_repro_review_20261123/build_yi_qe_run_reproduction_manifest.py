#!/usr/bin/env python3
"""Assemble the exact run inputs, successful scripts, outputs, and runtime hashes."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


REVIEW = Path(__file__).resolve().parent
MANIFEST = REVIEW / "yi_qe_mix_reproduction_manifest_20261123.json"
HASHES = REVIEW / "small_evidence_sha256.tsv"
SACCT = REVIEW / "sacct_successful_jobs_with_workdir.tsv"
CURRENT_DEPS = REVIEW / "current_dependency_identity_20261123.json"
OUT = REVIEW / "qe_run_reproduction_inputs_manifest_20261123.json"

RUN_IDS = {
    "benchmark-441": "RF-MB-CR-SB2TE3-BENCHMARK-441-J6567243",
    "edge-move2": "RF-MB-CR-SB2TE3-EDGE-MOVE2-J5990677",
    "edge-move-up": "RF-MB-CR-SB2TE3-EDGE-MOVE-UP-J5614979",
}


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def evidence_by_group() -> dict[str, dict[str, dict[str, str]]]:
    result: dict[str, dict[str, dict[str, str]]] = {}
    with HASHES.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            result.setdefault(row["run_group"], {})[row["evidence_role"] + ":" + row["absolute_path"]] = row
    return result


def main() -> None:
    mix_manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    deps_doc = json.loads(CURRENT_DEPS.read_text(encoding="utf-8"))
    dependency_by_path = {row["path"]: row for row in deps_doc["items"]}
    evidence = evidence_by_group()
    with SACCT.open(newline="", encoding="utf-8") as stream:
        jobs = {row["job_id"]: row for row in csv.DictReader(stream, delimiter="\t")}

    runtime_paths = {
        "rockfish_module_bootstrap": "/data/apps/go.sh",
        "qe_7_2_pw_x": "/data/apps/extern/qe/7.2/bin/pw.x",
        "qe_emr_pw_x": "/scratch16/jcombar1/QE731/2023/qe-emr/PW/src/pw.x",
    }
    runtime = {}
    for role, path in runtime_paths.items():
        row = dependency_by_path.get(path)
        if not row:
            raise SystemExit("current runtime dependency identity missing: " + path)
        runtime[role] = row

    groups = []
    for group in mix_manifest["groups"]:
        group_id = group["group_id"]
        if group_id not in RUN_IDS:
            continue
        job_id = group["slurm_job_id"]
        job = jobs[job_id]
        role_map = {}
        for key, row in evidence[group_id].items():
            role, path = key.split(":", 1)
            role_map.setdefault(role, []).append({
                "path": path,
                "size_bytes": int(row["size_bytes"]),
                "sha256": row["sha256"],
                "hash_scope": row["scope_class"],
                "evidence_method": row["hash_method"],
            })
        def one(role: str) -> dict[str, str]:
            matches = role_map.get(role, [])
            if len(matches) != 1:
                raise SystemExit(f"{group_id}: expected one {role}; found {len(matches)}")
            return matches[0]
        input_role = one("QE_INPUT")
        script = one("SUCCESSFUL_SLURM_SCRIPT")
        log = one("SUCCESSFUL_JOB_LOG")
        output = one("COMPLETION_OUTPUT")
        derived = role_map.get("DERIVED_OUTPUT", [])
        pseudo = [x for role, rows in role_map.items() if role.startswith("PSEUDOPOTENTIAL_") for x in rows]
        if group_id == "benchmark-441":
            binary = runtime["qe_emr_pw_x"]
            module_list = ["szip", "intel/2023a"]
            environment = (
                "source /data/apps/go.sh; ml szip intel/2023a; export OMP_NUM_THREADS=1; "
                "prepend /scratch16/jcombar1/QE731/2023/qe-emr/bin to PATH; mpirun -np 96 pw.x. "
                "The QE binary target was SHA-256 captured, but --version was not run; its version label is partially verified."
            )
        else:
            binary = runtime["qe_7_2_pw_x"]
            module_list = ["intel", "qe/7.2"]
            environment = (
                "module reset; source /data/apps/go.sh; ml intel; ml qe/7.2; "
                "mpirun -np 96 /data/apps/extern/qe/7.2/bin/pw.x. "
                "The shared executable is pinned by SHA-256."
            )
        for p in pseudo:
            if p["path"] not in dependency_by_path:
                raise SystemExit("pseudopotential current hash missing: " + p["path"])
            dep = dependency_by_path[p["path"]]
            if dep["sha256"] != p["sha256"] or dep["size_bytes"] != p["size_bytes"]:
                raise SystemExit("pseudopotential hash changed since independent review: " + p["path"])
        groups.append({
            "group_id": group_id,
            "run_id": RUN_IDS[group_id],
            "slurm_job": {
                "job_id": job_id,
                "job_name": job["job_name"],
                "state": job["state"],
                "exit_code": job["exit_code"],
                "start_utc": job["start_utc"] + "Z",
                "end_utc": job["end_utc"] + "Z",
                "workdir": job["workdir"],
                "submit_line": job["submit_line"],
                "partition": "emr" if group_id == "benchmark-441" else "parallel",
                "account": None if group_id == "benchmark-441" else "pclancy3",
            },
            "input": input_role,
            "successful_slurm_script": script,
            "successful_job_log": log,
            "completion_output": output,
            "retained_derived_outputs": derived,
            "pseudopotentials": pseudo,
            "runtime_executable": binary,
            "module_bootstrap": runtime["rockfish_module_bootstrap"],
            "module_list": module_list,
            "environment_description": environment,
            "candidate_mix_count": group["file_count"],
            "candidate_mix_logical_bytes": group["logical_bytes"],
            "candidate_mix_allocated_bytes": group["allocated_bytes"],
            "fresh_run_procedure": (
                "Create a brand-new empty work directory on Rockfish. Copy only the exact input and the successful Slurm script "
                "into it, create an empty out/ directory, cd into that directory, and submit with sbatch <script basename>. "
                "The scripts use the submit directory as their working directory, write ./out/, use prefix sb2te3, and do not "
                "set restart_mode. The old out/ tree and .mixN files are not inputs to this fresh-start recipe."
            ),
            "exact_launch_command": f"cd <new-empty-workdir> && mkdir -p out && sbatch {Path(script['path']).name}",
            "recipe_status": "REVIEWED_NOT_EXECUTED",
            "scientific_status": "PROVENANCE_PARTIAL",
        })

    out = {
        "manifest_id": "YI-QE-RUN-INPUTS-RUNTIME-AND-RERUN-RECIPE-20261123",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "source_candidate_manifest_sha256": file_sha(MANIFEST),
        "source_current_dependency_identity_sha256": file_sha(CURRENT_DEPS),
        "source_small_evidence_sha256_tsv_sha256": file_sha(HASHES),
        "source_sacct_workdir_submitline_tsv_sha256": file_sha(SACCT),
        "independent_review_status": "REVIEWED_NOT_EXECUTED",
        "notes": [
            "Completed Slurm accounting does not establish scientific acceptance or publication quality.",
            "For edge-move2 and edge-move-up, relax.xyz is retained but not produced by the selected QE batch script; its derivation remains partial.",
            "The raw-discovery-relax-cr candidate group is excluded because its current candidate path does not match the recorded sacct WorkDir.",
            "No rerun was submitted as part of cleanup preparation.",
        ],
        "runs": groups,
    }
    if len(groups) != 3:
        raise SystemExit("expected exactly three run-bound recipes")
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(OUT), "run_count": len(groups), "sha256": file_sha(OUT)}, sort_keys=True))


if __name__ == "__main__":
    main()
