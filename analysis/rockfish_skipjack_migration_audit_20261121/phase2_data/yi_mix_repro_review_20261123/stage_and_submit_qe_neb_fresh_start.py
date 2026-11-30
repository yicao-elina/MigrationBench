#!/usr/bin/env python3
"""Stage captured QE-NEB inputs in a clean Rockfish directory and submit there.

This helper is intentionally not run by the audit importer. It refuses to use
either historical output directory, verifies every staged input and runtime
dependency against the local capture manifest, and submits only after the
caller passes --submit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


REMOTE_STAGE = r'''
import hashlib,json,os,shutil,subprocess,sys
from pathlib import Path

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()

p=json.load(sys.stdin)
source=Path(p['source_run_root']).resolve(strict=True)
destination=Path(p['destination']).resolve(strict=False)
allowed=Path('/scratch16/pclancy3/yi/reproducible_neb_fresh_starts').resolve(strict=False)
try:
    rel=destination.relative_to(allowed)
except ValueError:
    raise SystemExit('destination must be below /scratch16/pclancy3/yi/reproducible_neb_fresh_starts')
if len(rel.parts)!=1 or rel.name!=str(p['job_id']):
    raise SystemExit('destination basename must equal the Slurm job ID, under the isolated fresh-start root')
if destination==source or source in destination.parents or destination in source.parents:
    raise SystemExit('source and destination must be distinct, non-nested directories')
if destination.exists():
    raise SystemExit('destination already exists; refusing to overwrite any prior run or output')

def verify(path,expected,label):
    path=Path(path)
    if not path.is_file():
        raise SystemExit(label+' is missing: '+str(path))
    actual=sha256(str(path))
    if actual!=expected:
        raise SystemExit(label+' SHA-256 changed: '+str(path))
    return actual

# Validate the current captured source inputs before creating the new directory.
stage=p['fresh_start_inputs']
if sorted(Path(x['source_path']).name for x in stage)!=sorted(['neb.in','neb.dat','pw_1.in','pw_2.in','sb2te3.path','slurm-neb.slurm']):
    raise SystemExit('capture manifest does not contain the reviewed six-file input set')
for item in stage:
    path=Path(item['source_path'])
    if path.parent.resolve()!=source:
        raise SystemExit('staged input is outside the captured source run root: '+str(path))
    verify(path,item['sha256'],'captured input')
for item in p['pseudopotentials']:
    verify(item['path'],item['sha256'],'pseudopotential')
verify(p['module_bootstrap']['path'],p['module_bootstrap']['sha256'],'module bootstrap')
verify(p['qe_executable']['path'],p['qe_executable']['sha256'],'QE executable')

def fresh_start(path):
    text=Path(path).read_text(errors='replace').lower()
    return 'restart_mode' in text and 'from_scratch' in text
if not fresh_start(source/'neb.in') or not fresh_start(source/'neb.dat'):
    raise SystemExit('captured neb.in and neb.dat must both declare restart_mode=from_scratch')

# Check the QE module bootstrap and exact executable before staging.
probe='source /data/apps/go.sh && ml intel && ml qe/7.2 && command -v neb.x && sha256sum /data/apps/extern/qe/7.2/bin/neb.x && module list 2>&1'
env=subprocess.run(['bash','-lc',probe],text=True,capture_output=True)
if env.returncode:
    raise SystemExit('QE 7.2 module probe failed: '+env.stderr)
if '/data/apps/extern/qe/7.2/bin/neb.x' not in env.stdout:
    raise SystemExit('module probe resolved a different neb.x executable')
if p['qe_executable']['sha256'] not in env.stdout:
    raise SystemExit('module probe neb.x SHA-256 differs from the captured runtime')
if 'qe/7.2' not in env.stdout:
    raise SystemExit('module probe did not load qe/7.2')

destination.parent.mkdir(parents=True,exist_ok=True)
destination.mkdir(exist_ok=False)
try:
    for item in stage:
        target=destination/Path(item['source_path']).name
        shutil.copy2(item['source_path'],target)
        verify(target,item['sha256'],'staged input')
    for required in ['neb.in','neb.dat','pw_1.in','pw_2.in','sb2te3.path','slurm-neb.slurm']:
        if not (destination/required).is_file():
            raise SystemExit('staging did not produce '+required)
    if (destination/'out').exists() or (destination/'neb.out').exists():
        raise SystemExit('fresh-start destination unexpectedly contains prior QE outputs')
    # The job script has no fixed --chdir and uses relative input/output paths.
    # Submission from this empty directory keeps new output separate from failures.
    result=subprocess.run(['sbatch','slurm-neb.slurm'],cwd=str(destination),text=True,capture_output=True)
    if result.returncode:
        raise SystemExit('sbatch failed: '+result.stderr)
    print(json.dumps({'status':'SUBMITTED','job_id':p['job_id'],'destination':str(destination),
                      'command':'sbatch slurm-neb.slurm','submit_stdout':result.stdout,
                      'environment_probe_stdout':env.stdout},sort_keys=True))
except Exception:
    # Leave the new directory for inspection if staging/submission fails.
    raise
'''


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--submit", action="store_true",
                        help="stage the captured fresh-start files and submit via sbatch")
    args = parser.parse_args()
    if not args.submit:
        parser.error("this helper stages and submits; pass --submit only when a fresh run is authorized")
    manifest_path = args.manifest.resolve(strict=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    helper_hash = sha256(Path(__file__).resolve(strict=True))
    expected = manifest["staging_helper"]["sha256"]
    if helper_hash != expected:
        raise SystemExit("local staging helper hash differs from the reviewed capture manifest")
    if str(manifest_path) != manifest["staging_helper"]["manifest_path"]:
        raise SystemExit("manifest path is not the path pinned in the helper metadata")
    if args.destination != manifest["fresh_start_destination"]:
        raise SystemExit("destination differs from the reviewed fresh-start destination")
    payload = {
        "job_id": manifest["slurm"]["job_id"],
        "source_run_root": manifest["source_run_root"],
        "destination": args.destination,
        "fresh_start_inputs": manifest["fresh_start_inputs"],
        "pseudopotentials": manifest["pseudopotentials"],
        "module_bootstrap": manifest["module_bootstrap"],
        "qe_executable": manifest["qe_executable"],
    }
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "rockfish", "python3", "-c", REMOTE_STAGE],
        input=json.dumps(payload, sort_keys=True),
        text=True,
        capture_output=True,
    )
    if proc.stdout:
        print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, end="")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
