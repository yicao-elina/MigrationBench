#!/usr/bin/env python3
"""Capture immutable pre-delete file identity and recipe dependencies for two clean-start NEB groups."""
from __future__ import annotations
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "two_neb_mix_pair_predelete_hashes_20261123.json"
REMOTE = r'''
import datetime,hashlib,json,os,re,stat,subprocess
jobs={
 "25090139":"/data/pclancy3/yi/flare-data/1-Cr-Sb2Te3/1.pwrelax/3-2.2-layer_CrSb2Te3/0-data_collection/neb_inputs/V_ql_mid_te-ql_deep_primary-primary",
 "25090135":"/data/pclancy3/yi/flare-data/1-Cr-Sb2Te3/1.pwrelax/3-2.2-layer_CrSb2Te3/0-data_collection/neb_inputs/V_ql_shallow-ql_mid_high_primary-primary",
}
def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds").replace("+00:00","Z")
def capture(path, role, run_id=None, hash_payload=True):
    st0=os.lstat(path)
    if not stat.S_ISREG(st0.st_mode): raise RuntimeError("not a regular file: "+path)
    h=None
    if hash_payload:
        fd=os.open(path,os.O_RDONLY|getattr(os,"O_NOFOLLOW",0))
        try:
            before=os.fstat(fd); d=hashlib.sha256()
            while True:
                b=os.read(fd,8*1024*1024)
                if not b: break
                d.update(b)
            after=os.fstat(fd)
        finally: os.close(fd)
        keys=("st_dev","st_ino","st_uid","st_gid","st_mode","st_nlink","st_size","st_mtime_ns")
        if any(getattr(before,k)!=getattr(after,k) for k in keys): raise RuntimeError("file changed while hashing: "+path)
        h=d.hexdigest(); st0=after
    return {"path":path,"role":role,"run_id":run_id,"device":st0.st_dev,"inode":st0.st_ino,
            "uid":st0.st_uid,"gid":st0.st_gid,"mode_octal":format(stat.S_IMODE(st0.st_mode),"04o"),
            "nlink":st0.st_nlink,"size_bytes":st0.st_size,"allocated_bytes":getattr(st0,"st_blocks",0)*512,
            "mtime_ns":st0.st_mtime_ns,"sha256":h,"hash_scope":"FULL_FILE" if hash_payload else "METADATA_ONLY"}
records=[]; run_rows=[]
for job,root in jobs.items():
    run_id="RF-DATA-YI-QE-NEB-"+job
    cand_dir=os.path.join(root,"out","sb2te3_4")
    names=sorted(n for n in os.listdir(cand_dir) if re.search(r"\.mix[0-9]+$",n,re.I))
    if len(names)!=96: raise RuntimeError(f"expected 96 .mixN in {cand_dir}, got {len(names)}")
    candidates=[capture(os.path.join(cand_dir,n),"QE_MIXING_RESTART",run_id,True) for n in names]
    if any(x["uid"]!=3901 or x["gid"]!=3001 or x["nlink"]!=1 for x in candidates):
        raise RuntimeError("candidate owner/group/nlink guard failed: "+cand_dir)
    records.extend(candidates)
    support=[]
    for name,role in [
        ("neb.in","QE_NEB_INPUT"),("neb.dat","QE_NEB_PROTOCOL"),("pw_1.in","QE_ENDPOINT_INPUT"),
        ("pw_2.in","QE_ENDPOINT_INPUT"),("sb2te3.path","QE_NEB_IMAGE_PATH"),("slurm-neb.slurm","SLURM_LAUNCH_SCRIPT"),
        ("neb.out","QE_NEB_OUTPUT_LOG"),("slurm."+job,"SLURM_JOB_LOG"),
    ]:
        p=os.path.join(root,name); support.append(capture(p,role,run_id,True))
    for i in range(1,5):
        image_dir=os.path.join(root,"out",f"sb2te3_{i}")
        for name,role in [("PW.out","QE_IMAGE_OUTPUT_LOG"),("sb2te3.xml","QE_IMAGE_XML")]:
            p=os.path.join(image_dir,name)
            if os.path.isfile(p): support.append(capture(p,role,run_id,True))
    species=set()
    for name in ("pw_1.in","pw_2.in"):
        text=open(os.path.join(root,name),encoding="utf-8",errors="replace").read()
        for m in re.finditer(r"(?im)^\s*[A-Za-z]{1,3}\s+[0-9.]+\s+([^\s]+\.UPF)\s*$",text):
            species.add(m.group(1))
    pseudo_dir="/home/ycao73/ONCVPseudoPack/SG15_v1.2/UPF/PBE"
    for name in sorted(species):
        support.append(capture(os.path.join(pseudo_dir,name),"QE_PSEUDOPOTENTIAL",run_id,True))
    records.extend(support)
    run_rows.append({"run_id":run_id,"job_id":job,"run_root":root,"candidate_dir":cand_dir,
                     "candidate_count":len(candidates),"candidate_logical_bytes":sum(x["size_bytes"] for x in candidates),
                     "candidate_allocated_bytes":sum(x["allocated_bytes"] for x in candidates),
                     "support_count":len(support),"pseudopotentials":sorted(species)})
bootstrap="/data/apps/go.sh"
records.append(capture(bootstrap,"ROCKFISH_MODULE_BOOTSTRAP",None,True))
runtime=subprocess.run(["bash","-lc","source /data/apps/go.sh && ml intel && ml qe/7.2 && command -v neb.x && module list 2>&1"],universal_newlines=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
if runtime.returncode: raise RuntimeError("QE 7.2 runtime lookup failed: "+runtime.stderr[-1000:])
binary=runtime.stdout.splitlines()[0].strip()
records.append(capture(binary,"QE_NEB_EXECUTABLE",None,True))
sacct_cmd="sacct -n -P -X -j 25090135,25090139 --format=JobID,JobName,User,State,ExitCode,Submit,Start,End,WorkDir,SubmitLine"
sacct=subprocess.run(["bash","-lc",sacct_cmd],universal_newlines=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
result={"capture_utc":utc(),"host":"Rockfish","method":"read-only lstat + stable full SHA-256; no symlink following; no restart candidate content retained locally",
        "runs":run_rows,"files":records,"runtime_probe":{"command":"source /data/apps/go.sh && ml intel && ml qe/7.2 && command -v neb.x && module list 2>&1","returncode":runtime.returncode,"stdout":runtime.stdout,"stderr":runtime.stderr},
        "sacct_probe":{"command":sacct_cmd,"returncode":sacct.returncode,"stdout":sacct.stdout,"stderr":sacct.stderr}}
print(json.dumps(result,separators=(",",":"),sort_keys=True))
'''
def main():
    r = subprocess.run(["ssh","-T","-o","BatchMode=yes","-o","ConnectTimeout=15","rockfish","python3","-"],
                       input=REMOTE,universal_newlines=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=3600)
    if r.returncode:
        raise SystemExit(f"remote capture failed ({r.returncode}): {r.stderr[-2000:]}")
    data=json.loads(r.stdout)
    if len(data["runs"])!=2 or sum(x["candidate_count"] for x in data["runs"])!=192:
        raise SystemExit("unexpected candidate group/count")
    if sum(x["candidate_logical_bytes"] for x in data["runs"])!=1847381184:
        raise SystemExit("candidate logical-byte total differs from reviewed triage")
    if sum(x["candidate_allocated_bytes"] for x in data["runs"])!=1849688064:
        raise SystemExit("candidate allocated-byte total differs from reviewed triage")
    OUT.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({"output":str(OUT),"capture_utc":data["capture_utc"],"candidate_count":192,
                      "logical_bytes":1847381184,"allocated_bytes":1849688064,"support_files":len(data["files"])-192,
                      "sacct_returncode":data["sacct_probe"]["returncode"]},indent=2))
if __name__=="__main__": main()
