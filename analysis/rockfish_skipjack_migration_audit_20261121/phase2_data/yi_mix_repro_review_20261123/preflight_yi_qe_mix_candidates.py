#!/usr/bin/env python3
"""Read-only Rockfish identity and SHA-256 preflight for reviewed QE mix files."""

from __future__ import annotations

import base64
import hashlib
import json
import shlex
import subprocess
import zlib
from datetime import datetime, timezone
from pathlib import Path


REVIEW = Path(__file__).resolve().parent
MANIFEST = REVIEW / "yi_qe_mix_reproduction_manifest_20261123.json"
REMOTE = r'''import base64,datetime,hashlib,json,os,stat,sys,zlib
manifest=json.loads(zlib.decompress(base64.b64decode(sys.argv[1])))
items=[item for group in manifest["groups"] for item in group["items"]]
if len(items)!=432 or len({x["path"] for x in items})!=432:
    raise SystemExit("manifest is not exactly 432 unique candidates")
if any(not x["path"].startswith("/data/pclancy3/yi/") for x in items):
    raise SystemExit("unexpected candidate path root")
def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds").replace("+00:00","Z")
def fail(message):
    print(json.dumps({"ok":False,"error":message,"observed_utc":utc()},sort_keys=True),flush=True)
    raise SystemExit(2)
rows=[]
for item in items:
    path=item["path"]
    try: before_path=os.lstat(path)
    except Exception as exc: fail(path+": lstat failed: "+repr(exc))
    if not stat.S_ISREG(before_path.st_mode): fail(path+": candidate is not a regular file")
    try: fd=os.open(path,os.O_RDONLY|getattr(os,"O_NOFOLLOW",0))
    except Exception as exc: fail(path+": open failed: "+repr(exc))
    try:
        before=os.fstat(fd)
        h=hashlib.sha256()
        while True:
            block=os.read(fd,8*1024*1024)
            if not block: break
            h.update(block)
        after=os.fstat(fd)
    finally: os.close(fd)
    after_path=os.lstat(path)
    keys=("st_dev","st_ino","st_uid","st_gid","st_mode","st_nlink","st_size","st_mtime_ns")
    if any(getattr(before,k)!=getattr(after,k) for k in keys): fail(path+": file changed while hashing")
    if any(getattr(before_path,k)!=getattr(after_path,k) for k in keys): fail(path+": path identity changed while hashing")
    actual={"device":after.st_dev,"inode":after.st_ino,"uid":after.st_uid,"gid":after.st_gid,
            "mode_octal":format(stat.S_IMODE(after.st_mode),"04o"),"nlink":after.st_nlink,
            "size_bytes":after.st_size,"allocated_bytes":getattr(after,"st_blocks",0)*512,
            "mtime_ns":after.st_mtime_ns,"sha256":h.hexdigest()}
    expected={k:item[k] for k in actual if k!="sha256"}
    if any(actual[k]!=v for k,v in expected.items()):
        fail(path+": R04 identity mismatch; actual="+json.dumps(actual,sort_keys=True))
    rows.append({"path":path,**actual})
print(json.dumps({"ok":True,"observed_utc":utc(),"candidate_count":len(rows),
                  "logical_bytes":sum(x["size_bytes"] for x in rows),
                  "allocated_bytes":sum(x["allocated_bytes"] for x in rows),"items":rows},sort_keys=True))
'''


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    manifest_bytes = MANIFEST.read_bytes()
    compressed = base64.b64encode(zlib.compress(manifest_bytes, 9)).decode("ascii")
    command = "python3 -c " + shlex.quote(REMOTE) + " " + shlex.quote(compressed)
    result = subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", "rockfish", command],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=900,
    )
    observed = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    stem = "mix_candidate_identity_preflight_20261123"
    (REVIEW / (stem + ".stdout.json")).write_text(result.stdout, encoding="utf-8")
    (REVIEW / (stem + ".stderr.txt")).write_text(result.stderr, encoding="utf-8")
    try:
        payload = json.loads(result.stdout.strip().splitlines()[-1])
    except Exception as exc:
        payload = {"ok": False, "parse_error": repr(exc)}
    status = {
        "local_observed_utc": observed,
        "ssh_returncode": result.returncode,
        "remote_ok": payload.get("ok") is True,
        "stdout_sha256": sha256_bytes(result.stdout.encode()),
        "stderr_sha256": sha256_bytes(result.stderr.encode()),
        "manifest_sha256": sha256_bytes(manifest_bytes),
        "remote_candidate_count": payload.get("candidate_count"),
        "remote_logical_bytes": payload.get("logical_bytes"),
        "remote_allocated_bytes": payload.get("allocated_bytes"),
        "remote_error": payload.get("error"),
    }
    (REVIEW / (stem + ".status.json")).write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if result.returncode or payload.get("ok") is not True:
        raise SystemExit("Remote candidate preflight failed; no files were modified: " + json.dumps(status, sort_keys=True))
    rows = payload.get("items", [])
    expected_paths = {x["path"] for group in json.loads(manifest_bytes)["groups"] for x in group["items"]}
    if len(rows) != 432 or {x["path"] for x in rows} != expected_paths:
        raise SystemExit("Remote preflight returned an incomplete or changed path set")
    expected_totals = (7_500_169_152 + 923_690_592, 7_518_289_920 + 924_844_032)
    actual_totals = (sum(x["size_bytes"] for x in rows), sum(x["allocated_bytes"] for x in rows))
    if actual_totals != expected_totals:
        raise SystemExit(f"Remote preflight totals differ: {actual_totals} != {expected_totals}")
    ledger = REVIEW / "mix_candidate_predelete_identity_hashes_20261123.jsonl"
    ledger.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in sorted(rows, key=lambda r: r["path"])), encoding="utf-8")
    status["ledger_path"] = str(ledger)
    status["ledger_sha256"] = hashlib.sha256(ledger.read_bytes()).hexdigest()
    (REVIEW / (stem + ".status.json")).write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: status[k] for k in ("remote_candidate_count", "remote_logical_bytes", "remote_allocated_bytes", "ledger_sha256")}, sort_keys=True))


if __name__ == "__main__":
    main()
