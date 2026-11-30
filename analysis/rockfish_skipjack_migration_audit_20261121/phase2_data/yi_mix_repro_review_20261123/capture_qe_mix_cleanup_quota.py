#!/usr/bin/env python3
"""Capture timestamped GPFS user and group quota rows around the QE mix cleanup."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


REVIEW = Path(__file__).resolve().parent
REMOTE_COMMAND = (
    "python3 -c 'import datetime; print(datetime.datetime.now(datetime.timezone.utc).isoformat(timespec=\"seconds\").replace(\"+00:00\",\"Z\"))'; "
    "/usr/lpp/mmfs/bin/mmlsquota -u ycao73 -Y data; "
    "/usr/lpp/mmfs/bin/mmlsquota -g pclancy3 -Y data scratch4"
)


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in {"before", "after"}:
        raise SystemExit("usage: capture_qe_mix_cleanup_quota.py before|after")
    label = sys.argv[1]
    result = subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", "rockfish", "bash", "-lc", REMOTE_COMMAND],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180,
    )
    stem = f"rockfish_quota_{label}_qe_mix_cleanup_20261123"
    stdout_path = REVIEW / (stem + ".txt")
    stderr_path = REVIEW / (stem + ".stderr.txt")
    status_path = REVIEW / (stem + ".status.json")
    stdout_path.write_text(result.stdout, encoding="utf-8")
    stderr_path.write_text(result.stderr, encoding="utf-8")
    status = {
        "label": label,
        "local_observed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "ssh_returncode": result.returncode,
        "remote_command": REMOTE_COMMAND,
        "stdout_path": str(stdout_path),
        "stdout_bytes": len(result.stdout.encode()),
        "stdout_sha256": hashlib.sha256(result.stdout.encode()).hexdigest(),
        "stderr_path": str(stderr_path),
        "stderr_bytes": len(result.stderr.encode()),
        "stderr_sha256": hashlib.sha256(result.stderr.encode()).hexdigest(),
    }
    status_path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if result.returncode or "mmlsquota:" not in result.stdout:
        raise SystemExit("quota capture failed; see " + str(status_path))
    print(json.dumps(status, sort_keys=True))


if __name__ == "__main__":
    main()
