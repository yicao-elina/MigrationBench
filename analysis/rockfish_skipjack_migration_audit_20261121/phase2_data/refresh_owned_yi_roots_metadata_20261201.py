#!/usr/bin/env python3
"""No-follow, no-content metadata refresh for the two authorized personal roots."""

import csv
import gzip
import json
import os
import stat
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ALLOWED = {
    "/data/pclancy3/yi": "data_yi",
    "/scratch4/pclancy3/yi": "scratch4_yi",
}
MIB = 1024 * 1024


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def write_tsv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def refresh(root, outdir):
    if root not in ALLOWED:
        raise SystemExit("root is not in the exact authorized-root allowlist")
    slug = ALLOWED[root]
    root_path = Path(root)
    root_stat = os.lstat(root)
    if not stat.S_ISDIR(root_stat.st_mode):
        raise SystemExit("authorized root is not a real directory (symlink roots are not followed)")
    if outdir.exists():
        raise SystemExit("refusing to overwrite an existing inventory output directory")
    outdir.mkdir(parents=True)
    started = time.time()
    captured = utc_now()
    counts = {"regular_files": 0, "directories": 0, "symlinks": 0, "other": 0, "errors": 0}
    totals = {"logical_bytes": 0, "allocated_file_bytes": 0, "allocated_all_entry_bytes": 0}
    by_uid = {}
    by_gid = {}
    large_100 = []
    large_500 = []
    wfc_mix = []
    top_files = []
    errors = []
    inventory_path = outdir / "inventory.jsonl.gz"

    with gzip.open(inventory_path, "wt", encoding="utf-8", newline="\n", compresslevel=6) as stream:
        stack = [root_path]
        while stack:
            directory = stack.pop()
            try:
                entries = list(os.scandir(directory))
            except OSError as exc:
                counts["errors"] += 1
                errors.append({"path": str(directory), "error_type": type(exc).__name__, "error": str(exc)})
                continue

            for entry in entries:
                path = entry.path
                try:
                    info = entry.stat(follow_symlinks=False)
                    if stat.S_ISLNK(info.st_mode):
                        kind = "symlink"
                    elif stat.S_ISDIR(info.st_mode):
                        kind = "directory"
                        stack.append(Path(path))
                    elif stat.S_ISREG(info.st_mode):
                        kind = "file"
                    else:
                        kind = "other"

                    record = {
                        "path": path,
                        "entry_type": kind,
                        "uid": info.st_uid,
                        "gid": info.st_gid,
                        "mode_octal": format(stat.S_IMODE(info.st_mode), "04o"),
                        "size_bytes": info.st_size,
                        "allocated_bytes": getattr(info, "st_blocks", 0) * 512,
                        "mtime_ns": getattr(info, "st_mtime_ns", int(info.st_mtime * 1_000_000_000)),
                        "device": info.st_dev,
                        "inode": info.st_ino,
                        "nlink": info.st_nlink,
                    }
                    stream.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")

                    counts_key = {"file": "regular_files", "directory": "directories", "symlink": "symlinks", "other": "other"}[kind]
                    counts[counts_key] += 1
                    totals["allocated_all_entry_bytes"] += record["allocated_bytes"]
                    if kind == "file":
                        totals["logical_bytes"] += record["size_bytes"]
                        totals["allocated_file_bytes"] += record["allocated_bytes"]
                        by_uid[str(record["uid"])] = by_uid.get(str(record["uid"]), 0) + 1
                        by_gid[str(record["gid"])] = by_gid.get(str(record["gid"]), 0) + 1
                        base = os.path.basename(path).lower()
                        if record["size_bytes"] >= 100 * MIB:
                            large_100.append(record)
                        if record["size_bytes"] > 500 * MIB:
                            large_500.append(record)
                        if "wfc" in base or "mix" in base:
                            wfc_mix.append(record)
                        top_files.append(record)
                        if len(top_files) > 200:
                            top_files.sort(key=lambda row: (-row["size_bytes"], row["path"]))
                            del top_files[200:]
                except OSError as exc:
                    counts["errors"] += 1
                    errors.append({"path": path, "error_type": type(exc).__name__, "error": str(exc)})

    large_100.sort(key=lambda row: (-row["size_bytes"], row["path"]))
    large_500.sort(key=lambda row: (-row["size_bytes"], row["path"]))
    top_files.sort(key=lambda row: (-row["size_bytes"], row["path"]))
    wfc_mix.sort(key=lambda row: (-row["size_bytes"], row["path"]))
    columns = ["path", "size_bytes", "allocated_bytes", "uid", "gid", "mode_octal", "mtime_ns", "device", "inode", "nlink"]
    write_tsv(outdir / "large_files_ge_100MiB.tsv", columns, large_100)
    write_tsv(outdir / "large_over_500MiB.tsv", columns, large_500)
    write_tsv(outdir / "wfc_mix_name_candidates.tsv", columns, wfc_mix)
    write_tsv(outdir / "top_200_files.tsv", columns, top_files)
    write_tsv(outdir / "errors.tsv", ["path", "error_type", "error"], errors)

    summary = {
        "root": root,
        "captured_utc": captured,
        "elapsed_seconds": round(time.time() - started, 3),
        "method": "Python os.scandir + lstat metadata only; no symlink following, file content reads, or payload hashes",
        "counts": counts,
        "totals": totals,
        "regular_files_by_uid": by_uid,
        "regular_files_by_gid": by_gid,
        "large_file_threshold_bytes": 100 * MIB,
        "large_files_ge_100MiB": len(large_100),
        "large_over_500MiB": len(large_500),
        "wfc_mix_basename_matches": len(wfc_mix),
        "inventory_file": "inventory.jsonl.gz",
        "errors_file": "errors.tsv",
        "status": "COMPLETE" if counts["errors"] == 0 else "PARTIAL",
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: refresh_owned_yi_roots_metadata_20261201.py EXACT_ROOT OUTPUT_DIRECTORY")
    refresh(sys.argv[1], Path(sys.argv[2]))


if __name__ == "__main__":
    main()
