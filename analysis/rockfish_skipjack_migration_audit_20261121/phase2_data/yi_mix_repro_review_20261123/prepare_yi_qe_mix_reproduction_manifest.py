#!/usr/bin/env python3
"""Build a path- and identity-backed manifest for the reviewed QE mix groups."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path


AUDIT = Path(__file__).resolve().parents[2]
DATA = AUDIT / "phase2_data"
REVIEW = DATA / "yi_mix_repro_review_20261123"
INVENTORY = DATA / "yi_full_inventory_20261123_r04" / "yi_nonconda_metadata_r04.jsonl.gz"
MATRIX = REVIEW / "mix_candidate_reproducibility_matrix.tsv"
OUT = REVIEW / "yi_qe_mix_reproduction_manifest_20261123.json"
SNAPSHOT = "RF-DATA-PCLANCY3-YI-R04-COMPOSITE-20261123T064026Z"

GROUP_EXPECTATIONS = {
    "benchmark-441": (96, 511_786_080, 515_899_392),
    "edge-move2": (192, 4_192_995_456, 4_202_692_608),
    "edge-move-up": (96, 2_795_387_616, 2_799_697_920),
    "raw-discovery-relax-cr": (48, 923_690_592, 924_844_032),
}
MIX_BASENAME = re.compile(r"^sb2te3\.mix[0-9]+$")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    with MATRIX.open(newline="", encoding="utf-8") as stream:
        matrix = {row["run_group"]: row for row in csv.DictReader(stream, delimiter="\t")}
    if set(matrix) != set(GROUP_EXPECTATIONS):
        raise SystemExit("candidate review matrix groups changed")

    by_dir = {row["mix_candidate_dir"]: key for key, row in matrix.items()}
    groups = {key: [] for key in matrix}
    with gzip.open(INVENTORY, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            path = row.get("path", "")
            for candidate_dir, group in by_dir.items():
                if path.startswith(candidate_dir + "/"):
                    name = path.rsplit("/", 1)[-1]
                    if MIX_BASENAME.fullmatch(name):
                        if row.get("type") != "file" or row.get("uid") != 3901 or row.get("gid") != 3001:
                            raise SystemExit("candidate type or ownership mismatch: " + path)
                        if row.get("nlink") != 1:
                            raise SystemExit("candidate has an unexpected hardlink count: " + path)
                        groups[group].append({
                            "path": path,
                            "device": int(row["device"]),
                            "inode": int(row["inode"]),
                            "uid": int(row["uid"]),
                            "gid": int(row["gid"]),
                            "mode_octal": row["mode_octal"],
                            "nlink": int(row["nlink"]),
                            "size_bytes": int(row["size_bytes"]),
                            "allocated_bytes": int(row["allocated_bytes"]),
                            "mtime_ns": int(row["mtime_ns"]),
                        })

    output_groups = []
    for group, (expected_count, expected_logical, expected_allocated) in GROUP_EXPECTATIONS.items():
        items = sorted(groups[group], key=lambda item: item["path"])
        actual = (len(items), sum(x["size_bytes"] for x in items), sum(x["allocated_bytes"] for x in items))
        if actual != (expected_count, expected_logical, expected_allocated):
            raise SystemExit(f"{group}: inventory totals {actual} differ from reviewed totals")
        matrix_row = matrix[group]
        output_groups.append({
            "group_id": group,
            "candidate_dir": matrix_row["mix_candidate_dir"],
            "slurm_job_id": matrix_row["job_id_in_candidate_log"],
            "lineage_status": matrix_row["lineage_status"],
            "disposition": "HOLD" if group == "raw-discovery-relax-cr" else "DELETE",
            "file_count": actual[0],
            "logical_bytes": actual[1],
            "allocated_bytes": actual[2],
            "items": items,
        })

    all_items = [item for group in output_groups for item in group["items"]]
    if len(all_items) != 432 or len({item["path"] for item in all_items}) != 432:
        raise SystemExit("candidate path set is not exactly 432 unique files")
    manifest = {
        "manifest_id": "YI-QE-MIX-RERUN-CANDIDATES-R04-20261123",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "source_inventory_snapshot_id": SNAPSHOT,
        "source_inventory_path": str(INVENTORY),
        "source_inventory_sha256": sha256(INVENTORY),
        "candidate_review_matrix_path": str(MATRIX),
        "candidate_review_matrix_sha256": sha256(MATRIX),
        "scope_root": "/data/pclancy3/yi",
        "candidate_pattern": "sb2te3.mix[0-9]+",
        "candidate_count": 432,
        "delete_eligible_count": 384,
        "delete_eligible_logical_bytes": 7_500_169_152,
        "delete_eligible_allocated_bytes": 7_518_289_920,
        "held_count": 48,
        "held_logical_bytes": 923_690_592,
        "held_allocated_bytes": 924_844_032,
        "groups": output_groups,
        "reproduction_boundary": (
            "The three DELETE groups have exact sacct WorkDir, successful script, input, log, and QE output matches. "
            "Rerun in a new empty work directory by copying only the exact input and successful Slurm script, "
            "creating an empty out/ directory, then submitting from that directory; the historical out/ tree is not needed. "
            "The raw-discovery group has a sacct WorkDir mismatch and remains unbound and held."
        ),
        "historical_runs_not_reproduced": True,
        "recipe_review_status": "REVIEWED_NOT_EXECUTED",
    }
    OUT.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(OUT), "groups": len(output_groups), "files": len(all_items),
                      "delete_files": 384, "held_files": 48,
                      "delete_logical_bytes": manifest["delete_eligible_logical_bytes"],
                      "manifest_sha256": sha256(OUT)}, sort_keys=True))


if __name__ == "__main__":
    main()
