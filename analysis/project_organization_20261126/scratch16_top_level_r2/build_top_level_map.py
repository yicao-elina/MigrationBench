#!/usr/bin/env python3
"""Join the R2 direct-child inventory to the existing R21 family labels."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--r2-rollup", type=Path, required=True)
    parser.add_argument("--r2-lstat", type=Path, required=True)
    parser.add_argument("--r21-classification", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rollup_rows = read_tsv(args.r2_rollup)
    lstat_rows = []
    for line_number, line in enumerate(args.r2_lstat.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split("|")
        if len(parts) != 10:
            raise SystemExit(f"bad R2 lstat row {line_number}: expected 10 fields, got {len(parts)}")
        (relative_path, entry_type, logical_bytes, allocated_bytes, uid, gid,
         mode_octal, link_count, mtime_ns, top_level_name) = parts
        lstat_rows.append({
            "relative_path": relative_path,
            "entry_type": entry_type,
            "logical_bytes": logical_bytes,
            "allocated_bytes": allocated_bytes,
            "uid": uid,
            "gid": gid,
            "mode_octal": mode_octal,
            "link_count": link_count,
            "mtime_ns": mtime_ns,
            "top_level_name": top_level_name,
        })

    classification_rows = read_tsv(args.r21_classification)
    classifications = {row["name"]: row for row in classification_rows}
    review_rows = read_tsv(args.review)
    review = {row["top_level_name"]: row for row in review_rows}
    lstat_by_name = {row["top_level_name"]: row for row in lstat_rows}
    rollup_by_name = {row["top_level_name"]: row for row in rollup_rows}

    if len(rollup_rows) != 330 or len(lstat_rows) != 330:
        raise SystemExit(f"expected 330 R2 rows including root, got rollup={len(rollup_rows)} lstat={len(lstat_rows)}")
    if set(rollup_by_name) != set(lstat_by_name):
        raise SystemExit("R2 aggregate and exact-lstat top-level names do not match")
    if len(rollup_by_name) != 330:
        raise SystemExit("duplicate top-level names found")
    children = set(rollup_by_name) - {"."}
    if len(children) != 329:
        raise SystemExit(f"expected 329 direct children plus root, found {len(children)} children")
    if set(classifications) - children:
        raise SystemExit("R21 classification contains a name absent from R2")
    new_names = children - set(classifications)
    if new_names != {"dualx_al_20261129"}:
        raise SystemExit(f"unexpected R2-only direct names: {sorted(new_names)}")
    initial_unclassified = {
        name for name, row in classifications.items()
        if row["name_based_project_group"].startswith("Unclassified")
    }
    if set(review) != initial_unclassified:
        raise SystemExit(
            "review file must cover exactly the R21-unclassified rows; "
            f"missing={sorted(initial_unclassified-set(review))}, "
            f"unexpected={sorted(set(review)-initial_unclassified)}"
        )

    fields = [
        "top_level_name", "entry_type", "files", "descendant_directories",
        "symlinks", "logical_bytes", "allocated_bytes", "mtime_utc",
        "uid", "gid", "mode_octal", "link_count", "project_family",
        "artifact_purpose", "classification_confidence", "classification_status",
        "evidence_summary", "classification_basis", "classification_note",
        "r21_project_family", "r21_basis", "r21_type",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for name in sorted(rollup_by_name):
            rollup = rollup_by_name[name]
            exact = lstat_by_name[name]
            old = classifications.get(name)
            reviewed = review.get(name)
            entry_type = exact["entry_type"]
            if name == ".":
                family = "Authorized Scratch16 personal root"
                purpose = "Root aggregate row"
                confidence = "HIGH"
                status = "R2_ROOT_ROW"
                evidence = "Exact R2 root lstat and recursive aggregate; not a direct child."
                basis = "R2 exact root lstat and aggregate row"
                note = "Root aggregate row; not a direct child."
                old_type = "ROOT"
                old_family = ""
                old_basis = ""
            elif reviewed:
                family = reviewed["reviewed_project_family"]
                purpose = reviewed["artifact_purpose"]
                confidence = reviewed["confidence"]
                status = reviewed["classification_status"]
                evidence = reviewed["evidence_summary"]
                basis = "R2 metadata and the named source/catalog evidence in UNCLASSIFIED_REVIEW_R2.tsv"
                note = evidence
                old_type = old["entry_type"]
                old_family = old["name_based_project_group"]
                old_basis = old["classification_basis"]
            elif old:
                family = old["name_based_project_group"]
                purpose = ""
                confidence = "NOT_REASSESSED"
                status = "CARRIED_FORWARD_R21"
                evidence = "Family label and note are carried forward from R21 without a new content review."
                basis = "R21 carry-forward; " + old["classification_basis"]
                note = old["classification_note"]
                old_type = old["entry_type"]
                old_family = old["name_based_project_group"]
                old_basis = old["classification_basis"]
                mapped_type = {"d": "DIR", "f": "FILE", "l": "SYMLINK", "special": "SPECIAL"}.get(old_type)
                if mapped_type and mapped_type != entry_type:
                    raise SystemExit(f"entry type changed since R21 for {name}: {mapped_type} -> {entry_type}")
            else:
                family = "X-FORCE / DUAL-X active-learning campaign"
                purpose = "Campaign data and run artifacts"
                confidence = "MEDIUM"
                status = "R2_NAME_AND_R29_CONTEXT"
                evidence = "The R2 name and R29 project audit support this campaign association; payloads were not re-read."
                basis = "R2 exact path and metadata; name association cross-checked against R29 project audit"
                note = "New since R21. R2 counts 10,348 files, 1,410 descendant directories, 4 symlinks, and 74,228,501,098 logical bytes. Name-level family assignment only; no payload re-read."
                old_type = "NOT_IN_R21"
                old_family = "NOT_IN_R21"
                old_basis = "NOT_APPLICABLE"

            mtime = ""
            if exact["mtime_ns"]:
                timestamp = int(exact["mtime_ns"]) / 1_000_000_000
                mtime = datetime.fromtimestamp(timestamp, timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

            writer.writerow({
                "top_level_name": name,
                "entry_type": entry_type,
                "files": rollup["files"],
                "descendant_directories": rollup["directories"],
                "symlinks": rollup["symlinks"],
                "logical_bytes": rollup["logical_bytes"],
                "allocated_bytes": exact["allocated_bytes"],
                "mtime_utc": mtime,
                "uid": exact["uid"],
                "gid": exact["gid"],
                "mode_octal": exact["mode_octal"],
                "link_count": exact["link_count"],
                "project_family": family,
                "artifact_purpose": purpose,
                "classification_confidence": confidence,
                "classification_status": status,
                "evidence_summary": evidence,
                "classification_basis": basis,
                "classification_note": note,
                "r21_project_family": old_family,
                "r21_basis": old_basis,
                "r21_type": old_type,
            })

    print(f"wrote {len(rollup_rows)} rows: 1 root + 329 direct children")
    print(f"R21 carry-forward: {len(classifications) - len(review)}; reviewed R21-unclassified: {len(review)}")
    print(f"R2-only child: {', '.join(sorted(new_names))}")


if __name__ == "__main__":
    main()
