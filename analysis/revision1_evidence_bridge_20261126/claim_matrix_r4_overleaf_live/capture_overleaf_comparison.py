#!/usr/bin/env python3
"""Capture a path/blob-level comparison of submitted Revision 1 and Overleaf main.

This indexes Git tree metadata only; it does not export or modify paper files.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import sqlite3
import subprocess
from pathlib import Path


def git(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repo), *args])


def source_tree(repo: Path, ref: str, prefix: str) -> dict[str, tuple[str, str, int]]:
    raw = git(repo, "ls-tree", "-r", "-l", "-z", ref, "--", prefix)
    rows = {}
    for record in raw.split(b"\0"):
        if not record:
            continue
        meta, raw_path = record.split(b"\t", 1)
        mode, kind, oid, size = meta.decode("ascii").split()
        if kind != "blob":
            continue
        path = raw_path.decode("utf-8", "surrogateescape")
        relative = path[len(prefix.rstrip("/")) + 1 :]
        rows[relative] = (mode, oid, int(size))
    return rows


def commit_metadata(repo: Path, ref: str) -> tuple[str, str]:
    oid = git(repo, "rev-parse", ref).decode().strip()
    timestamp = git(repo, "show", "-s", "--format=%cI", ref).decode().strip()
    return oid, timestamp


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True,
                        help="Local Git repository with both immutable commits")
    parser.add_argument("--submitted-ref", required=True)
    parser.add_argument("--overleaf-ref", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    submitted_prefix = "paper/revision1"
    overleaf_prefix = "revision1"
    submitted = source_tree(args.repo, args.submitted_ref, submitted_prefix)
    overleaf = source_tree(args.repo, args.overleaf_ref, overleaf_prefix)
    submitted_oid, submitted_time = commit_metadata(args.repo, args.submitted_ref)
    overleaf_oid, overleaf_time = commit_metadata(args.repo, args.overleaf_ref)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    db_path = args.output_dir / "overleaf_revision1_comparison.sqlite"
    tsv_path = args.output_dir / "OVERLEAF_REVISION1_FILE_COMPARISON.tsv"
    schema_path = Path(__file__).with_name("schema.sql")
    queries_path = Path(__file__).with_name("queries.sql")
    if db_path.exists() or tsv_path.exists():
        raise SystemExit("Refusing to overwrite existing capture outputs")

    con = sqlite3.connect(db_path)
    con.executescript(schema_path.read_text(encoding="utf-8"))
    versions = [
        ("submitted_revision1", "submitted_release", submitted_oid,
         submitted_time, submitted_prefix, len(submitted)),
        ("overleaf_main", "live_overleaf_capture", overleaf_oid,
         overleaf_time, overleaf_prefix, len(overleaf)),
    ]
    con.executemany("INSERT INTO source_version VALUES (?, ?, ?, ?, ?, ?)", versions)
    for source_id, tree in (("submitted_revision1", submitted), ("overleaf_main", overleaf)):
        con.executemany(
            "INSERT INTO source_file VALUES (?, ?, ?, ?, ?)",
            ((source_id, path, mode, oid, size)
             for path, (mode, oid, size) in sorted(tree.items())),
        )

    paths = sorted(set(submitted) | set(overleaf))
    comparisons = []
    for path in paths:
        left, right = submitted.get(path), overleaf.get(path)
        if left is None:
            status = "OVERLEAF_ONLY"
        elif right is None:
            status = "SUBMITTED_ONLY"
        elif left[1] == right[1]:
            status = "IDENTICAL"
        else:
            status = "CONTENT_CHANGED"
        comparisons.append((path, status,
                           left[1] if left else None, left[2] if left else None,
                           right[1] if right else None, right[2] if right else None))
    con.executemany("INSERT INTO file_comparison VALUES (?, ?, ?, ?, ?, ?)", comparisons)
    con.commit()
    summary = {r[0]: {"paths": r[1], "submitted_bytes": r[2] or 0,
                      "overleaf_bytes": r[3] or 0}
               for r in con.execute("SELECT * FROM v_comparison_summary")}
    integrity = con.execute("PRAGMA quick_check").fetchone()[0]
    fk_violations = con.execute("PRAGMA foreign_key_check").fetchall()
    if integrity != "ok" or fk_violations:
        raise SystemExit(f"SQLite integrity check failed: {integrity}; FK={fk_violations}")
    con.close()

    with tsv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["relative_path", "comparison_status", "submitted_blob_oid",
                         "submitted_size_bytes", "overleaf_blob_oid", "overleaf_size_bytes"])
        for row in comparisons:
            writer.writerow([value if value is not None else "NA" for value in row])

    manifest = {
        "captured_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": "Git tree metadata only; no paper files modified or exported",
        "sources": [
            {"source_id": "submitted_revision1", "commit_oid": submitted_oid,
             "commit_time_utc": submitted_time, "tree_prefix": submitted_prefix,
             "file_count": len(submitted)},
            {"source_id": "overleaf_main", "commit_oid": overleaf_oid,
             "commit_time_utc": overleaf_time, "tree_prefix": overleaf_prefix,
             "file_count": len(overleaf)},
        ],
        "comparison_summary": summary,
        "sqlite_quick_check": integrity,
        "sqlite_foreign_key_violations": len(fk_violations),
        "sha256": {p.name: sha256(p) for p in (tsv_path, db_path, schema_path, queries_path)},
        "hash_semantics": "Git blob OIDs are recorded for per-file identity; no full-file SHA-256 sweep was performed.",
    }
    (args.output_dir / "CAPTURE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "quick_check": integrity,
                      "foreign_key_violations": len(fk_violations)}, indent=2))


if __name__ == "__main__":
    main()
