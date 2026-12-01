#!/usr/bin/env python3
"""Validate the committed compact snapshot and its exact MigrationBench files."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path


HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mb-root", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, default=HERE / "neb_data_infra_reconciliation_r1.sqlite")
    parser.add_argument("--manifest", type=Path, default=HERE / "neb_data_infra_reconciliation_r1.manifest.json")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if sha256(args.snapshot) != manifest["snapshot_sha256"]:
        raise SystemExit("snapshot SHA-256 does not match snapshot manifest")
    if args.snapshot.stat().st_size != manifest["snapshot_size_bytes"]:
        raise SystemExit("snapshot size does not match snapshot manifest")
    db = sqlite3.connect(args.snapshot)
    db.execute("PRAGMA foreign_keys=ON")
    quick = db.execute("PRAGMA quick_check").fetchone()[0]
    fk = db.execute("PRAGMA foreign_key_check").fetchall()
    if quick != "ok" or fk:
        raise SystemExit(f"integrity failure: quick_check={quick}; FK violations={len(fk)}")

    expected = {
        "source_variant": 3,
        "calculation_record": 135,
        "record_comparison": 135,
        "record_field_difference": 20,
        "r1_qe_artifact": 15,
        "r1_qe_identity_bridge": 45,
        "reconstruction_artifact": 5,
    }
    for table, value in expected.items():
        actual = db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        if actual != value:
            raise SystemExit(f"unexpected {table} rows: {actual} != {value}")

    bridge = db.execute(
        "SELECT rockfish_source_path,rockfish_source_sha256,rockfish_source_size_bytes,"
        "migrationbench_relative_path,migrationbench_sha256,migrationbench_size_bytes,identity_status "
        "FROM r1_qe_artifact ORDER BY migrationbench_relative_path"
    ).fetchall()
    for source_path, source_sha, source_size, relative, mb_sha, mb_size, identity in bridge:
        path = args.mb_root / relative
        if not path.is_file():
            raise SystemExit(f"missing MigrationBench raw artifact: {relative}")
        if sha256(path) != mb_sha or path.stat().st_size != mb_size:
            raise SystemExit(f"MigrationBench artifact changed since snapshot: {relative}")
        if source_sha != mb_sha or source_size != mb_size or identity != "EXACT_SHA256_MATCH":
            raise SystemExit(f"source bridge no longer matches: {source_path}")

    registry = {}
    for line in (args.mb_root / "registry/artifacts.sha256").read_text(encoding="utf-8").splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            registry[parts[1].strip()] = parts[0]
    for _, _, _, relative, mb_sha, _, _ in bridge:
        if registry.get(relative) != mb_sha:
            raise SystemExit(f"registry/artifacts.sha256 mismatch: {relative}")

    print(f"quick_check={quick}")
    print(f"foreign_key_violations={len(fk)}")
    for table, count in expected.items():
        print(f"{table}_rows={count}")
    print("raw_qe_sha256_bridges_verified=15")
    db.close()


if __name__ == "__main__":
    main()
