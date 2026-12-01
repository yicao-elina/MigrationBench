#!/usr/bin/env python3
"""Build an additive, non-resolving identity audit for Figure 5 sliding cells."""
import argparse
import csv
import datetime
import hashlib
import json
import pathlib
import sqlite3
import subprocess

FIG5_REL = pathlib.Path("paper/revision1/data_processed/current_release/fig5_corrected_input.tsv")
RAW_REL = pathlib.Path("analysis/neb_seed_paired_heatmap_20261031/raw_input/NEB_FIXED_PATH_CAMPAIGN_20261024.tsv")
FIG5_SHA_EXPECTED = "ee9d43cbb4f6141fb50730a073b25d0a71f6963379ab54614ebe4b17a5019ead"
RAW_SHA_EXPECTED = "b4eba10181b7d2111681b1810370108bfd0038636034389c1513cfed09549bb4"
FIG5_COMMIT = "cf18023f12c91850e95aa94495a076213e84e9f5"
RAW_COMMIT = "8346a1998e7eb0794c00ec144d49a4a0f0841cbd"
FIG5_SOURCE_ID = "FIG5_CURRENT_RELEASE"
RAW_SOURCE_ID = "FIXED_PATH_RAW_CAMPAIGN"
PATH_MAP = {
    "sliding_pristine_fixed": "pristine",
    "sliding_cr_in_gap_fixed": "cr_in_gap",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_tsv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def integer_seed(value):
    parsed = float(value)
    if parsed != int(parsed):
        raise ValueError("non-integer training seed: {}".format(value))
    return int(parsed)


def as_float(value):
    return float(value) if value not in (None, "") else None


def git_commit(repo, rel_path):
    return subprocess.check_output(
        ["git", "-C", str(repo), "log", "-1", "--format=%H", "--", str(rel_path)],
        universal_newlines=True,
    ).strip()


def classify(fig_sha, context_count, context_hashes, raw_hash_count, raw_hash):
    if context_count == 0 or not context_hashes:
        return "IDENTITY_UNRESOLVED_MISSING_CONTEXT_HASH"
    if len(context_hashes) != 1:
        return "IDENTITY_UNRESOLVED_NONUNIQUE_CONTEXT_HASH"
    if raw_hash_count == 0 or not raw_hash:
        return "IDENTITY_UNRESOLVED_MISSING_RAW_HASH"
    if raw_hash_count != 1:
        return "IDENTITY_UNRESOLVED_NONUNIQUE_RAW_HASH"
    context_hash = next(iter(context_hashes))
    if fig_sha and fig_sha == raw_hash:
        return "IDENTITY_MATCH_REQUIRES_PRODUCER_LINK"
    if context_hash != raw_hash:
        return "IDENTITY_UNRESOLVED_DIFFERENT_HASHES"
    if not fig_sha:
        return "IDENTITY_UNRESOLVED_FIGURE_SHA_MISSING"
    return "IDENTITY_UNRESOLVED_DIFFERENT_HASHES"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    args = parser.parse_args()
    repo = args.repo_root.resolve()
    output = args.output.resolve()
    if output.exists():
        raise SystemExit("refusing to overwrite existing output: {}".format(output))
    manifest_path = output.with_name("snapshot_manifest.json")
    if manifest_path.exists():
        raise SystemExit("refusing to overwrite an existing manifest")
    fig_path, raw_path = repo / FIG5_REL, repo / RAW_REL
    fig_sha, raw_sha = sha256(fig_path), sha256(raw_path)
    if fig_sha != FIG5_SHA_EXPECTED or raw_sha != RAW_SHA_EXPECTED:
        raise SystemExit("source SHA mismatch; review and explicitly update the pins")
    if git_commit(repo, FIG5_REL) != FIG5_COMMIT or git_commit(repo, RAW_REL) != RAW_COMMIT:
        raise SystemExit("source commit mismatch; review and explicitly update the pins")

    fig_rows, raw_rows = read_tsv(fig_path), read_tsv(raw_path)
    if len(fig_rows) != 120 or len(raw_rows) != 240:
        raise SystemExit("unexpected source row counts")
    context = {}
    for line, row in enumerate(fig_rows, start=2):
        if row["task_block"] != "Sliding" and row.get("model_sha256"):
            context.setdefault(row["row_id"], []).append({
                "source_line": line,
                "column_id": row["column_id"],
                "model_sha256": row["model_sha256"].lower(),
            })
    raw_index = {}
    for row in raw_rows:
        key = (row["model_family"], integer_seed(row["training_seed"]), row["path_id"])
        raw_index.setdefault(key, []).append(row)

    target_rows = [r for r in fig_rows if r["column_id"] in PATH_MAP and not r.get("model_sha256")]
    if len(target_rows) != 24:
        raise SystemExit("expected 24 fixed-sliding Figure 5 rows")
    if len(set(r["row_id"] for r in target_rows)) != 12:
        raise SystemExit("expected 12 model/seed groups")

    output.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(output))
    try:
        schema = pathlib.Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
        connection.executescript(schema)
        connection.execute(
            "INSERT INTO source_snapshot VALUES (?, ?, ?, ?, ?, ?)",
            (FIG5_SOURCE_ID, FIG5_COMMIT, FIG5_REL.as_posix(), fig_sha, len(fig_rows),
             "Submitted Revision 1 Figure 5 corrected input"),
        )
        connection.execute(
            "INSERT INTO source_snapshot VALUES (?, ?, ?, ?, ?, ?)",
            (RAW_SOURCE_ID, RAW_COMMIT, RAW_REL.as_posix(), raw_sha, len(raw_rows),
             "Source-native fixed-path sliding campaign rows"),
        )
        for fig_line, fig in enumerate(fig_rows, start=2):
            if fig["column_id"] not in PATH_MAP or fig.get("model_sha256"):
                continue
            family = fig["family"]
            seed = integer_seed(fig["training_seed"])
            path_id = PATH_MAP[fig["column_id"]]
            raw_group = raw_index.get((family, seed, path_id), [])
            context_cells = context.get(fig["row_id"], [])
            context_hashes = set(row["model_sha256"] for row in context_cells)
            raw_hashes = sorted(set(r["model_sha256"].lower() for r in raw_group if r.get("model_sha256")))
            geometry_hashes = sorted(set(r["path_geometry_sha256"].lower() for r in raw_group
                                         if r.get("path_geometry_sha256")))
            dft_geometry_hashes = sorted(set(r["dft_path_geometry_sha256"].lower() for r in raw_group
                                             if r.get("dft_path_geometry_sha256")))
            raw_status_values = {
                key: sorted(set(row[key] for row in raw_group if row.get(key)))
                for key in ("scientific_status", "publication_status", "dft_reference_status", "dataset_status")
            }
            record_ids = [r["record_id"] for r in sorted(raw_group, key=lambda r: int(r["image_index"]))]
            fig_sha_value = (fig.get("model_sha256") or "").lower() or None
            context_hash = next(iter(context_hashes)) if len(context_hashes) == 1 else None
            raw_hash = raw_hashes[0] if len(raw_hashes) == 1 else None
            status = classify(fig_sha_value, len(context.get(fig["row_id"], [])), context_hashes,
                              len(raw_hashes), raw_hash)
            if (len(context.get(fig["row_id"], [])) != 6 or len(context_hashes) != 1
                    or len(raw_group) != 10 or len(raw_hashes) != 1
                    or len(geometry_hashes) != 1 or len(dft_geometry_hashes) != 1
                    or status != "IDENTITY_UNRESOLVED_DIFFERENT_HASHES"):
                raise SystemExit("source identity shape changed for {}".format(fig["row_id"]))
            row_key = "{}::{}".format(fig["row_id"], fig["column_id"])
            values = (
                 row_key, FIG5_SOURCE_ID, fig_line, fig["row_id"], family, seed,
                 fig["column_id"], fig["column_label"], fig["metric_type"],
                 as_float(fig.get("raw_value_eV")), as_float(fig.get("predicted_value_eV")),
                 as_float(fig.get("error_eV")), as_float(fig.get("absolute_error_eV")), fig_sha_value,
                 len(context_cells), len(context_hashes), context_hash,
                 json.dumps(context_cells, separators=(",", ":")),
                 RAW_SOURCE_ID, family, path_id, len(raw_group),
                 json.dumps(record_ids, separators=(",", ":")), len(raw_hashes), raw_hash,
                 len(geometry_hashes), geometry_hashes[0] if len(geometry_hashes) == 1 else None,
                 len(dft_geometry_hashes), dft_geometry_hashes[0] if len(dft_geometry_hashes) == 1 else None,
                 json.dumps(raw_status_values, separators=(",", ":")),
                 status, fig["scientific_status"], fig["publication_status"], fig["source_artifact"])
            connection.execute(
                "INSERT INTO fig5_identity_audit VALUES ({})".format(
                    ", ".join("?" for _ in values)
                ),
                values,
            )
        connection.commit()
        integrity = connection.execute("PRAGMA quick_check").fetchone()[0]
        fk_errors = connection.execute("PRAGMA foreign_key_check").fetchall()
        counts = connection.execute(
            "SELECT identity_status, COUNT(*) FROM fig5_identity_audit GROUP BY identity_status"
        ).fetchall()
        if integrity != "ok" or fk_errors or sum(n for _, n in counts) != 24:
            raise SystemExit("SQLite validation failed")
        connection.close()
        builder_commit = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], universal_newlines=True
        ).strip()
        package_dir = pathlib.Path(__file__).resolve().parent
        def package_sha(name):
            return sha256(package_dir / name)
        manifest = {
            "snapshot_id": "fig5_checkpoint_identity_audit_20261201_r1",
            "captured_utc": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat(),
            "repository_base_commit": builder_commit,
            "source_rows": {"fig5": len(fig_rows), "fixed_path": len(raw_rows), "audited_cells": 24,
                            "model_seed_groups": 12},
            "source_files": [
                {"source_id": FIG5_SOURCE_ID, "path": FIG5_REL.as_posix(),
                 "last_change_commit": FIG5_COMMIT, "sha256": fig_sha, "rows": len(fig_rows)},
                {"source_id": RAW_SOURCE_ID, "path": RAW_REL.as_posix(),
                 "last_change_commit": RAW_COMMIT, "sha256": raw_sha, "rows": len(raw_rows)},
            ],
            "database": {"path": output.name, "bytes": output.stat().st_size,
                         "sha256": sha256(output), "sqlite_user_version": 1,
                         "quick_check": integrity, "foreign_key_violations": len(fk_errors)},
            "identity_audit_status_counts": {status: count for status, count in counts},
            "scope": "Identity conflict audit only; no Figure 5 SHA backfill or scientific-status promotion.",
            "package_file_sha256": {
                name: package_sha(name) for name in ("README.md", "schema.sql", "queries.sql", "build_identity_audit.py")
            },
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"output": str(output), "rows": 24, "quick_check": integrity,
                          "foreign_key_violations": len(fk_errors), "status_counts": counts,
                          "fig5_sha256": fig_sha, "raw_sha256": raw_sha,
                          "database_sha256": sha256(output)}, indent=2))
    finally:
        try:
            connection.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
