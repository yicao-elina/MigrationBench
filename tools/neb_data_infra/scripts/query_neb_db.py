#!/usr/bin/env python3
"""Query a user-supplied NEB JSON database and export one calculation record.

Export metadata stores source pointers, not file hashes or run/attempt provenance.
"""

import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

def find_calc_by_path(db, path_fragment):
    """Find calculation by directory path fragment."""
    matches = []
    for cid, calc in db.get("calculations", {}).items():
        directory = calc.get("directory", "")
        if path_fragment in directory or path_fragment in cid:
            matches.append((cid, calc))
    return matches


def list_by_source(db, source_filter=None):
    """List all calculations grouped by source."""
    by_source = {}
    for cid, calc in db.get("calculations", {}).items():
        source = calc.get("source", "unknown")
        if source_filter and source != source_filter:
            continue
        if source not in by_source:
            by_source[source] = []
        by_source[source].append({
            "id": cid,
            "directory": calc.get("directory", ""),
            "label": calc.get("pathway_label", ""),
            "has_energy": bool(calc.get("energetics", {}).get("E_forward_final"))
        })
    return by_source


def get_trajectory_files(calc):
    """Extract all trajectory file paths from calculation."""
    registry = calc.get("file_registry", {})
    directory = Path(calc.get("directory", "."))

    files = {}
    for key in ["sb2te3_xyz", "sb2te3_dat", "sb2te3_axsf", "extxyz_path"]:
        path = registry.get(key)
        if path:
            p = Path(path)
            if not p.is_absolute():
                p = directory / p
            files[key.replace("sb2te3_", "").replace("_path", "")] = str(p)

    files["path_files"] = {}
    for pf_key, pf_path in registry.get("path_files", {}).items():
        p = Path(pf_path)
        if not p.is_absolute():
            p = directory / p
        files["path_files"][pf_key] = str(p)

    return files


def create_trajectory_metadata(calc_id, calc, export_path):
    """Create metadata linking animation back to source NEB calculation."""
    registry = calc.get("file_registry", {})
    energetics = calc.get("energetics", {})

    metadata = {
        "source_db_id": calc_id,
        "source_path": calc.get("directory", ""),
        "pathway_label": calc.get("pathway_label", ""),
        "source": calc.get("source", "unknown"),
        "export_timestamp": datetime.now().isoformat(),
        "export_version": "1.0.0",
        "trajectory_files": {
            "xyz": registry.get("sb2te3_xyz"),
            "dat": registry.get("sb2te3_dat"),
            "axsf": registry.get("sb2te3_axsf"),
            "extxyz": registry.get("extxyz_path"),
        },
        "energetics": {
            "E_forward_final": energetics.get("E_forward_final"),
            "E_reverse_final": energetics.get("E_reverse_final"),
            "E_initial": energetics.get("E_initial"),
            "E_final": energetics.get("E_final"),
        } if energetics else None,
        "export_file": str(export_path),
    }
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Query NEB database")
    parser.add_argument("--db-path", required=True,
                       help="Path to the selected NEB JSON snapshot; the file is read-only")
    parser.add_argument("--list-all", action="store_true", help="List all calculations")
    parser.add_argument("--source", help="Filter by source (vdw_corr_DFT_D3, no_corr, etc.)")
    parser.add_argument("--find", help="Find calculation by path fragment")
    parser.add_argument("--calc-id", help="Get specific calculation by ID")
    parser.add_argument("--export", help="Export calculation data to JSON file")
    parser.add_argument("--export-metadata", help="Export metadata file (for animation tracking)")
    args = parser.parse_args()

    db_path = Path(args.db_path)
    if not db_path.exists():
        print(f"Database not found: {db_path}", file=sys.stderr)
        sys.exit(1)

    with db_path.open(encoding="utf-8") as f:
        db = json.load(f)

    print(f"Loaded database with {len(db.get('calculations', {}))} calculations")
    sources = list(db.get('metadata', {}).get('sources', {}).keys())
    print(f"Sources: {sources}")

    if args.list_all:
        by_source = list_by_source(db, args.source)
        for source, calcs in sorted(by_source.items()):
            print(f"\n=== {source} ({len(calcs)} calculations) ===")
            for c in calcs:
                status = "✓" if c["has_energy"] else "○"
                print(f"  {status} {c['id']}")
                print(f"     Dir: {c['directory']}")
                if c['label']:
                    print(f"     Label: {c['label']}")

    elif args.find:
        matches = find_calc_by_path(db, args.find)
        print(f"\nFound {len(matches)} match(es) for '{args.find}':")
        for cid, calc in matches:
            print(f"\n  {cid}:")
            print(f"    Directory: {calc.get('directory', 'N/A')}")
            files = get_trajectory_files(calc)
            print(f"    Trajectory files:")
            for k, v in files.items():
                if k != "path_files":
                    print(f"      {k}: {v}")

    elif args.calc_id:
        calc = db.get("calculations", {}).get(args.calc_id)
        if calc:
            print(f"\nCalculation: {args.calc_id}")
            print(json.dumps(calc, indent=2, default=str))
        else:
            print(f"Calculation not found: {args.calc_id}", file=sys.stderr)

    if args.export and (args.calc_id or args.find):
        if args.calc_id:
            data = db.get("calculations", {}).get(args.calc_id)
            calc_id = args.calc_id
        else:
            matches = find_calc_by_path(db, args.find)
            if matches:
                calc_id, data = matches[0]
            else:
                data = None

        if data:
            export_path = Path(args.export)
            export_path.parent.mkdir(parents=True, exist_ok=True)

            with open(export_path, 'w') as f:
                json.dump(data, f, indent=2, default=str)
            print(f"\nExported calculation to: {export_path}")

            # Export metadata for animation tracking
            if args.export_metadata:
                metadata = create_trajectory_metadata(calc_id, data, export_path)
                metadata_path = Path(args.export_metadata)
                metadata_path.parent.mkdir(parents=True, exist_ok=True)
                with open(metadata_path, 'w') as f:
                    json.dump(metadata, f, indent=2)
                print(f"Exported metadata to: {metadata_path}")
        else:
            print("No calculation found to export", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
