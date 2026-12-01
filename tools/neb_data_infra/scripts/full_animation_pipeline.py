#!/usr/bin/env python3
"""Render and assemble a NEB animation preview from a selected JSON record.

This pipeline:
1. Queries the NEB database for a calculation
2. Renders frames using POV-Ray with per-frame metadata
3. Assembles frames into GIF/MP4 animation
4. Writes source-path pointers for later review; this is not full provenance

Output structure:
  output/
  ├── animations/{calc_id}.gif
  ├── frames/{calc_id}/frame_0001.png
  ├── cache/{calc_id}_trajectory.json
  └── metadata/{calc_id}_animation_metadata.json
"""

import json
import subprocess
import sys
import shutil
from pathlib import Path
from datetime import datetime

PACKAGE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_DIR.parents[1]
SCRIPTS_DIR = PACKAGE_DIR / "scripts"
DEFAULT_CONFIG = PACKAGE_DIR / "configs" / "pov_settings.json"


def run_query(calc_id, db_path, output_json, metadata_json):
    """Query an exact calculation ID from the explicitly selected JSON snapshot."""
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "query_neb_db.py"),
        "--db-path", str(db_path),
        "--calc-id", str(calc_id),
        "--export", str(output_json),
        "--export-metadata", str(metadata_json)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0, result.stdout, result.stderr


def check_povray():
    """Check if POV-Ray is available."""
    return shutil.which("povray") is not None


def run_render(neb_dir, calc_id, output_dir, metadata_out, frame_skip, config_path,
               use_matplotlib=False):
    """Render frames with POV-Ray or Matplotlib fallback."""

    if use_matplotlib or not check_povray():
        if not use_matplotlib:
            print("  ⚠ POV-Ray not found, using Matplotlib fallback")
        renderer_script = "matplotlib_renderer.py"
    else:
        renderer_script = "pov_renderer.py"

    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / renderer_script),
        "--neb-dir", str(neb_dir),
        "--calc-id", str(calc_id),
        "--output-dir", str(output_dir),
        "--metadata-out", str(metadata_out),
        "--frame-skip", str(frame_skip),
    ]
    if renderer_script == "pov_renderer.py":
        cmd.extend(["--config", str(config_path)])
    result = subprocess.run(cmd)
    return result.returncode == 0


def check_ffmpeg():
    """Check if ffmpeg is available."""
    return shutil.which("ffmpeg") is not None


def run_assemble(frame_dir, output_gif, metadata_path):
    """Assemble frames into GIF with metadata."""
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "assemble_animation.py"),
        "--frame-dir", str(frame_dir),
        "--output", str(output_gif),
        "--fps", "10",
        "--metadata-out", str(metadata_path)
    ]

    # Use imageio if ffmpeg not available
    if not check_ffmpeg():
        print("  ⚠ ffmpeg not found, using imageio fallback")
        cmd.extend(["--method", "imageio"])
    else:
        print("  ✓ Using ffmpeg for assembly")

    result = subprocess.run(cmd)
    return result.returncode == 0


def create_master_metadata(calc_id, neb_dir, paths, db_info_path):
    """Create master metadata file linking everything together."""
    # Load database info
    if db_info_path.exists():
        with open(db_info_path) as f:
            db_info = json.load(f)
    else:
        db_info = {}

    master = {
        "animation_id": calc_id,
        "pipeline_version": "1.0.0",
        "created": datetime.now().isoformat(),
        "source": {
            "neb_directory": str(neb_dir),
            "database_id": calc_id,
            "pathway_label": db_info.get("pathway_label", ""),
            "source_type": db_info.get("source", "unknown"),
        },
        "outputs": {
            "animation_gif": str(paths["animation"]),
            "frame_directory": str(paths["frames"]),
            "trajectory_cache": str(paths["cache"]),
            "render_metadata": str(paths["render_meta"]),
            "assembly_metadata": str(paths["assembly_meta"]),
        },
        "upstream_files": {
            "xyz": db_info.get("trajectory_files", {}).get("xyz"),
            "dat": db_info.get("trajectory_files", {}).get("dat"),
            "axsf": db_info.get("trajectory_files", {}).get("axsf"),
        },
        "energetics": db_info.get("energetics", {}),
        "provenance_scope": "SOURCE_PATH_POINTERS_ONLY; input/output hashes, environment, and run/attempt lineage are not captured",
    }

    master_path = paths["master"]
    with open(master_path, 'w') as f:
        json.dump(master, f, indent=2)

    return master_path


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Full NEB animation pipeline")
    parser.add_argument("--neb-dir", required=True, help="NEB calculation directory")
    parser.add_argument("--calc-id", required=True, help="Database ID (e.g., 2layer/L_gap_center)")
    parser.add_argument("--db-path", required=True, help="Selected NEB JSON snapshot; read-only")
    parser.add_argument("--output-base", required=True,
                        help="Explicit output directory outside the repository")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="POV-Ray render settings JSON")
    parser.add_argument("--frame-skip", type=int, default=1, help="Render every Nth frame")
    args = parser.parse_args()

    neb_dir = Path(args.neb_dir)
    calc_id = args.calc_id
    safe_id = calc_id.replace("/", "_")

    # Keep all generated assets under the caller-selected output root.
    output_base = Path(args.output_base).expanduser().resolve()
    try:
        output_base.relative_to(REPO_ROOT)
    except ValueError:
        pass
    else:
        parser.error("--output-base must be outside the MigrationBench checkout")
    anim_dir = output_base / "animations"
    frame_dir = output_base / "frames" / safe_id
    cache_dir = output_base / "cache"
    meta_dir = output_base / "metadata"

    for d in [anim_dir, frame_dir, cache_dir, meta_dir]:
        d.mkdir(parents=True, exist_ok=True)

    paths = {
        "animation": anim_dir / f"{safe_id}.gif",
        "frames": frame_dir,
        "cache": cache_dir / f"{safe_id}_trajectory.json",
        "render_meta": meta_dir / f"{safe_id}_render_metadata.json",
        "assembly_meta": meta_dir / f"{safe_id}_assembly_metadata.json",
        "master": meta_dir / f"{safe_id}_master_metadata.json",
        "db_info": cache_dir / f"{safe_id}_db_info.json",
    }

    print("=" * 70)
    print(f"NEB Animation Pipeline")
    print(f"Calculation ID: {calc_id}")
    print(f"NEB Directory: {neb_dir}")
    print("=" * 70)

    # Step 1: Query database
    print("\n[1/4] Querying database...")
    success, stdout, stderr = run_query(calc_id, args.db_path, paths["cache"], paths["db_info"])
    if success:
        print(f"  ✓ Database info cached: {paths['db_info']}")
    else:
        print("ERROR: Could not resolve the selected calculation from the chosen database", file=sys.stderr)
        if stderr:
            print(f"      {stderr[:200]}")
        return 1

    # Step 2: Render frames (auto-detect renderer)
    renderer = "POV-Ray" if check_povray() else "Matplotlib"
    print(f"\n[2/4] Rendering frames with {renderer}...")
    if not run_render(neb_dir, calc_id, frame_dir, paths["render_meta"],
                      args.frame_skip, args.config):
        print("ERROR: Rendering failed", file=sys.stderr)
        return 1

    # Check if frames were created
    frame_count = len(list(frame_dir.glob("frame_*.png")))
    if frame_count == 0:
        print("ERROR: No frames were rendered", file=sys.stderr)
        return 1
    print(f"  ✓ Rendered {frame_count} frames")

    # Step 3: Assemble animation
    print("\n[3/4] Assembling animation...")
    if not run_assemble(frame_dir, paths["animation"], paths["assembly_meta"]):
        print("ERROR: Assembly failed", file=sys.stderr)
        return 1
    print(f"  ✓ Animation: {paths['animation']}")

    # Step 4: Create master metadata
    print("\n[4/4] Creating metadata chain...")
    master_path = create_master_metadata(calc_id, neb_dir, paths, paths["db_info"])
    print(f"  ✓ Master metadata: {master_path}")

    print("\n" + "=" * 70)
    print("Pipeline complete!")
    print("=" * 70)
    print(f"\nOutputs:")
    print(f"  Animation:    {paths['animation']}")
    print(f"  Frames:       {frame_dir} ({frame_count} frames)")
    print(f"  Metadata:     {master_path}")
    print(f"\nTo trace back to source:")
    print(f"  1. Open {master_path}")
    print(f"  2. Check 'source.database_id' and 'upstream_files' (paths only; hashes are not recorded)")
    print(f"  3. Original NEB directory: {neb_dir}")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    exit(main())
