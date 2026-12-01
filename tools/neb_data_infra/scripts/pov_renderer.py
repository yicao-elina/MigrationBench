#!/usr/bin/env python3
"""POV-Ray NEB Animation Renderer with Metadata Tracking.

Each rendered frame includes metadata linking back to:
- Source NEB calculation ID
- Original trajectory file paths
- Energy profile data
- Rendering parameters used
"""

import numpy as np
import sys
import json
import argparse
import hashlib
import subprocess
from pathlib import Path
from datetime import datetime
from ase.io import write
from ase import Atoms

# JHU Colors (from CLAUDE.md)
JHU_COLORS = {
    "Te": [204/255, 163/255, 0/255],
    "Sb": [115/255, 115/255, 140/255],
    "Cr": [0/255, 46/255, 166/255],
}

# POV-Ray settings (Nature quality)
CANVAS_W, CANVAS_H = 2400, 1800
ROTATION = "5y,-80x"
RADII = 0.4
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pov_settings.json"


def load_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        config = json.load(stream)
    for key in ("render_settings", "lighting", "colors", "bond_cutoffs", "povray_quality"):
        if key not in config:
            raise ValueError(f"render config is missing required section: {key}")
    if config["povray_quality"].get("output_format", "PNG").upper() != "PNG":
        raise ValueError("this renderer currently supports PNG output only")
    return config


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_xyz(filepath):
    """Parse multi-frame XYZ file."""
    frames = []
    with open(filepath) as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        try:
            nat = int(line)
        except ValueError:
            i += 1
            continue

        i += 2
        species, positions = [], []

        for j in range(nat):
            if i + j >= len(lines):
                break
            parts = lines[i + j].split()
            if len(parts) >= 4:
                species.append(parts[0])
                positions.append([float(parts[1]), float(parts[2]), float(parts[3])])

        if len(species) == nat:
            frames.append({"species": species, "positions": np.array(positions)})

        i += nat

    return frames


def parse_dat(filepath):
    """Parse sb2te3.dat energy profile."""
    coords, energies = [], []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    coords.append(float(parts[0]))
                    energies.append(float(parts[1]))
                except ValueError:
                    continue
    return np.array(coords), np.array(energies)


def compute_bonds(atoms, cutoffs=None):
    """Compute bonds based on element-specific cutoffs."""
    if cutoffs is None:
        cutoffs = {
            ("Cr", "Te"): 3.2, ("Cr", "Sb"): 3.4,
            ("Te", "Sb"): 3.2, ("Te", "Te"): 3.0,
            ("Sb", "Sb"): 3.0
        }

    bonds = []
    pos = atoms.positions
    sym = atoms.get_chemical_symbols()

    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            pair = tuple(sorted([sym[i], sym[j]]))
            cutoff = cutoffs.get(pair, 3.0)
            dist = np.linalg.norm(pos[i] - pos[j])
            if dist <= cutoff:
                bonds.append((i, j))

    return bonds


def render_frame(atoms, output_path, bonds=None, config=None):
    """Render single frame using POV-Ray."""
    config = config or {}
    render = config.get("render_settings", {})
    lighting = config.get("lighting", {}).get("area_light", {})
    quality = config.get("povray_quality", {})
    output_path = Path(output_path)
    pov_path = output_path.with_suffix(".pov")
    canvas_w = int(render.get("canvas_width", CANVAS_W))
    canvas_h = int(render.get("canvas_height", CANVAS_H))
    rotation = render.get("rotation", ROTATION)
    radii = float(render.get("radii", RADII))
    bond_width = float(render.get("bond_width", 0.07))
    background = tuple(render.get("background", [1.0, 1.0, 1.0, 0.0]))
    light = [
        lighting.get("position", [15.0, 20.0, 50.0]),
        lighting.get("color", "White"),
        float(lighting.get("intensity", 0.7)),
        float(lighting.get("intensity", 0.7)),
        *lighting.get("size", [5, 5]),
    ]
    colors_by_symbol = config.get("colors", JHU_COLORS)

    colors = [colors_by_symbol.get(a.symbol, [0.5, 0.5, 0.5]) for a in atoms]

    povray_settings = {
        "display": False,
        "pause": False,
        "transparent": True,
        "canvas_width": canvas_w,  # ASE derives height from width; POV-Ray receives configured height.
        "camera_type": render.get("camera_type", "orthographic"),
        "camera_dist": float(render.get("camera_dist", 80.0)),
        "area_light": light,
        "background": background,
        "celllinewidth": float(render.get("celllinewidth", 0.05)),
    }

    if bonds:
        povray_settings["bondatoms"] = bonds
        povray_settings["bondlinewidth"] = bond_width

    generic_settings = {
        "rotation": rotation,
        "radii": radii,
        "show_unit_cell": 0,
        "colors": colors,
    }

    write(str(pov_path), atoms, format="pov", povray_settings=povray_settings, **generic_settings)

    command = [
        "povray", f"+I{pov_path}", f"+O{output_path}", f"+W{canvas_w}", f"+H{canvas_h}",
        f"+Q{int(quality.get('quality', 9))}", f"+A{float(quality.get('antialias', 0.1))}",
        "+FN", "+UA",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as exc:
        print(f"Could not start POV-Ray: {exc}", file=sys.stderr)
        result = None
    finally:
        pov_path.unlink(missing_ok=True)

    return output_path if result and result.returncode == 0 and output_path.is_file() else None


def create_frame_metadata(calc_id, frame_idx, total_frames, energy, neb_dir, render_params):
    """Create per-frame metadata."""
    return {
        "source_db_id": calc_id,
        "frame_index": frame_idx,
        "total_frames": total_frames,
        "energy_ev": float(energy) if energy is not None else None,
        "source_neb_dir": str(neb_dir),
        "render_timestamp": datetime.now().isoformat(),
        "render_params": render_params,
    }


def main():
    parser = argparse.ArgumentParser(description="Render NEB trajectory with POV-Ray")
    parser.add_argument("--neb-dir", required=True, help="Path to NEB directory")
    parser.add_argument("--calc-id", required=True, help="Database ID for metadata tracking")
    parser.add_argument("--output-dir", required=True, help="Output directory for frames")
    parser.add_argument("--frame-skip", type=int, default=1, help="Render every Nth frame")
    parser.add_argument("--single-frame", type=int, help="Render only specific frame")
    parser.add_argument("--metadata-out", help="Output JSON with full animation metadata")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="POV-Ray settings JSON (default: package config)")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(f"invalid POV-Ray config: {exc}")

    neb_dir = Path(args.neb_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    xyz_file = neb_dir / "sb2te3.xyz"
    dat_file = neb_dir / "sb2te3.dat"

    if not xyz_file.exists():
        print(f"Error: XYZ file not found: {xyz_file}", file=sys.stderr)
        sys.exit(1)

    frames = parse_xyz(str(xyz_file))
    print(f"Loaded {len(frames)} frames from {xyz_file}")

    energies = None
    if dat_file.exists():
        coords, energies = parse_dat(str(dat_file))
        print(f"Loaded energy profile: {len(energies)} points")

    render = config["render_settings"]
    render_params = {
        "canvas_size": [int(render.get("canvas_width", CANVAS_W)), int(render.get("canvas_height", CANVAS_H))],
        "rotation": render.get("rotation", ROTATION),
        "radii": float(render.get("radii", RADII)),
        "bond_width": float(render.get("bond_width", 0.07)),
        "colors": config["colors"],
        "config_path": str(args.config.resolve()),
        "config_sha256": sha256(args.config),
    }

    all_metadata = []
    rendered = []
    frame_indices = range(0, len(frames), args.frame_skip)

    if args.single_frame is not None:
        if 0 <= args.single_frame < len(frames):
            frame_indices = [args.single_frame]
        else:
            print(f"Frame {args.single_frame} out of range", file=sys.stderr)
            sys.exit(1)

    for idx in frame_indices:
        frame = frames[idx]
        atoms = Atoms(symbols=frame["species"], positions=frame["positions"])
        cutoffs = {
            tuple(sorted(key.split("_", 1))): float(value)
            for key, value in config["bond_cutoffs"].items()
        }
        bonds = compute_bonds(atoms, cutoffs)

        output = output_dir / f"frame_{idx:04d}.png"
        result = render_frame(atoms, output, bonds, config)

        if result:
            energy = energies[idx] if energies is not None and idx < len(energies) else None
            meta = create_frame_metadata(
                args.calc_id, idx, len(frames), energy, neb_dir, render_params
            )
            all_metadata.append(meta)
            print(f"  ✓ Frame {idx:04d}")
            rendered.append(result)
        else:
            print(f"  ✗ Frame {idx:04d} (failed)", file=sys.stderr)

    # Write metadata
    if args.metadata_out:
        metadata_path = Path(args.metadata_out)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metadata_path, 'w') as f:
            json.dump({
                "animation_id": args.calc_id,
                "total_frames": len(frames),
                "rendered_frames": len(rendered),
                "render_timestamp": datetime.now().isoformat(),
                "frames": all_metadata,
            }, f, indent=2)
        print(f"\nMetadata saved: {metadata_path}")

    print(f"\nRendered {len(rendered)}/{len(frame_indices)} frames")

    if energies is not None:
        print(f"Energy range: {energies.min():.3f} - {energies.max():.3f} eV")
        print(f"Barrier height: {energies.max() - energies.min():.3f} eV")


if __name__ == "__main__":
    main()
