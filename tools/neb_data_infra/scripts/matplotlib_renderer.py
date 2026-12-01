#!/usr/bin/env python3
"""Matplotlib-based NEB Animation Renderer.

Fallback renderer when POV-Ray is not available.
Produces publication-quality static images and animations.
"""

import numpy as np
import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from ase import Atoms
from ase.io import read
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.collections import LineCollection
import matplotlib.patheffects as path_effects

# JHU Colors
JHU_COLORS = {
    "Te": np.array([204, 163, 0]) / 255,
    "Sb": np.array([115, 115, 140]) / 255,
    "Cr": np.array([0, 46, 166]) / 255,
}

ATOM_SIZES = {"Te": 300, "Sb": 280, "Cr": 200}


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
        cutoffs = {("Cr", "Te"): 3.2, ("Cr", "Sb"): 3.4, ("Te", "Sb"): 3.2, ("Te", "Te"): 3.0, ("Sb", "Sb"): 3.0}

    bonds = []
    pos = atoms.positions
    sym = atoms.get_chemical_symbols()

    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            pair = tuple(sorted([sym[i], sym[j]]))
            cutoff = cutoffs.get(pair, 3.0)
            dist = np.linalg.norm(pos[i] - pos[j])
            if dist <= cutoff:
                bonds.append((i, j, dist))

    return bonds


def render_frame_matplotlib(frame_data, energy, frame_idx, total_frames, output_path, dpi=200):
    """Render a single frame using matplotlib."""
    species = frame_data["species"]
    positions = frame_data["positions"]

    # Calculate center and bounds
    center = positions.mean(axis=0)

    # Side view projection (looking along y-axis)
    x = positions[:, 0]
    z = positions[:, 2]

    # Create figure with white background
    fig, ax = plt.subplots(1, 1, figsize=(10, 8), facecolor='white')
    ax.set_facecolor('white')

    # Draw bonds first (behind atoms)
    atoms = Atoms(symbols=species, positions=positions)
    bonds = compute_bonds(atoms)

    for i, j, dist in bonds:
        # Only draw bonds in the xz plane for side view
        ax.plot([positions[i, 0], positions[j, 0]],
                [positions[i, 2], positions[j, 2]],
                'k-', linewidth=1.5, alpha=0.4, zorder=1)

    # Draw atoms
    for i, (sp, pos) in enumerate(zip(species, positions)):
        color = JHU_COLORS.get(sp, [0.5, 0.5, 0.5])
        size = ATOM_SIZES.get(sp, 250)

        # Shadow/glow effect
        ax.scatter(pos[0], pos[2], s=size*1.2, c='gray', alpha=0.2, zorder=2)

        # Main atom
        ax.scatter(pos[0], pos[2], s=size, c=[color], edgecolors='black',
                   linewidths=0.8, zorder=3, alpha=0.9)

        # Element label for dopant
        if sp == "Cr":
            ax.annotate("Cr", (pos[0], pos[2]), fontsize=8, ha='center',
                       va='center', fontweight='bold', color='white',
                       zorder=4)

    # Styling
    ax.set_aspect('equal')
    ax.set_xlabel('X (Å)', fontsize=12)
    ax.set_ylabel('Z (Å)', fontsize=12)

    # Title with energy info
    title = f"Frame {frame_idx + 1}/{total_frames}"
    if energy is not None:
        title += f" | E = {energy:.3f} eV"
    ax.set_title(title, fontsize=14, fontweight='bold')

    # Remove axes for cleaner look (optional - Nature style)
    ax.axis('off')

    # Add subtle grid
    ax.grid(True, alpha=0.15, linestyle='-', linewidth=0.5)

    # Fixed figure size for consistent frame dimensions
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight',
                facecolor='white', edgecolor='none', pad_inches=0.05)
    plt.close()

    # Ensure consistent size by re-saving with fixed dimensions if needed
    from PIL import Image
    with Image.open(output_path) as img:
        # Standardize to fixed width
        target_width = 1920
        if img.width != target_width:
            ratio = target_width / img.width
            target_height = int(img.height * ratio)
            img_resized = img.resize((target_width, target_height), Image.LANCZOS)
            img_resized.save(output_path, 'PNG')

    return output_path if os.path.exists(output_path) else None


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
        "renderer": "matplotlib",
    }


def main():
    parser = argparse.ArgumentParser(description="Render NEB trajectory with Matplotlib")
    parser.add_argument("--neb-dir", required=True, help="Path to NEB directory")
    parser.add_argument("--calc-id", required=True, help="Database ID for metadata")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--frame-skip", type=int, default=1, help="Render every Nth frame")
    parser.add_argument("--dpi", type=int, default=200, help="Output DPI")
    parser.add_argument("--metadata-out", help="Output JSON with metadata")
    args = parser.parse_args()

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

    render_params = {
        "renderer": "matplotlib",
        "dpi": args.dpi,
        "colors": {k: v.tolist() for k, v in JHU_COLORS.items()},
    }

    all_metadata = []
    rendered = []
    frame_indices = range(0, len(frames), args.frame_skip)

    for idx in frame_indices:
        frame = frames[idx]
        energy = energies[idx] if energies is not None and idx < len(energies) else None

        output = str(output_dir / f"frame_{idx:04d}.png")
        result = render_frame_matplotlib(frame, energy, idx, len(frames), output, args.dpi)

        if result:
            meta = create_frame_metadata(
                args.calc_id, idx, len(frames), energy, neb_dir, render_params
            )
            all_metadata.append(meta)
            print(f"  ✓ Frame {idx:04d}")
            rendered.append(result)
        else:
            print(f"  ✗ Frame {idx:04d} (failed)", file=sys.stderr)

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
                "renderer": "matplotlib",
            }, f, indent=2)
        print(f"\nMetadata saved: {metadata_path}")

    print(f"\nRendered {len(rendered)}/{len(frame_indices)} frames")

    if energies is not None:
        print(f"Energy range: {energies.min():.3f} - {energies.max():.3f} eV")
        print(f"Barrier height: {energies.max() - energies.min():.3f} eV")


if __name__ == "__main__":
    main()
