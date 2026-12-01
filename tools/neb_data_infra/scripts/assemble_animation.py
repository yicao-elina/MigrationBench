#!/usr/bin/env python3
"""Assemble rendered frames into GIF or MP4 animation with metadata."""

import argparse
import subprocess
import json
import sys
from pathlib import Path
from datetime import datetime


def assemble_ffmpeg(frame_dir, output, fps=10, codec="gif", quality=None):
    """Assemble frames using ffmpeg."""
    frame_pattern = str(frame_dir / "frame_%04d.png")

    cmd = ["ffmpeg", "-y", "-framerate", str(fps), "-i", frame_pattern]

    if codec == "gif":
        cmd.extend(["-vf", f"fps={fps},scale=1200:-1:flags=lanczos,split[s0][s1];"
                     "[s0]palettegen=max_colors=128[p];[s1][p]paletteuse"])
        cmd.extend(["-loop", "0"])
    elif codec == "mp4":
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
        if quality:
            cmd.extend(["-crf", str(quality)])

    cmd.append(str(output))

    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0


def assemble_imageio(frame_dir, output, fps=10, quality=8):
    """Assemble frames using imageio (Python fallback)."""
    try:
        import imageio.v3 as iio
        from PIL import Image
        import numpy as np
    except ImportError:
        print("imageio or PIL not installed. Install with: pip install imageio pillow")
        return False

    frames = sorted(frame_dir.glob("frame_*.png"))
    if not frames:
        print("No frames found")
        return False

    # Load all images and resize to common size
    images = []
    target_size = None

    for f in frames:
        img = Image.open(f)
        if target_size is None:
            target_size = img.size
        elif img.size != target_size:
            # Resize to match first frame
            img = img.resize(target_size, Image.LANCZOS)
        images.append(np.array(img))

    print(f"  Assembling {len(images)} frames at {target_size}")

    if output.suffix == ".gif":
        iio.imwrite(str(output), images, duration=1000//fps, loop=0, quantizer=2)
    else:
        print(f"Format {output.suffix} not supported by imageio fallback")
        return False

    return True


def main():
    parser = argparse.ArgumentParser(description="Assemble frames into animation")
    parser.add_argument("--frame-dir", required=True, help="Directory with frame_*.png files")
    parser.add_argument("--output", required=True, help="Output file (.gif or .mp4)")
    parser.add_argument("--fps", type=int, default=10, help="Frames per second")
    parser.add_argument("--quality", type=int, default=8, help="Quality (lower=better)")
    parser.add_argument("--method", choices=["ffmpeg", "imageio"], default="ffmpeg",
                       help="Assembly method")
    parser.add_argument("--metadata-out", help="Write assembly metadata to JSON")
    args = parser.parse_args()

    frame_dir = Path(args.frame_dir)
    output = Path(args.output)

    if not frame_dir.exists():
        print(f"Frame directory not found: {frame_dir}", file=sys.stderr)
        return 1

    frames = list(frame_dir.glob("frame_*.png"))
    if not frames:
        print(f"No frames found in {frame_dir}", file=sys.stderr)
        return 1

    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(frames)} frames")
    print(f"Output: {output}")

    codec = "mp4" if output.suffix == ".mp4" else "gif"

    if args.method == "ffmpeg":
        success = assemble_ffmpeg(frame_dir, output, args.fps, codec, args.quality)
    else:
        success = assemble_imageio(frame_dir, output, args.fps, args.quality)

    if success:
        print(f"Animation saved to: {output}")

        if args.metadata_out:
            metadata = {
                "animation_file": str(output),
                "frame_count": len(frames),
                "fps": args.fps,
                "format": codec,
                "frame_directory": str(frame_dir),
                "assembly_timestamp": datetime.now().isoformat(),
            }
            with open(args.metadata_out, 'w') as f:
                json.dump(metadata, f, indent=2)
            print(f"Metadata saved to: {args.metadata_out}")

        return 0
    else:
        print("Assembly failed", file=sys.stderr)
        return 1


if __name__ == "__main__":
    exit(main())
