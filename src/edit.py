"""Crop a G1 reference or replay a saved crop in MuJoCo."""

import argparse
from pathlib import Path
import sys

from trajectory import G1_SCENE, G1Trajectory, load_reference, render


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sonic-root", type=Path, required=True)
    commands = parser.add_subparsers(dest="task", required=True)

    crop = commands.add_parser("crop", help="Export a source interval as a G1 NPZ.")
    crop.add_argument("source", type=Path, help="SONIC CSV directory or G1 NPZ.")
    crop.add_argument("output", type=Path, help="Output .npz file.")
    crop.add_argument("--start", type=float, required=True, help="First included time in seconds.")
    crop.add_argument("--end", type=float, required=True, help="Exclusive end time in seconds.")

    replay = commands.add_parser("replay", help="Render a saved G1 NPZ as MP4.")
    replay.add_argument("source", type=Path, help="Input .npz file.")
    replay.add_argument("output", type=Path, help="Output .mp4 file.")

    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if source == output:
        parser.error("The output must differ from the input.")

    sonic_root = args.sonic_root.resolve()
    scene = sonic_root / "gear_sonic_deploy" / G1_SCENE
    sys.path.insert(0, str(sonic_root))

    try:
        if args.task == "crop":
            if output.suffix.lower() != ".npz":
                raise ValueError("The crop output must end in .npz.")
            motion = load_reference(source, scene) if source.is_dir() else G1Trajectory.load(source)
            result = motion.crop(args.start, args.end)
            result.save(output)
            print(f"Source interval: [{args.start:g}, {args.end:g}) seconds")
        else:
            if output.suffix.lower() != ".mp4":
                raise ValueError("The replay output must end in .mp4.")
            result = G1Trajectory.load(source)
            render(result, scene, output)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Source: {source}")
    print(f"Frames: {len(result.qpos)} at {result.fps:g} Hz ({result.duration:g} seconds)")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
