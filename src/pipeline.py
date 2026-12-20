"""Edit and replay a G1 trajectory from an English instruction."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from nlp import interpret
from trajectory import G1_SCENE, G1Trajectory, load_reference, render


def edit_and_replay(
    source: Path,
    instruction: str,
    context: dict,
    scene: Path,
    output_dir: Path,
) -> dict:
    motion = load_reference(source, scene) if source.is_dir() else G1Trajectory.load(source)
    version = context.get("current_version", source.name)
    versions = context.get("versions", {})
    source_context = {**versions.get(version, {}), "duration_s": motion.duration}
    context = {
        **context,
        "current_version": version,
        "versions": {**versions, version: source_context},
    }

    result = interpret(instruction, context)
    plan = result["plan"]
    if plan is None:
        return {**result, "execution": {"status": "skipped"}}

    if plan["source_version"] != version:
        return {**result, "execution": {
            "status": "unsupported",
            "message": f"Supply the trajectory for version '{plan['source_version']}' as the input.",
        }}

    steps = plan["steps"]
    if len(steps) != 1 or steps[0]["operation"] != "crop" or plan["preserve"]:
        return {**result, "execution": {
            "status": "unsupported",
            "message": "This pipeline executes a single crop of the supplied trajectory.",
        }}

    interval = steps[0]["scope"]
    try:
        cropped = motion.crop(interval["start_s"], interval["end_s"])
    except ValueError as error:
        return {**result, "execution": {"status": "invalid_edit", "message": str(error)}}

    if output_dir.exists():
        raise FileExistsError(f"{output_dir} already exists. Choose a new output directory.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        staged = Path(temporary) / "result"
        staged.mkdir()
        trajectory_path = staged / "trajectory.npz"
        cropped.save(trajectory_path)
        render(G1Trajectory.load(trajectory_path), scene, staged / "preview.mp4")
        staged.rename(output_dir)

    return {**result, "execution": {
        "status": "completed",
        "source": str(source),
        "frames": len(cropped.qpos),
        "fps": cropped.fps,
        "duration_s": cropped.duration,
        "trajectory": str(output_dir / "trajectory.npz"),
        "preview": str(output_dir / "preview.mp4"),
    }}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="SONIC reference CSV directory or G1 NPZ.")
    parser.add_argument("instruction", help="English edit instruction.")
    parser.add_argument("--sonic-root", type=Path, required=True)
    parser.add_argument("--context", type=Path, help="Optional NLP context JSON for this source.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for NPZ and MP4.")
    args = parser.parse_args()

    sonic_root = args.sonic_root.resolve()
    sys.path.insert(0, str(sonic_root))
    scene = sonic_root / "gear_sonic_deploy" / G1_SCENE
    try:
        context = json.loads(args.context.read_text(encoding="utf-8")) if args.context else {}
        if not isinstance(context, dict):
            raise ValueError("Expected a JSON object for the context.")
        result = edit_and_replay(
            args.source.resolve(), args.instruction, context, scene, args.output_dir.resolve()
        )
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, TypeError, AttributeError) as error:
        parser.error(str(error))

    return 0 if result["execution"]["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
