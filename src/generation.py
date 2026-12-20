"""Replace a bounded G1 interval using the local Kimodo worker."""

import argparse
import json
import os
from pathlib import Path
import re
import selectors
import subprocess
import sys
from threading import Lock

import numpy as np

from motion_ops import anchor_frames, replace_frames
from nlp import NUMBER, SECONDS
from trajectory import G1_SCENE, G1Trajectory, load_reference


PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.environ.get("L2M_WORKSPACE", PROJECT / "data/runtime"))
DEFAULT_KIMODO = Path(os.environ.get("KIMODO_ROOT", WORKSPACE / "Projects/Kimodo"))
DEMO_START = 2.0
DEMO_END = 5.0
DEMO_PROMPT = "a person walks forward with both hands raised above their head"
DEMO_INSTRUCTION = f"Replace the motion from {DEMO_START:g} to {DEMO_END:g} seconds with {DEMO_PROMPT}"
REPLACE_REQUEST = re.compile(
    rf"^replace (?:the )?(?:motion |segment )?(?:from |between )?"
    rf"(?P<start>{NUMBER})\s*(?:{SECONDS}\s*)?(?:to|and|[-–—])\s*"
    rf"(?P<end>{NUMBER})\s*{SECONDS}\s+with\s+(?P<prompt>.+)$", re.IGNORECASE,
)


def replacement_request(text: str) -> tuple[float, float, str] | None:
    normalized = " ".join(text.strip().rstrip(".").split())
    match = REPLACE_REQUEST.fullmatch(normalized)
    if match:
        return float(match["start"]), float(match["end"]), match["prompt"]
    if re.match(r"^replace\b", normalized, re.IGNORECASE):
        raise ValueError("What are the start time, end time, and replacement motion?")
    return None


class KimodoClient:
    def __init__(self, root: Path, scene: Path, device: str = "cuda:0", steps: int = 60):
        self.runner = Path(os.environ.get("L2M_KIMODO_RUNNER", root / "local_setup/run.sh"))
        self.command = [
            str(self.runner), "python", "-B", str(Path(__file__).with_name("kimodo_worker.py")),
            "--sonic-xml", str(scene.parent / "g1_29dof_old.xml"), "--device", device, "--steps", str(steps),
        ]
        self.lock = Lock()
        self.process = None

    def close(self) -> None:
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process.stdin.close()
            self.process.stdout.close()
            self.process = None

    def _request(self, payload: dict) -> dict:
        with self.lock:
            try:
                if self.process is None or self.process.poll() is not None:
                    self.close()
                    self.process = subprocess.Popen(
                        self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                    )
                self.process.stdin.write(json.dumps(payload) + "\n")
                self.process.stdin.flush()
                with selectors.DefaultSelector() as selector:
                    selector.register(self.process.stdout, selectors.EVENT_READ)
                    if not selector.select(timeout=600):
                        raise TimeoutError("The Kimodo generation request timed out.")
                    reply = json.loads(self.process.stdout.readline())
            except (OSError, ValueError, TimeoutError) as error:
                self.close()
                raise ValueError(f"Kimodo worker did not return a motion: {error}") from error
            if "error" in reply:
                raise ValueError(f"Kimodo could not generate the interval: {reply['error']}")
        return reply

    def prewarm(self) -> dict:
        """Load the existing model in the persistent worker without generating a track."""
        return self._request({"command": "load"})

    def replace(self, motion: G1Trajectory, start: float, end: float, prompt: str, *, stable=False,
                boundary_mode="both", seed=42) -> tuple[G1Trajectory, dict]:
        from boundary import resolve_boundary

        boundary = resolve_boundary(motion, start, end, boundary_mode, stable=stable)
        left, right = boundary.left, boundary.right
        source = motion.qpos[left:right + 1]
        if (right - left) / motion.fps < 0.5 or (right - left) / motion.fps > 10:
            raise ValueError("Kimodo replacement needs an interval between 0.5 and 10 seconds.")
        reply = self._request({
            "qpos": source.tolist(), "fps": motion.fps, "prompt": prompt, "seed": seed,
            "preserve_start": boundary.preserve_start, "preserve_end": boundary.preserve_end,
        })
        edited = np.asarray(reply["qpos"])
        fixed = [index for index, preserve in
                 [(0, boundary.preserve_start), (-1, boundary.preserve_end)] if preserve]
        if edited.shape != source.shape or not np.array_equal(edited[fixed], source[fixed]):
            raise ValueError("The generated interval did not match the source anchor poses.")
        metrics = {
            **reply["stats"],
            "source_frames": [left, right],
            "source_seconds": [left / motion.fps, right / motion.fps],
            "endpoint_error": float(np.max(np.abs(edited[fixed] - source[fixed]), initial=0)),
            "boundary": boundary.plan_fields(motion.fps),
            "seed": seed,
            "seam_root_velocity_delta_m_s": (
                np.linalg.norm(np.diff(edited, axis=0)[[0, -1], :3]
                               - np.diff(source, axis=0)[[0, -1], :3], axis=1)
                * motion.fps
            ).tolist(),
        }
        return replace_frames(motion, left, right, edited), metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--sonic-root", type=Path, required=True)
    parser.add_argument("--kimodo-root", type=Path, default=DEFAULT_KIMODO)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=float, default=DEMO_START)
    parser.add_argument("--end", type=float, default=DEMO_END)
    parser.add_argument("--prompt", default=DEMO_PROMPT)
    args = parser.parse_args()
    sys.path.insert(0, str(args.sonic_root.resolve()))
    scene = args.sonic_root.resolve() / "gear_sonic_deploy" / G1_SCENE
    motion = load_reference(args.source, scene) if args.source.is_dir() else G1Trajectory.load(args.source)
    generator = KimodoClient(args.kimodo_root.resolve(), scene)
    try:
        result, stats = generator.replace(motion, args.start, args.end, args.prompt)
    finally:
        generator.close()
    result.save(args.output)
    report = {"instruction": args.prompt, "source": str(args.source.resolve()), **stats}
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
