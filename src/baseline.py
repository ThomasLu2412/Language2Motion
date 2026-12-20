"""Reproduce the local SONIC reference playback and planner startup."""

import argparse
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from trajectory import G1_SCENE, load_reference, render


SAMPLE_NAME = "walking_quip_360_R_002__A428"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "baseline"


def replay(deploy_root: Path) -> None:
    sample = deploy_root / "reference" / "example" / SAMPLE_NAME
    scene = deploy_root / G1_SCENE
    video = OUTPUT_DIR / "reference.mp4"
    motion = load_reference(sample, scene)
    render(motion, scene, video)

    import mujoco

    print(f"MuJoCo: {mujoco.__version__} ({os.environ['MUJOCO_GL']})")
    print(f"Sample: {sample}")
    print(f"Scene: {scene}")
    print(f"Frames: {len(motion.qpos)} at {motion.fps:g} Hz ({motion.duration:.2f} s video)")
    print("Verified all 29 joint columns by name and unit root quaternions (wxyz).")
    print(f"Output: {video}")


def plan(deploy_root: Path) -> None:
    import onnxruntime as ort

    from gear_sonic.utils.teleop.kinematic_planner import (
        OnnxKinematicPlanner,
        PLANNER_SOURCE_HZ,
        SONIC_CONTROL_HZ,
    )
    from gear_sonic.utils.teleop.targets import LocomotionCommand

    model_path = deploy_root / "planner" / "target_vel" / "V2" / "planner_sonic.onnx"

    # Deployment startup height and default_angles from the local C++ headers.
    # Its startup fills four identical poses and runs IDLE with seed 1234.
    pose = np.array(
        [
            0, 0, 0.788740, 1, 0, 0, 0,  # Root position and quaternion (wxyz)
            -0.312, 0, 0, 0.669, -0.363, 0,  # Left leg
            -0.312, 0, 0, 0.669, -0.363, 0,  # Right leg
            0, 0, 0,  # Waist
            0.2, 0.2, 0, 0.6, 0, 0, 0,  # Left arm
            0.2, -0.2, 0, 0.6, 0, 0, 0,  # Right arm
        ],
        dtype=np.float32,
    )
    context = np.tile(pose, (1, 4, 1))
    print(f"ONNX Runtime: {ort.__version__}", flush=True)
    print(f"Model: {model_path}", flush=True)
    started = perf_counter()
    planner = OnnxKinematicPlanner(model_path, providers=["CPUExecutionProvider"])
    print(f"Providers: {planner.active_providers}", flush=True)
    print(f"Session load: {perf_counter() - started:.3f} s", flush=True)
    for label, tensors in (
        ("Input", planner.session.get_inputs()),
        ("Output", planner.session.get_outputs()),
    ):
        for tensor in tensors:
            print(f"{label} {tensor.name}: {tensor.shape}, {tensor.type}")

    command = LocomotionCommand()
    prediction = planner.infer(context, command, random_seed=1234)
    qpos = prediction.qpos_30hz
    np.testing.assert_allclose(np.linalg.norm(qpos[:, 3:7], axis=1), 1.0, atol=1e-4)

    trajectory = OUTPUT_DIR / "planner_idle.npz"
    np.savez_compressed(
        trajectory,
        context_qpos=context,
        qpos_30hz=qpos,
        qpos_50hz=prediction.qpos_50hz,
    )
    print(f"Valid output: {qpos.shape} at {PLANNER_SOURCE_HZ:g} Hz")
    print(f"Resampled output: {prediction.qpos_50hz.shape} at {SONIC_CONTROL_HZ:g} Hz")
    print(f"Inference: {planner.inference_seconds:.3f} s")
    print(f"Output: {trajectory}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("replay", "planner"))
    parser.add_argument("--sonic-root", type=Path, required=True)
    args = parser.parse_args()

    sonic_root = args.sonic_root.resolve()
    deploy_root = sonic_root / "gear_sonic_deploy"
    sys.path.insert(0, str(sonic_root))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.task == "replay":
        replay(deploy_root)
    else:
        plan(deploy_root)


if __name__ == "__main__":
    main()
