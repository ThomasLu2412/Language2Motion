"""Run fixed, manually specified G1 edits using the installed Kimodo model."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np

from kimodo_worker import Generator
from motion_ops import anchor_frames, replace_frames
from trajectory import G1Trajectory, G1_SCENE, REFERENCE_FPS, _load_model
from webapp import DEFAULT_SONIC


PROJECT = Path(__file__).resolve().parents[1]
BASE = PROJECT / "outputs/motion-quality"
MOTIONS = {
    "walk-turn": "walking_quip_360_R_002__A428",
    "squat": "squat_001__A359",
    "gestures": "macarena_001__A545",
    "lunge": "forward_lunge_R_001__A359_M",
    "kick": "neutral_kick_R_001__A543",
    "one-leg-jump": "tired_one_leg_jumping_R_001__A359",
}
TASKS = (
    (
        "walk-hands",
        "walk-turn",
        2.0,
        5.0,
        "both_hands_up",
        "a person walks forward with both hands raised above their head",
    ),
    (
        "walk-turn",
        "walk-turn",
        4.0,
        8.0,
        "right_turn",
        "a person walks, turns to the right, and continues walking",
    ),
    (
        "squat-shallow",
        "squat",
        1.0,
        4.0,
        "squat",
        "a person slowly performs one shallow squat and stands back up",
    ),
    (
        "squat-bow",
        "squat",
        4.3,
        7.7,
        "bow",
        "a person stands, bends the torso forward in a small bow, and returns upright",
    ),
    (
        "gesture-wave",
        "gestures",
        5.0,
        8.2,
        "right_wave",
        "a person stands upright and waves with the right hand at shoulder height",
    ),
    (
        "gesture-sequence",
        "gestures",
        17.0,
        21.0,
        "raise_then_lower",
        "a person raises both hands overhead, briefly holds them there, then lowers both arms",
    ),
    (
        "lunge-pause",
        "lunge",
        1.1,
        3.8,
        "pause",
        "a person takes a small forward step, pauses briefly, then stands upright",
    ),
    (
        "lunge-steps",
        "lunge",
        4.0,
        7.0,
        "short_steps",
        "a person takes two small forward steps with the knees slightly bent",
    ),
    (
        "kick-hands",
        "kick",
        0.4,
        2.0,
        "right_raise",
        "a person briefly raises the right hand above their head, and then lowers it",
    ),
    (
        "kick-crouch",
        "kick",
        1.35,
        2.65,
        "squat",
        "a person crouches slightly and quickly stands back up",
    ),
    (
        "jump-pause",
        "one-leg-jump",
        2.0,
        5.0,
        "pause",
        "a person makes a short hop on one leg, lands, and pauses",
    ),
    (
        "jump-turn-wave",
        "one-leg-jump",
        5.1,
        8.8,
        "left_turn_then_wave",
        "a person turns to the left, then waves the right hand at shoulder height",
    ),
)
SEEDS = (42, 73)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def source_motion(folder):
    """Mirror the upstream SONIC viewer CSV conversion without viewer dependencies."""
    files = ["joint_pos.csv", "body_pos.csv", "body_quat.csv"]
    joints, root, quat = (
        np.loadtxt(folder / name, delimiter=",", skiprows=1, ndmin=2) for name in files
    )
    order = [
        0,
        3,
        6,
        9,
        13,
        17,
        1,
        4,
        7,
        10,
        14,
        18,
        2,
        5,
        8,
        11,
        15,
        19,
        21,
        23,
        25,
        27,
        12,
        16,
        20,
        22,
        24,
        26,
        28,
    ]
    return G1Trajectory(
        np.column_stack((root[:, :3], quat[:, :4], joints[:, order])), REFERENCE_FPS
    )


def prepare(output, deploy):
    output.mkdir(parents=True, exist_ok=True)
    model = _load_model(deploy / G1_SCENE)
    joint_names = [model.joint(i).name for i in range(1, model.njnt)]
    motions = {}
    for key, name in MOTIONS.items():
        directory = deploy / "reference/example" / name
        motion = source_motion(directory)
        path = output / "sources" / f"{key}.npz"
        if path.exists():
            raise FileExistsError(path)
        motion.save(path)
        motions[key] = {
            "directory": str(directory),
            "file": str(path.resolve()),
            "sha256": sha(path),
            "files": {
                name: sha(directory / name)
                for name in ("joint_pos.csv", "body_pos.csv", "body_quat.csv")
            },
            "frames": len(motion.qpos),
            "fps": motion.fps,
            "seconds": motion.duration,
            "root_frame": "SONIC world coordinates, Z up; xyz meters then quaternion wxyz",
            "hinge_names": joint_names,
            "hinge_unit": "rad",
        }
    historic = PROJECT / "outputs/hierarchical-nlp/walking_quip_360_R_002__A428.npz"
    assert np.array_equal(
        G1Trajectory.load(historic).qpos, G1Trajectory.load(Path(motions["walk-turn"]["file"])).qpos
    )
    tasks = []
    for name, source, start, stop, kind, prompt in TASKS:
        motion = G1Trajectory.load(Path(motions[source]["file"]))
        left, right = anchor_frames(motion, start, stop)
        assert 0.5 <= (right - left) / motion.fps <= 10
        tasks.append(
            {
                "id": name,
                "source": source,
                "request_s": [start, stop],
                "frames": [left, right],
                "target": kind,
                "prompt": prompt,
            }
        )
    write_json(
        output / "plan.json",
        {
            "sources": motions,
            "tasks": tasks,
            "seeds": SEEDS,
            "scene": str((deploy / G1_SCENE).resolve()),
            "generation": {
                "model": "Kimodo-G1-RP-v1",
                "steps": 60,
                "samples": 1,
                "cfg_type": "separated",
                "cfg_weight": [2, 2],
                "post_processing": False,
                "heading": 0,
                "constraints": "full body at inclusive first and last interval frames",
            },
        },
    )


def run(output, plan_path, device, seeds):
    output.mkdir(parents=True)
    os.environ["kimodo_EMBED_CACHE_DIR"] = str(output / "embedding-cache")
    plan = json.loads(plan_path.read_text())
    import torch

    alloc_before = torch.cuda.mem_get_info(device) if device.startswith("cuda") else None
    started = perf_counter()
    try:
        model = Generator(
            Path(plan["scene"]).with_name("g1_29dof_old.xml"), plan["generation"]["steps"], device
        )
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
    except Exception as exc:
        write_json(output / "load.json", {"error": repr(exc), "seconds": perf_counter() - started})
        raise
    write_json(
        output / "load.json",
        {
            "seconds": perf_counter() - started,
            "device": device,
            "torch": torch.__version__,
            "text_encoder_device": os.environ.get("TEXT_ENCODER_DEVICE"),
            "available_total_bytes_before": alloc_before,
            "cuda_allocated_after_load": (
                torch.cuda.memory_allocated(device) if device.startswith("cuda") else None
            ),
            "plan_sha256": sha(plan_path),
        },
    )
    all_rows = []
    for seed in seeds:
        for task in plan["tasks"]:
            motion = G1Trajectory.load(Path(plan["sources"][task["source"]]["file"]))
            left, right = task["frames"]
            source = motion.qpos[left : right + 1]
            target = output / task["id"] / str(seed)
            target.mkdir(parents=True)
            arrays = {"source_qpos": source}
            started = perf_counter()
            row = {**task, "seed": seed, "fps": motion.fps, "trace_count": len(all_rows)}
            try:
                answer = model(source, motion.fps, task["prompt"], seed=seed, capture=arrays)
                fused = np.asarray(answer["qpos"])
                if not np.array_equal(fused[[0, -1]], source[[0, -1]]):
                    raise ValueError("Fused segment must exactly match source anchors.")
                for field in ("world_unfused_qpos", "world_fused_qpos"):
                    G1Trajectory(arrays[field], motion.fps)
                np.savez_compressed(target / "stages.npz", **arrays)
                replace_frames(motion, left, right, fused).save(target / "final.npz")
                row.update(status="completed", stats=answer["stats"])
            except Exception as exc:
                traceback.print_exc()
                row.update(
                    status="failed",
                    failed_stage=getattr(model, "stage", "unknown"),
                    error=repr(exc),
                )
                if len(arrays) > 1:
                    np.savez_compressed(target / "partial.npz", **arrays)
            row["wall_seconds"] = perf_counter() - started
            write_json(target / "run.json", row)
            all_rows.append(row)
            print(task["id"], seed, row["status"], round(row["wall_seconds"], 2), flush=True)
    write_json(
        output / "runs.json",
        {"results": all_rows, "counts": dict(Counter(x["status"] for x in all_rows))},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BASE)
    parser.add_argument("--deploy", type=Path, default=DEFAULT_SONIC / "gear_sonic_deploy")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--device", default="cuda:4")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    if args.run_dir:
        run(args.run_dir.resolve(), args.output / "plan.json", args.device, args.seeds)
    else:
        prepare(args.output, args.deploy)


if __name__ == "__main__":
    main()
