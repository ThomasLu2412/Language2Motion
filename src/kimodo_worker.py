"""Run NVIDIA's G1 Kimodo model in its installed Python environment."""

import argparse
from contextlib import redirect_stdout
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from motion_ops import blend_boundaries, sample_poses


class Generator:
    def __init__(self, sonic_xml: Path, steps: int, device: str):
        import torch
        from kimodo import load_model
        from kimodo.exports.mujoco import MujocoQposConverter

        self.model = load_model("Kimodo-G1-RP-v1", device=device)
        self.converter = MujocoQposConverter(self.model.skeleton)
        self.torch = torch
        self.steps = steps
        self.device = device

        def joint_names(path):
            world = ET.parse(path).getroot().find("worldbody")
            return [j.attrib["name"] for j in world.iter("joint") if j.get("type") != "free"]

        if joint_names(sonic_xml) != joint_names(self.converter.xml_path):
            raise ValueError("The installed Kimodo and SONIC G1 joint orders differ.")

    def __call__(self, source: np.ndarray, fps: float, prompt: str, *, seed: int = 42, capture: dict | None = None,
                 preserve_start: bool = True, preserve_end: bool = True) -> dict:
        from kimodo.constraints import FullBodyConstraintSet
        from kimodo.tools import seed_everything

        started = perf_counter()
        self.stage = "constraint_conversion"
        if capture is not None and str(self.device).startswith("cuda"):
            self.torch.cuda.reset_peak_memory_stats(self.device)
        fps_model = float(self.model.fps)
        frame_count = max(2, math.floor((len(source) - 1) / fps * fps_model + 0.5) + 1)

        # Kimodo uses a canonical ground origin and an initially forward heading.
        # Rotate the entire interval into this frame, and invert it on export.
        root = Rotation.from_quat(source[:, [4, 5, 6, 3]])
        # Anchor the canonical origin to the retained side for a prefix edit.
        origin_index = -1 if preserve_end and not preserve_start else 0
        forward = root[origin_index].apply([1, 0, 0])
        yaw = math.atan2(forward[1], forward[0])
        to_world = Rotation.from_rotvec([0, 0, yaw])
        origin = source[origin_index, :3].copy()
        origin[2] = 0
        canonical = source.copy()
        canonical[:, :3] = to_world.inv().apply(canonical[:, :3] - origin)
        canonical[:, 3:7] = (to_world.inv() * root).as_quat()[:, [3, 0, 1, 2]]

        # The official converter smooths the root over a clip and expects
        # more than two frames. Extract the anchors after that conversion.
        source_indices = [index for index, keep in ((0, preserve_start), (-1, preserve_end)) if keep]
        constraint_ids = [0 if index == 0 else frame_count - 1 for index in source_indices]
        constraints = []
        source_motion = None
        joint_roundtrip = position_roundtrip = rotation_roundtrip = None
        with self.torch.inference_mode():
            if source_indices:
                clip_tensor = self.torch.as_tensor(canonical, dtype=self.torch.float32, device=self.device)
                source_motion = self.converter.qpos_to_motion_dict(clip_tensor, fps)
                check = self.converter.dict_to_qpos(source_motion, self.device).reshape(-1, 36)[source_indices]
                anchors = canonical[source_indices]
                # Export projects rotations to MuJoCo hinge axes and limits.
                joint_roundtrip = float(np.max(np.abs(check[:, 7:] - anchors[:, 7:])))
                position_roundtrip = float(np.max(np.linalg.norm(check[:, :3] - anchors[:, :3], axis=1)))
                rotation_roundtrip = float(np.max((
                    Rotation.from_quat(check[:, [4, 5, 6, 3]]).inv()
                    * Rotation.from_quat(anchors[:, [4, 5, 6, 3]])
                ).magnitude()))

                constraints.append(FullBodyConstraintSet(
                    self.model.skeleton,
                    self.torch.tensor(constraint_ids, device=self.device),
                    source_motion["posed_joints"][source_indices],
                    source_motion["global_rot_mats"][source_indices],
                ))
            seed_everything(seed)
            self.stage = "generation"
            denoise_started = perf_counter()
            output = self.model(
                prompt, frame_count, self.steps, num_samples=1,
                constraint_lst=constraints, cfg_type="separated", cfg_weight=[2.0, 2.0],
                first_heading_angle=0.0, post_processing=False,
                progress_bar=lambda iterable, **_: iterable,
            )
            self.stage = "output_conversion"
            if capture is not None and str(self.device).startswith("cuda"):
                self.torch.cuda.synchronize(self.device)
            inference_s = perf_counter() - denoise_started
            qpos = self.converter.dict_to_qpos(output, self.device).reshape(frame_count, 36)

        qpos = qpos.astype(np.float64)
        if capture is not None:
            capture["canonical_qpos"] = qpos.copy()
            capture["canonical_to_world_yaw_rad"] = np.asarray(yaw)
            capture["canonical_to_world_origin_m"] = origin
            capture["constraint_frame_ids"] = np.array(constraint_ids, dtype=int)
            for name in ("posed_joints", "global_rot_mats"):
                if source_motion is not None:
                    capture[f"constraint_{name}"] = source_motion[name][source_indices].cpu().numpy()
            for name, value in output.items():
                if self.torch.is_tensor(value):
                    capture[f"model_{name}"] = value.detach().to("cpu").float().numpy()
        if not constraints:
            # Keep the free clip near the selected source start, without moving its height or poses.
            qpos[:, :2] -= qpos[0, :2].copy()
        qpos[:, :3] = to_world.apply(qpos[:, :3]) + origin
        qpos[:, 3:7] = (
            to_world * Rotation.from_quat(qpos[:, [4, 5, 6, 3]])
        ).as_quat()[:, [3, 0, 1, 2]]
        raw = sample_poses(qpos, np.linspace(0, frame_count - 1, len(source)))
        self.stage = "boundary_blend"
        result = blend_boundaries(source, raw, fps, preserve_start=preserve_start, preserve_end=preserve_end)
        if not np.isfinite(result).all():
            raise ValueError("Kimodo returned non-finite motion.")
        stats = {
            "model_fps": fps_model,
            "constraint_frame_ids": constraint_ids,
            "model_frames": frame_count,
            "steps": self.steps,
            "anchor_joint_roundtrip_error_rad": joint_roundtrip,
            "anchor_position_roundtrip_error_m": position_roundtrip,
            "anchor_orientation_roundtrip_error_rad": rotation_roundtrip,
            "raw_root_error_m": np.linalg.norm(raw[[0, -1], :3] - source[[0, -1], :3], axis=1).tolist(),
            "joint_change_rms_rad": float(np.sqrt(np.mean((result[:, 7:] - source[:, 7:]) ** 2))),
            "generation_ms": round((perf_counter() - started) * 1000),
        }
        if capture is not None:
            capture["world_model_fps_qpos"] = qpos
            capture["world_unfused_qpos"] = raw
            capture["world_fused_qpos"] = result
            stats.update(seed=seed, model_call_seconds=inference_s)
            if str(self.device).startswith("cuda"):
                stats["cuda_peak_allocated_bytes"] = self.torch.cuda.max_memory_allocated(self.device)
                stats["cuda_peak_reserved_bytes"] = self.torch.cuda.max_memory_reserved(self.device)
        self.stage = "complete"
        return {"qpos": result.tolist(), "stats": stats}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sonic-xml", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=60)
    args = parser.parse_args()
    os.environ["kimodo_EMBED_CACHE_DIR"] = os.environ.get(
        "L2M_KIMODO_EMBED_CACHE", str(Path(__file__).resolve().parents[1] / "data/runtime/cache/kimodo")
    )
    model = None
    for line in sys.stdin:
        try:
            with redirect_stdout(sys.stderr):
                data = json.loads(line)
                load_started = perf_counter()
                if model is None:
                    model = Generator(args.sonic_xml, args.steps, args.device)
                if data.get("command") == "load":
                    if args.device.startswith("cuda"):
                        model.torch.cuda.synchronize(args.device)
                    reply = {"status": "loaded", "load_seconds": perf_counter() - load_started}
                else:
                    reply = model(
                        np.array(data["qpos"]), data["fps"], data["prompt"], seed=data.get("seed", 42),
                        preserve_start=data.get("preserve_start", True), preserve_end=data.get("preserve_end", True),
                    )
            print(json.dumps(reply, allow_nan=False), flush=True)
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            print(json.dumps({"error": str(error)}), flush=True)


if __name__ == "__main__":
    main()
