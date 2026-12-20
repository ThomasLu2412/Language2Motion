"""Offline kinematic quality at fixed G1 poses, including paired splice analysis."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from motion_ops import anchor_frames, replace_frames
from motion_quality_run import BASE, sha, write_json
from trajectory import G1Trajectory, _load_model
from webapp import Workspace

CONTACT_HEIGHT = 0.035
CONTACT_VERTICAL_SPEED = 0.20
CONTACT_SENSITIVITY_HEIGHTS = (0.02, CONTACT_HEIGHT, 0.05)
CONTACT_PENETRATION_EPS = 0.002
SELF_COLLISION_EPS = 0.001
LIMIT_EPS = 1e-5


def stats(x):
    values = np.asarray(x, dtype=float)
    if not values.size:
        return None
    return {
        k: float(v)
        for k, v in (
            ("mean", values.mean()),
            ("rms", np.sqrt(np.mean(values**2))),
            ("p95", np.percentile(values, 95)),
            ("max", values.max()),
        )
    }


def norm(x):
    return np.linalg.norm(x, axis=-1)


def rotation(qpos):
    return Rotation.from_quat(qpos[:, [4, 5, 6, 3]])


def differences(a, b):
    assert a.shape == b.shape
    return {
        "exact": bool(np.array_equal(a, b)),
        "qpos_allclose_atol_1e-9": bool(np.allclose(a, b, atol=1e-9, rtol=0)),
        "root_translation_m": stats(norm(a[:, :3] - b[:, :3])),
        "root_rotation_rad": (
            stats((rotation(a) * rotation(b).inv()).magnitude()) if len(a) else None
        ),
        "joints_abs_rad": stats(np.abs(a[:, 7:] - b[:, 7:])),
    }


def velocities(q, fps):
    root = rotation(q)
    return {
        "root_linear": np.diff(q[:, :3], axis=0) * fps,
        "root_angular": (root[1:] * root[:-1].inv()).as_rotvec() * fps,
        "joint": np.diff(q[:, 7:], axis=0) * fps,
    }


def norms(name, values):
    return np.sqrt(np.mean(values**2, axis=-1)) if name == "joint" else norm(values)


def kinematics(q, fps):
    v = velocities(q, fps)
    return {
        name: {
            "speed": stats(norms(name, x)),
            "acceleration": stats(norms(name, np.diff(x, axis=0) * fps)),
            "max_abs_speed_component": float(np.abs(x).max()) if x.size else None,
            "max_abs_accel_component": (
                float(np.abs(np.diff(x, axis=0) * fps).max()) if len(x) > 1 else None
            ),
        }
        for name, x in v.items()
    }


def seam(q, frame, fps, side):
    """Evaluate velocities into/out of an anchor plus acceleration within two frames."""
    a = max(0, frame - 3)
    b = min(len(q), frame + 4)
    local = q[a:b]
    rel = frame - a
    if not 0 < rel < len(local) - 1:
        return None
    before, after = rel - 1, rel
    external = before if side == "left" else after
    v = velocities(local, fps)
    return {
        "external_step_root_m": float(norm(local[external + 1, :3] - local[external, :3])),
        "external_step_rotation_rad": float(
            (rotation(local)[external + 1] * rotation(local)[external].inv()).magnitude()
        ),
        **{
            name: {
                "dv": float(norms(name, x[after] - x[before])),
                "accel_window_max": float(norms(name, np.diff(x, axis=0) * fps).max()),
                "external_speed": float(norms(name, x[external])),
            }
            for name, x in v.items()
        },
    }


class ForwardKinematics:
    def __init__(self, scene):
        self.model = _load_model(scene)
        import mujoco

        self.mj = mujoco
        self.data = mujoco.MjData(self.model)
        self.floor = self.model.geom("floor").id
        if self.model.geom_type[self.floor] != mujoco.mjtGeom.mjGEOM_PLANE or not np.allclose(
            self.model.geom_quat[self.floor], [1, 0, 0, 0]
        ):
            raise ValueError("Metrics require a horizontal floor plane.")
        self.ground = float(self.model.geom_pos[self.floor, 2])
        self.feet = [self.model.body(label + "_ankle_roll_link").id for label in ("left", "right")]
        self.foot_geoms = [
            np.where(
                (self.model.geom_bodyid == body)
                & (self.model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
                & (self.model.geom_contype > 0)
            )[0]
            for body in self.feet
        ]
        if not all(len(f) == 4 for f in self.foot_geoms):
            raise ValueError("Expected four collision spheres per foot in the SONIC scene.")
        self.hand = [self.model.body(label + "_wrist_yaw_link").id for label in ("left", "right")]
        self.shoulder = [
            self.model.body(label + "_shoulder_pitch_link").id for label in ("left", "right")
        ]
        self.knees = [
            int(self.model.joint(label + "_knee_joint").qposadr[0]) for label in ("left", "right")
        ]
        self.torso = self.model.body("torso_link").id
        self.joints = [i for i in range(self.model.njnt) if self.model.jnt_limited[i]]
        self.joint_addresses = self.model.jnt_qposadr[self.joints]
        self.bounds = self.model.jnt_range[self.joints]
        self.body_parents = self.model.body_parentid

    def measure(self, q, fps):
        soles = []
        ankles = []
        wrists = []
        torso_angles = []
        collision_frames = []
        collision_pairs = Counter()
        for frame, pose in enumerate(q):
            d, m = self.data, self.model
            d.qpos[:] = pose
            # Kinematics and collision detection without a dynamics integration step.
            self.mj.mj_kinematics(m, d)
            self.mj.mj_comPos(m, d)
            self.mj.mj_collision(m, d)
            soles.append(
                [
                    np.min(d.geom_xpos[ids, 2] - m.geom_size[ids, 0]) - self.ground
                    for ids in self.foot_geoms
                ]
            )
            ankles.append(d.xpos[self.feet].copy())
            wrists.append(d.xpos[self.hand, 2] - d.xpos[self.shoulder, 2])
            torso_angles.append(np.arccos(np.clip(d.xmat[self.torso].reshape(3, 3)[2, 2], -1, 1)))
            collision = False
            for point in d.contact[: d.ncon]:
                a, b = (int(m.geom_bodyid[g]) for g in (point.geom1, point.geom2))
                if (
                    0 not in (a, b)
                    and a != b
                    and self.body_parents[a] != b
                    and self.body_parents[b] != a
                    and point.dist < -SELF_COLLISION_EPS
                ):
                    collision_pairs[" vs ".join(sorted((m.body(a).name, m.body(b).name)))] += 1
                    collision = True
            if collision:
                collision_frames.append(frame)
        sole = np.asarray(soles)
        ankle = np.asarray(ankles)
        wrist = np.asarray(wrists)
        ankle_xy_speed = norm(np.diff(ankle[:, :, :2], axis=0)) * fps
        vertical_speed = np.abs(np.diff(sole, axis=0)) * fps
        slides = {}
        for height in CONTACT_SENSITIVITY_HEIGHTS:
            mask = np.all(np.abs(np.stack((sole[:-1], sole[1:]))) <= height, axis=0) & (
                vertical_speed <= CONTACT_VERTICAL_SPEED
            )
            slides[str(height)] = {
                "sample_count": int(mask.sum()),
                "ankle_xy_speed_m_s": stats(ankle_xy_speed[mask]),
                "ankle_xy_distance_m": float(ankle_xy_speed[mask].sum() / fps),
            }
        angles = q[:, self.joint_addresses]
        exceed = np.maximum(self.bounds[:, 0] - angles, angles - self.bounds[:, 1])
        over = exceed > LIMIT_EPS
        forward = rotation(q).apply([1, 0, 0])
        heading = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
        heading -= heading[0]
        return {
            "ground_z_m": self.ground,
            "ground_min_sole_height_m": float(sole.min()),
            "ground_foot_penetration_frames": int(
                np.any(sole < -CONTACT_PENETRATION_EPS, axis=1).sum()
            ),
            "ground_foot_max_penetration_m": max(0.0, float(-sole.min())),
            "contact_proxy": slides,
            "joint_limit_frames": int(np.any(over, axis=1).sum()),
            "joint_limit_samples": int(over.sum()),
            "joint_limit_max_excess_rad": max(0.0, float(exceed.max())),
            "self_collision_frames": len(collision_frames),
            "self_collision_contact_points_by_body_pair": collision_pairs,
            "motion_proxies": {
                "max_wrist_above_shoulder_m": wrist.max(axis=0).tolist(),
                "fraction_both_wrists_10cm_above_shoulders": float(
                    np.mean(np.all(wrist > 0.10, axis=1))
                ),
                "wrist_peak_frames": wrist.argmax(axis=0).tolist(),
                "heading_min_max_end_rad": [
                    float(heading.min()),
                    float(heading.max()),
                    float(heading[-1]),
                ],
                "pelvis_z_min_m": float(q[:, 2].min()),
                "knee_flexion_max_rad": q[:, self.knees].max(axis=0).tolist(),
                "torso_tilt_max_rad": float(max(torso_angles)),
                "root_path_m": float(norm(np.diff(q[:, :3], axis=0)).sum()),
            },
        }


def evaluate_generated(plan, run_dir, fk):
    result = []
    for task in plan["tasks"]:
        source = G1Trajectory.load(Path(plan["sources"][task["source"]]["file"]))
        left, right = task["frames"]
        reference = source.qpos[left : right + 1]
        baseline = fk.measure(reference, source.fps)
        for seed in plan["seeds"]:
            directory = run_dir / task["id"] / str(seed)
            if not (directory / "run.json").is_file():
                result.append({**task, "seed": seed, "status": "missing_run"})
                continue
            trace = json.loads((directory / "run.json").read_text())
            if trace["status"] != "completed":
                result.append(trace)
                continue
            with np.load(directory / "stages.npz", allow_pickle=False) as archive:
                raw = archive["world_unfused_qpos"]
                fused = archive["world_fused_qpos"]
                assert np.array_equal(archive["source_qpos"], reference)
            full = G1Trajectory.load(directory / "final.npz")
            assert np.array_equal(full.qpos[left : right + 1], fused)
            variants = [
                ("M0", reference, source.qpos, baseline),
                (
                    "M1",
                    raw,
                    replace_frames(source, left, right, raw).qpos,
                    fk.measure(raw, source.fps),
                ),
                ("M2", fused, full.qpos, fk.measure(fused, source.fps)),
            ]
            rows = {}
            for label, segment, joined, quality in variants:
                rows[label] = {
                    **quality,
                    "segment_frames": len(segment),
                    "segment_sample_duration_s": len(segment) / source.fps,
                    "endpoint_span_s": (len(segment) - 1) / source.fps,
                    "full_frames": len(joined),
                    "fps": source.fps,
                    "full_duration_s": len(joined) / source.fps,
                    "outside": differences(
                        np.concatenate((joined[:left], joined[right + 1 :])),
                        np.concatenate((source.qpos[:left], source.qpos[right + 1 :])),
                    ),
                    "anchors": differences(segment[[0, -1]], reference[[0, -1]]),
                    "inside": differences(segment, reference),
                    "kinematics": kinematics(segment, source.fps),
                    "seam": [
                        seam(joined, left, source.fps, "left"),
                        seam(joined, right, source.fps, "right"),
                    ],
                }
            result.append(
                {
                    **trace,
                    "final_sha256": sha(directory / "final.npz"),
                    "stages_sha256": sha(directory / "stages.npz"),
                    "stages": rows,
                    "fusion_change": differences(fused, raw),
                }
            )
    return result


def direct(plan, out):
    results = []
    out.mkdir()
    for i, (key, description) in enumerate(plan["sources"].items()):
        source = G1Trajectory.load(Path(description["file"]))
        length = source.duration
        cases = (
            ("prefix-crop", "crop", 0.0, 0.82, 1.0),
            ("mid-crop", "crop", length * 0.28, length * 0.64, 1.0),
            ("suffix-crop", "crop", length - 0.62, length, 1.0),
            ("whole-rate", "retime", 0.0, length, 1.2 if i % 2 else 0.8),
            ("mid-rate", "retime", length * 0.22, length * 0.56, 0.75 if i % 2 else 1.3),
            (
                "boundary-rate",
                "retime",
                length - 0.54,
                length - 1 / source.fps,
                1.25 if i % 2 else 0.8,
            ),
        )
        for name, op, start, stop, factor in cases:
            params = {"speed_factor": factor} if op == "retime" else {}
            request = {
                "operation": op,
                "scope": {"start_s": start, "end_s": stop},
                "parameters": params,
                "preserve_outside": False,
            }
            edited, _ = Workspace.execute_direct(source, request)
            if op == "crop":
                time = np.arange(len(source.qpos)) / source.fps
                indices = np.flatnonzero((time >= start) & (time < stop))
                mapping = {"first_stop": [int(indices[0]), int(indices[-1] + 1)]}
                preserved = differences(edited.qpos, source.qpos[indices])
                expected = len(indices)
            elif start == 0 and stop == length:
                mapping = {"global_clock_ratio": edited.fps / source.fps}
                preserved = differences(edited.qpos, source.qpos)
                expected = len(source.qpos)
            else:
                left, right = anchor_frames(source, start, stop)
                mapped = left + max(1, int(np.floor((right - left) / factor + 0.5)))
                mapping = {
                    "source_anchors": [left, right],
                    "edited_anchors": [left, mapped],
                    "measured_local_ratio": (right - left) / (mapped - left),
                    "source_seams": [
                        seam(source.qpos, left, source.fps, "left"),
                        seam(source.qpos, right, source.fps, "right"),
                    ],
                    "edited_seams": [
                        seam(edited.qpos, left, edited.fps, "left"),
                        seam(edited.qpos, mapped, edited.fps, "right"),
                    ],
                }
                preserved = differences(
                    np.concatenate((edited.qpos[: left + 1], edited.qpos[mapped:])),
                    np.concatenate((source.qpos[: left + 1], source.qpos[right:])),
                )
                expected = len(source.qpos) + mapped - right
            path = out / f"{key}-{name}.npz"
            edited.save(path)
            results.append(
                {
                    "source": key,
                    "id": name,
                    "plan": request,
                    "frames": len(edited.qpos),
                    "expected_frames": expected,
                    "fps": edited.fps,
                    "duration_s": edited.duration,
                    "sampling": mapping,
                    "preserved": preserved,
                    "file": str(path),
                    "sha256": sha(path),
                }
            )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runs", type=Path)
    p.add_argument("--source-only", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True)
    plan = json.loads((args.base / "plan.json").read_text())
    fk = ForwardKinematics(Path(plan["scene"]))
    sources = {}
    for key, value in plan["sources"].items():
        source = G1Trajectory.load(Path(value["file"]))
        sources[key] = {
            **value,
            **fk.measure(source.qpos, source.fps),
            "kinematics": kinematics(source.qpos, source.fps),
        }
    write_json(args.output / "sources.json", sources)
    if not args.source_only:
        write_json(args.output / "direct.json", direct(plan, args.output / "direct"))
        write_json(
            args.output / "generated.json",
            evaluate_generated(plan, args.runs or args.base / "generation", fk),
        )


if __name__ == "__main__":
    main()
