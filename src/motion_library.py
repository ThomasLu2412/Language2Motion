"""Source motion catalog and validated adapters. Source paths stay server-side."""
import json
from pathlib import Path

import numpy as np

from trajectory import G1Trajectory, _load_model


def joint_names(scene):
    model = _load_model(scene)
    return tuple(model.joint(i).name for i in range(1, model.njnt))


def load_sonic_npz(path, names):
    with np.load(path, allow_pickle=False) as raw:
        fps = float(raw["fps"].item())
        times = raw["time_s"]
        joints = tuple(raw["joint_names"].tolist())
        if len(joints) != 29 or set(joints) != set(names):
            raise ValueError("Joint names do not match the 29-joint G1 scene.")
        position, quaternion, angles = (raw[k] for k in
                                        ("root_pos_world_m", "root_quat_xyzw", "dof_pos_rad"))
        frames = len(times)
        if (position.shape, quaternion.shape, angles.shape) != ((frames, 3), (frames, 4), (frames, 29)):
            raise ValueError("Frame counts or G1 channel dimensions differ.")
        if not np.isfinite(times).all() or not np.allclose(np.diff(times), 1/fps, rtol=0, atol=1e-5):
            raise ValueError("Timestamps do not describe a uniform sampling rate.")
        order = [joints.index(name) for name in names]
        return G1Trajectory(np.column_stack((position, quaternion[:, [3, 0, 1, 2]], angles[:, order]))
                            .astype(np.float64), fps)


PUBLIC_FIELDS = ("motion_id", "name", "category", "frames", "fps", "duration_s", "has_scene")


class MotionCatalog:
    def __init__(self, index: Path, workspace: Path, scene: Path):
        self.folder = index.resolve().parent
        self.workspace = workspace.resolve()
        data = json.loads(index.read_text())
        self.default_id = data["default_id"]
        self.entries = {row["motion_id"]: row for row in data["motions"]}
        self.joints = joint_names(scene)
        if self.joints != tuple(data["joint_names"]):
            raise ValueError("Motion index was built against a different G1 joint order.")

    def public(self):
        return [
            {**{key: row[key] for key in PUBLIC_FIELDS},
             "thumbnail": f"./thumb/{row['motion_id']}.jpg" if row["format"] == "converted_csv" else None}
            for row in self.entries.values()
        ]

    def load(self, motion_id):
        entry = self.entries[motion_id]
        if entry["format"] == "converted_csv":
            return G1Trajectory.load(self.folder / entry["file"])
        return load_sonic_npz(self.workspace / entry["file"], self.joints)
