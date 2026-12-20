from pathlib import Path
import json
import sys

import numpy as np

from motion_library import load_sonic_npz
from trajectory import _load_model

workspace, folder, output = map(Path, sys.argv[1:])
dataset = workspace / "Data/sonic_training_contact_v1/episodes"
entries = []
for folder in sorted(dataset.glob("*having_a_sit*")):
    path = folder / "reference.npz"
    scene = json.loads((folder / "scene.json").read_text())
    with np.load(path, allow_pickle=False) as n:
        p = n["root_pos_world_m"]
        dof = n["dof_pos_rad"]
        names = n["joint_names"].tolist()
        fps = float(n["fps"])
        knees = dof[:, [names.index("left_knee_joint"), names.index("right_knee_joint")]]
        with np.load(folder / "contacts.npz", allow_pickle=False) as contacts:
            contact_keys = contacts.files
        boxes = scene.get("supports", [])
        travel = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum()
        for j, box in enumerate(boxes):
            distance = np.linalg.norm(p[:, :2] - np.asarray(box["center"][:2]), axis=1)
            pad_top = box["center"][2] + 0.5 * box["size"][2]
            score = distance + abs(p[:, 2] - (pad_top + .10))
            # Require that the candidate frame actually bends both knees.
            frames = np.where(np.min(knees, axis=1) > .65)[0]
            if not len(frames):
                continue
            frame = frames[score[frames].argmin()]
            entries.append(dict(id=folder.name, support_index=j, frame=int(frame), marker_distance=float(distance[frame]),
                                root_xyz=p[frame].tolist(), root_start=p[0].tolist(), seat_z=pad_top,
                                score=float(score[frame]), source_travel=float(travel), time=float(frame/fps),
                                duration=len(p)/fps, size=box["size"], contact_keys=contact_keys,
                                pre_travel=float(np.linalg.norm(p[frame, :2]-p[0, :2]))))
entries.sort(key=lambda row: (row["score"], -row["pre_travel"]))
output.write_text(json.dumps(entries, indent=2))
for r in entries[:20]:
 print(r["id"], r["support_index"], r["time"], round(r["pre_travel"], 2), round(r["score"], 3),
       round(r["root_xyz"][2],3),round(r["seat_z"],3),r["contact_keys"][:5])
