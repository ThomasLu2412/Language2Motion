"""Generate two connections to a rigidly relocated seated target."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from kimodo_worker import Generator
from motion_library import joint_names, load_sonic_npz
from motion_quality import seam
from trajectory import G1Trajectory

EPISODE = "bones__210707__having_a_sit_normal_003__A005"
INSTRUCTION = "Sit on chair B instead of chair A."


def pose_move(qpos, a, b, rot_a, rot_b):
    """Apply T_B inverse(T_A) to robot root position and orientation."""
    result = qpos.copy()
    rot = rot_b * rot_a.inv()
    result[:, :3] = rot.apply(qpos[:, :3] - a) + b
    result[:, 3:7] = (rot * Rotation.from_quat(qpos[:, 3:7], scalar_first=True)).as_quat(scalar_first=True)
    return result


def geometry(a, b, orientation):
    boxes = []
    for chair, center in (("A", a), ("B", b)):
        for part, offset, size in [
            ("seat", [0,0,0], [.36,.38,.025]),
            ("back", [-.17,0,.17], [.025,.38,.31]),
            *((f"leg_{i}", [x,y,-center[2]/2], [.035,.035,center[2]]) for i,(x,y) in
              enumerate([(-.155,-.16),(-.155,.16),(.155,-.16),(.155,.16)])),
        ]:
            boxes.append(dict(chair=chair, part=part, position=(center+orientation.apply(offset)).tolist(),
                              quaternion=orientation.as_quat(scalar_first=True).tolist(), size=size))
    return boxes


def build_scene(scene, boxes, temporary):
    robot = ET.parse(scene.parent / "g1_29dof_old.xml")
    robot.getroot().find("compiler").set("meshdir", str(scene.parent / "meshes"))
    robot.write(temporary/"robot.xml")
    outer = ET.parse(scene)
    outer.getroot().find("include").set("file", "robot.xml")
    world = outer.getroot().find("worldbody")
    for box in boxes:
        fmt = lambda data: " ".join(str(x) for x in data)
        ET.SubElement(world,"geom", type="box", name=f"chair_{box['chair']}_{box['part']}",
                      pos=fmt(box["position"]), quat=fmt(box["quaternion"]), size=fmt(np.asarray(box["size"])/2),
                      rgba="0.1 0.55 0.53 1" if box["chair"]=="A" else "0.86 0.39 0.1 1")
    path = temporary/"scene.xml"
    outer.write(path)
    return path


def geometry_metrics(model, qpos):
    import mujoco

    data = mujoco.MjData(model)
    robot_geoms = [i for i in range(model.ngeom) if model.geom_bodyid[i] != 0
                   and (model.geom_contype[i] != 0 or model.geom_conaffinity[i] != 0)]
    chair_ids = [model.geom(i).id for i in range(model.ngeom)
                 if model.geom(i).name.startswith("chair_")]
    minima = {name: [] for name in ("A", "B", "A_seat", "B_seat", "floor")}
    bridge = np.zeros(6)
    for pose in qpos:
        data.qpos[:] = pose
        mujoco.mj_fwdPosition(model, data)
        closest = lambda ids: min(mujoco.mj_geomDistance(model,data,obs,robot,.20,bridge)
                                  for obs in ids for robot in robot_geoms)
        for name in ("A", "B"):
            geoms = [g for g in chair_ids if model.geom(g).name.startswith(f"chair_{name}_")]
            minima[name].append(closest(geoms))
            minima[name+"_seat"].append(closest([model.geom(f"chair_{name}_seat").id]))
        minima["floor"].append(closest([model.geom("floor").id]))
    return {k: dict(min_m=min(v), final_m=v[-1], frames_below_minus_2cm=sum(x<-.02 for x in v),
                    max_frame_depth_m=max(0.,-min(v))) for k,v in minima.items()}


def run(workspace, output, scene):
    import mujoco

    output.mkdir(parents=True, exist_ok=False)
    os.environ["kimodo_EMBED_CACHE_DIR"] = str(output / "cache")
    data = workspace/"Data/sonic_training_contact_v1/episodes"/EPISODE
    full = load_sonic_npz(data/"reference.npz", joint_names(scene))
    # The take walks from 3 s and is stably seated by 7.5 s. Keep that reference suffix.
    original = full.qpos[90:267].copy()
    fps = full.fps
    split = 98
    metadata = json.loads((data/"scene.json").read_text())
    seat = metadata["supports"][0]
    a = np.asarray(seat["center"])
    final = Rotation.from_quat(original[-1,3:7], scalar_first=True)
    direction = final.apply([1,0,0])
    heading = float(np.arctan2(direction[1],direction[0]))
    yaw = Rotation.from_euler("z", heading)
    b = a + yaw.apply([0,.72,0])
    relocated = pose_move(original, a, b, yaw, yaw)
    boxes = geometry(a, b, yaw)
    engine = Generator(scene.parent/"g1_29dof_old.xml", steps=60, device="cuda:0")
    goal = "a person walks toward a chair, turns around, and sits down on the chair"
    target_template = original.copy()
    target_template[-12:] = relocated[-12:]
    one = np.asarray(engine(target_template, fps, goal, seed=42)["qpos"])
    connect = original[:split+1].copy()
    connect[-12:] = relocated[split-11:split+1]
    link = np.asarray(engine(connect, fps, "a person walks forward, pivots, and prepares to sit on a chair",
                             seed=42)["qpos"])
    two = np.concatenate((link, relocated[split+1:]))
    assert np.array_equal(one[0],original[0]) and np.array_equal(two[0],original[0])
    assert np.array_equal(one[-1],relocated[-1]) and np.array_equal(two[-1],relocated[-1])
    exports = {"original_A": original, "end_anchor_B": one, "connector_and_sit_B": two}
    with TemporaryDirectory(dir=output) as temp:
        model = mujoco.MjModel.from_xml_path(str(build_scene(scene,boxes,Path(temp))))
        metrics = {tag: geometry_metrics(model,q) for tag,q in exports.items()}
    for tag,q in exports.items():
        G1Trajectory(q,fps).save(output/f"{tag}.npz")
    report = {
        "instruction": INSTRUCTION, "source": EPISODE, "fps": fps, "frames": len(original),
        "goal": goal, "seed": 42, "source_frames": [90,266], "connect_frame": split,
        "chair_A": a.tolist(), "chair_B": b.tolist(), "fabricated_chair_meshes": True,
        "seat_top_m": float(a[2] + .025/2),
        "final_root_relative_A": (original[-1,:3]-a).tolist(),
        "final_root_relative_B": (one[-1,:3]-b).tolist(),
        "initial_equal": True, "target_equals_relocated_pose": True,
        "hinges_preserved_in_migrated_sit": bool(np.array_equal(two[split:,7:], original[split:,7:])),
        "seam": seam(two,split,fps,"right"), "geometry": metrics,
        "scene_boxes": boxes,
    }
    (output/"report.json").write_text(json.dumps(report,indent=2))
    (output/"web.json").write_text(json.dumps({"boxes":boxes,
        "tracks":[dict(id=name,label=name,fps=fps,duration_s=len(q)/fps,qpos=np.round(q,6).tolist())
                  for name,q in exports.items()]}))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workspace", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--scene", required=True, type=Path)
    args=cli.parse_args()
    run(args.workspace,args.output,args.scene)
