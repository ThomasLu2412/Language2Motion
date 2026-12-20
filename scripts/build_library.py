"""Inventory native SONIC references and the complete mixed-contact export."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from motion_library import joint_names, load_sonic_npz
from trajectory import G1_SCENE
from motion_quality_run import source_motion

WALK = "walking_quip_360_R_002__A428"


def category(name):
    words = re.sub(r"[_-]+", " ", name.lower())
    for kind, pattern in [
        ("Chair & sitting", r"sit|sits|sitting|chair|stood up|stand(?:ing)? up"),
        ("Table & objects", r"table|cup|boxes?|lift(?:ing)?|bottle|pick(?:ing)?|carry(?:ing)?|pour(?:ing)?|grasp|push|pull|object"),
        ("Jump", r"jump(?:ing)?|hop(?:ping)?|leap"),
        ("Kick", r"kick(?:ing)?"),
        ("Squat & lunge", r"squat(?:ting)?|lunge|crouch|kneel(?:ing)?"),
        ("Walking & turning", r"walk(?:ing)?|turn(?:ing)?|steps?"),
        ("Running", r"run(?:ning)?|jog(?:ging)?"),
        ("Dance", r"danc(?:e|ing)|choreograph\w*|macarena"),
        ("Gesture", r"gestures?|wave|hands?|point(?:ing)?|talk(?:ing)?"),
    ]:
        if re.search(rf"\b(?:{pattern})\b", words):
            return kind
    return "Other"


def motion_digest(motion):
    # Account for quaternion sign gauge before hashing the actual sampled data.
    qpos = motion.qpos.copy()
    q = qpos[:, 3:7]
    major = np.argmax(np.abs(q), axis=1)
    q *= np.where(q[np.arange(len(q)), major] < 0, -1, 1)[:, None]
    qpos[qpos == 0] = 0
    digest = hashlib.sha256(np.asarray(motion.fps, dtype="<f8").tobytes())
    digest.update(qpos.astype("<f8").tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    workspace, output = args.workspace.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sony = workspace / "Projects/HMG_plus"
    scene = sony / "gear_sonic_deploy" / G1_SCENE
    sys.path.insert(0, str(sony))
    from gear_sonic.utils.teleop.gmr_retargeter import G1_ISAACLAB_JOINT_NAMES
    names = joint_names(scene)
    inputs = []
    for project in ("HMG_plus", "HMG_plus_TYwork"):
        ref = workspace / "Projects" / project / "gear_sonic_deploy/reference"
        inputs.extend((p.parent, "converted_csv") for p in sorted(ref.rglob("joint_pos.csv")))
    episodes = workspace / "Data/sonic_training_contact_v1/episodes"
    inputs.extend((p / "reference.npz", "sonic_npz") for p in sorted(episodes.iterdir()) if p.is_dir())
    rows, skipped, fingerprints = [], [], {}
    for path, format_name in inputs:
        relative = str(path.relative_to(workspace))
        try:
            if format_name == "converted_csv":
                motion = source_motion(path)
                hinges = np.loadtxt(path / "joint_pos.csv", delimiter=",", skiprows=1, ndmin=2)
                if not np.array_equal(motion.qpos[:, [7 + names.index(name) for name in G1_ISAACLAB_JOINT_NAMES]], hinges):
                    raise ValueError("CSV joint order does not match the named scene joints.")
                for name in ("body_pos.csv", "body_quat.csv"):
                    with (path / name).open() as file:
                        if sum(1 for _ in file) != len(motion.qpos) + 1:
                            raise ValueError(f"{name} has a different frame count.")
                key = path.name
                sidecar = None
            else:
                motion = load_sonic_npz(path, names)
                key = path.parent.name
                sidecar = json.loads(path.with_name("scene.json").read_text())
                if sidecar["frame"] != "source_world_z_up" or sidecar["units"] != "m_rad_s":
                    raise ValueError("Even though robot channels match, the world frame or units are unverified.")
        except (ValueError, OSError, KeyError, EOFError, TypeError) as error:
            skipped.append({"source": relative, "status": "invalid", "reason": str(error)})
            continue
        fingerprint = motion_digest(motion)
        if fingerprint in fingerprints:
            skipped.append({"source": relative, "status": "duplicate", "of": fingerprints[fingerprint]})
            continue
        prefix = "sonic" if format_name == "converted_csv" else "contact"
        motion_id = f"{prefix}-{key.lower()}"
        fingerprints[fingerprint] = motion_id
        filename = relative
        if format_name == "converted_csv":
            filename = f"converted/{motion_id}.npz"
            motion.save(output / filename)
        display = re.sub(r"^bones(?:_pure)?__\d+__", "", key).replace("_", " ").strip()
        has_scene = bool(sidecar and (sidecar.get("supports") or sidecar.get("dynamic_objects")))
        rows.append({
            "motion_id": motion_id, "name": "Walking turn" if key == WALK else display,
            "category": category(key), "frames": len(motion.qpos), "fps": motion.fps,
            "duration_s": motion.duration, "format": format_name, "file": filename,
            "source": relative, "has_scene": has_scene, "robot_sha256": fingerprint,
            "scene": str(path.with_name("scene.json").relative_to(workspace)) if sidecar else None,
            "contacts": str(path.with_name("contacts.npz").relative_to(workspace))
            if sidecar and path.with_name("contacts.npz").exists() else None,
        })
    for candidate in sorted((workspace / "Data/arctic_sonic").glob("*/episode.npz")):
        skipped.append({"source": str(candidate.relative_to(workspace)), "status": "incompatible",
                        "reason": "Grounding robot_state/latent export lacks absolute root position and wxyz pose."})
    summary = {
        "inputs": len(inputs), "indexed": len(rows), "categories": Counter(m["category"] for m in rows),
        "formats": Counter(m["format"] for m in rows),
        "skipped_counts": Counter(row["status"] for row in skipped),
        "scene_metadata_count": sum(m["has_scene"] for m in rows),
        "min_duration_s": min(m["duration_s"] for m in rows), "max_duration_s": max(m["duration_s"] for m in rows),
    }
    (output / "index.json").write_text(json.dumps({
        "default_id": f"sonic-{WALK.lower()}", "joint_names": names, "motions": rows,
    }, indent=2))
    (output / "audit.json").write_text(json.dumps({"summary": summary, "excluded": skipped}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
