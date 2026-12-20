"""Evaluate real boundary jobs and render fixed-view A/B clips."""
import argparse
import json
from pathlib import Path

import numpy as np

from motion_quality import ForwardKinematics, seam
import motion_quality_video as video
from trajectory import G1Trajectory


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scene", required=True, type=Path)
    cli.add_argument("--runs", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--ffmpeg", required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    original = G1Trajectory.load(args.runs / "original.npz")
    rows = json.loads((args.runs/"summary.json").read_text())
    fk = ForwardKinematics(args.scene)
    for row in rows:
        if "trajectory" not in row:
            continue
        item = G1Trajectory.load(args.runs/row["trajectory"])
        start, end = row["decision"]["boundary"]["frames"]
        row["kinematics"] = fk.measure(item.qpos[start:end+1], item.fps)
        row["seams"] = [
            seam(item.qpos, start,item.fps,"left") if start>0 else None,
            seam(item.qpos, end,item.fps,"right") if end<len(item.qpos)-1 else None,
        ]
        if row["mode"] == "auto":
            reference = G1Trajectory.load(args.runs/f"{row['case']}-both.npz")
            video.LABELS = ("Original", "Preserve both", "Adaptive auto")
            video.render(args.scene, original, reference.qpos[start:end+1], item, [start,end],
                         args.output/f"{row['case']}.mp4", args.ffmpeg)
    (args.output/"boundary-quality.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
