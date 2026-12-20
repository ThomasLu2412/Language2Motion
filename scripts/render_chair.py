"""Render fixed chairs and compare the two B methods with the reference."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from chair_prototype import build_scene
from trajectory import G1Trajectory


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scene", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--ffmpeg", required=True)
    args = cli.parse_args()
    info = json.loads((args.run / "report.json").read_text())
    tracks = [G1Trajectory.load(args.run / f"{name}.npz") for name in
              ("original_A", "end_anchor_B", "connector_and_sit_B")]
    header = ("Original · Chair A", "Chair B · Target anchor", "Chair B · Connection + seated tail")
    with TemporaryDirectory() as tmp:
        model = mujoco.MjModel.from_xml_path(str(build_scene(args.scene, info["scene_boxes"], Path(tmp))))
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 125, -24, 3.1
    camera.lookat[:] = [-.22,.26,.62]
    width,height = 384,270
    command = [args.ffmpeg,"-nostdin","-v","error","-n","-f","rawvideo","-pixel_format","rgb24",
               "-video_size",f"{width*3}x{height+32}","-framerate","30","-i","-","-an",
               "-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(args.output)]
    with mujoco.Renderer(model, height=height,width=width) as renderer, subprocess.Popen(
        command, stdin=subprocess.PIPE
    ) as pipe:
        for frame in range(len(tracks[0].qpos)):
            canvas=Image.new("RGB",(width*3,height+32), "#1c2836")
            notes=ImageDraw.Draw(canvas)
            for i, track in enumerate(tracks):
                data.qpos[:] = track.qpos[frame]
                mujoco.mj_forward(model,data)
                renderer.update_scene(data,camera=camera)
                canvas.paste(Image.fromarray(renderer.render()),(i*width,0))
                notes.text((i*width+8,height+3), header[i], fill="white")
                notes.text((i*width+8,height+17), "Chair A teal   ·   Chair B orange", fill="#c3d2df")
            pipe.stdin.write(canvas.tobytes())
        canvas.save(args.output.with_suffix(".jpg"))
        pipe.stdin.close()
        if pipe.wait() != 0:
            raise RuntimeError("Failed to encode chair comparison")


if __name__=="__main__":
    main()
