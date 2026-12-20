import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
from PIL import Image

from motion_library import MotionCatalog
from trajectory import _load_model


def main():
    cli=argparse.ArgumentParser(description="Render thumbnail previews for native SONIC sources.")
    cli.add_argument("--index", required=True, type=Path)
    cli.add_argument("--workspace", required=True, type=Path)
    cli.add_argument("--scene", required=True, type=Path)
    args=cli.parse_args()
    catalog=MotionCatalog(args.index,args.workspace,args.scene)
    target=args.index.parent/"thumbnails"
    target.mkdir(exist_ok=True)
    model=_load_model(args.scene)
    data=mujoco.MjData(model)
    camera=mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance=145,-13,2.5
    with mujoco.Renderer(model, height=108, width=144) as render:
        for motion_id, entry in catalog.entries.items():
            if entry["format"]!="converted_csv":
                continue
            clip=catalog.load(motion_id)
            pose=clip.qpos[len(clip.qpos)//2]
            data.qpos[:]=pose
            mujoco.mj_forward(model,data)
            camera.lookat[:]=[pose[0],pose[1],.7]
            render.update_scene(data,camera=camera)
            Image.fromarray(render.render()).save(target/f"{motion_id}.jpg",quality=78)


if __name__=="__main__":
    main()
