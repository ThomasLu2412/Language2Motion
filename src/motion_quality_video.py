"""Render paired M0/M1/M2 videos with one camera path and synchronized time."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from motion_ops import replace_frames
from motion_quality_run import BASE, sha, write_json
from trajectory import G1Trajectory, _load_model


LABELS = ("M0  Original", "M1  Unfused", "M2  Fused")


def render(scene, source, raw, final, bounds, output, ffmpeg, fps=25):
    import mujoco

    model = _load_model(scene)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 140, -12, 3.05
    left, right = bounds
    variant = [source.qpos, replace_frames(source, left, right, raw).qpos, final.qpos]
    a = max(0, left - round(0.4 * source.fps))
    b = min(len(source.qpos) - 1, right + round(0.4 * source.fps))
    indices = np.arange(a, b + 1, max(1, round(source.fps / fps)))
    display_fps = source.fps / (indices[1] - indices[0])
    width, height = 320, 240
    movie = output.with_suffix(".mp4")
    if movie.exists():
        raise FileExistsError(movie)
    cmd = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width*3}x{height+32}",
        "-r",
        str(display_fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-movflags",
        "+faststart",
        str(movie),
    ]
    still_at = np.linspace(left, right, 5).round().astype(int)
    selected = {int(i): int(indices[np.argmin(np.abs(indices - i))]) for i in still_at}
    stills = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder, mujoco.Renderer(
        model, height=height, width=width
    ) as renderer:
        for frame in indices:
            panel = Image.new("RGB", (width * 3, height + 32), (26, 31, 40))
            roots = np.array([track[frame, :2] for track in variant])
            center = (roots.max(axis=0) + roots.min(axis=0)) * 0.5
            camera.lookat[:] = (*center, 0.75)
            camera.distance = 3.05 + 1.7 * float(np.max(np.linalg.norm(roots - center, axis=1)))
            for i, track in enumerate(variant):
                data.qpos[:] = track[frame]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                panel.paste(Image.fromarray(renderer.render()), (width * i, 0))
            draw = ImageDraw.Draw(panel)
            editing = left <= frame <= right
            for i, text in enumerate(LABELS):
                draw.text(
                    (i * width + 10, height + 8),
                    f"{text} | {frame/source.fps:.2f} s",
                    fill="white" if not editing else "#8eeaff",
                )
            if frame in selected.values():
                stills.append(panel.copy())
            encoder.stdin.write(panel.tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg encoding failed.")
    sheet = Image.new("RGB", (width * 3, (height + 32) * len(stills)))
    for i, panel in enumerate(stills):
        sheet.paste(panel, (0, i * (height + 32)))
    sheet.save(output.with_suffix(".jpg"), quality=88)
    return {
        "mp4": str(movie),
        "sha256": sha(movie),
        "sample_count": len(indices),
        "fps": display_fps,
        "source_frame_range": [int(indices[0]), int(indices[-1])],
        "camera": "same object and source-root path",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--ffmpeg", default=os.environ.get("IMAGEIO_FFMPEG_EXE") or shutil.which("ffmpeg")
    )
    p.add_argument("--cases", nargs="+", required=True, help="ID:seed pairs")
    args = p.parse_args()
    if not args.ffmpeg:
        p.error("Supply the installed FFmpeg binary with --ffmpeg.")
    os.environ.setdefault("MUJOCO_GL", "egl")
    args.output.mkdir(parents=True)
    plan = json.loads((args.base / "plan.json").read_text())
    tasks = {t["id"]: t for t in plan["tasks"]}
    rows = []
    for case in args.cases:
        name, seed = case.split(":")
        task = tasks[name]
        source = G1Trajectory.load(Path(plan["sources"][task["source"]]["file"]))
        directory = args.runs / name / seed
        final = G1Trajectory.load(directory / "final.npz")
        with np.load(directory / "stages.npz", allow_pickle=False) as stages:
            raw = stages["world_unfused_qpos"]
        result = render(
            Path(plan["scene"]),
            source,
            raw,
            final,
            task["frames"],
            args.output / f"{name}-{seed}",
            args.ffmpeg,
        )
        rows.append({**task, **result, "seed": int(seed)})
        print(name, seed, result["sample_count"], flush=True)
    write_json(args.output / "videos.json", rows)


if __name__ == "__main__":
    main()
