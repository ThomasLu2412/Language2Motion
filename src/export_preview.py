"""Package the sample viewer as one HTML file for direct browser access."""

import argparse
from base64 import b64encode
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from generation import DEMO_END, DEMO_INSTRUCTION, DEMO_START
from motion_ops import anchor_frames
from trajectory import G1_SCENE, G1Trajectory
from webapp import DEFAULT_SONIC, DEFAULT_VIEWER, PROJECT, SAMPLE, Version, Workspace


def encoded(data: bytes) -> str:
    return b64encode(data).decode("ascii")


def script_data(value: object) -> str:
    return json.dumps(value, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def export_preview(workspace: Workspace, destination: Path, replacement: G1Trajectory) -> None:
    web = PROJECT / "web"
    vendor = workspace.vendor
    modules = {
        "three": (vendor / "three.module.min.js").read_text().replace(
            "./three.core.min.js", "motion-preview/three-core"
        ),
        "motion-preview/three-core": (vendor / "three.core.min.js").read_text(),
        "motion-preview/controls": (vendor / "OrbitControls.js").read_text(),
        "motion-preview/stl": (vendor / "STLLoader.js").read_text(),
        "motion-preview/viewer": (web / "viewer.js").read_text().replace(
            "./vendor/OrbitControls.js", "motion-preview/controls"
        ).replace("./vendor/STLLoader.js", "motion-preview/stl"),
        "motion-preview/app": (web / "app.js").read_text().replace("./viewer.js", "motion-preview/viewer"),
        "motion-preview/offline": (web / "offline.js").read_text(),
    }
    imports = {key: "data:text/javascript;base64," + encoded(text.encode()) for key, text in modules.items()}
    data = {"sample": workspace.sample_name, "robot": workspace.robot, "track": workspace.original.preview()}
    source = workspace.original.motion
    left, right = anchor_frames(source, DEMO_START, DEMO_END)
    if replacement.fps != source.fps or replacement.qpos.shape != source.qpos.shape:
        raise ValueError("The bundled replacement must use the original sample's frame count and rate.")
    np.testing.assert_array_equal(replacement.qpos[:left + 1], source.qpos[:left + 1])
    np.testing.assert_array_equal(replacement.qpos[right:], source.qpos[right:])
    data["replacement_example"] = DEMO_INSTRUCTION
    data["replacement_track"] = Version("bundled", "Kimodo replacement", replacement).preview()
    meshes = {
        name: encoded(gzip.compress(path.read_bytes(), mtime=0))
        for name, path in workspace.mesh_files.items()
    }
    template = (web / "index.html").read_text()
    html = template.replace(
        '<link rel="stylesheet" href="./style.css">',
        '<style>\n' + (web / "style.css").read_text() + '\n</style>',
    ).replace(
        '{"imports":{"three":"./vendor/three.module.min.js"}}',
        script_data({"imports": imports}),
    ).replace(
        '<script type="module" src="./app.js"></script>',
        '<script type="module">import "motion-preview/offline"; await import("motion-preview/app");</script>',
    ).replace(
        '<span class="platform">Unitree G1</span>',
        '<span class="platform">Unitree G1 · Offline preview</span>',
    ).replace(
        "</body>",
        '<script type="application/json" id="preview-data">' + script_data(data) + "</script>\n"
        '<script type="application/json" id="preview-meshes">' + script_data(meshes) + "</script>\n"
        '<script type="text/plain" id="three-license">' + (vendor / "LICENSE-three.txt").read_text()
        + "</script>\n</body>",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sonic-root", type=Path, default=DEFAULT_SONIC)
    parser.add_argument("--viewer-root", type=Path, default=DEFAULT_VIEWER)
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs/v2/Language2Motion-v2.html")
    parser.add_argument("--replacement", type=Path, default=PROJECT / "outputs/v2/anchored_arms.npz")
    args = parser.parse_args()
    sys.path.insert(0, str(args.sonic_root.resolve()))
    deploy = args.sonic_root / "gear_sonic_deploy"
    workspace = Workspace(
        deploy / "reference" / "example" / SAMPLE,
        deploy / G1_SCENE,
        args.viewer_root / "scene_recon" / "web" / "vendor",
    )
    export_preview(workspace, args.output, G1Trajectory.load(args.replacement))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
