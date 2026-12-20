"""Read, crop, and replay uniformly sampled G1 trajectories."""

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


REFERENCE_FPS = 50
G1_QPOS_SIZE = 36
G1_SCENE = Path("g1/scene_29dof.xml")


@dataclass(frozen=True)
class G1Trajectory:
    """MuJoCo qpos ordered as world position, wxyz, and 29 joint angles."""

    qpos: np.ndarray
    fps: float

    def __post_init__(self) -> None:
        if (
            self.qpos.ndim != 2
            or self.qpos.shape[1] != G1_QPOS_SIZE
            or len(self.qpos) == 0
        ):
            raise ValueError(f"Expected nonempty (frames, {G1_QPOS_SIZE}) qpos.")
        if not np.issubdtype(self.qpos.dtype, np.floating) or not np.isfinite(self.qpos).all():
            raise ValueError("qpos must contain finite real floating-point values.")
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("fps must be finite and positive.")
        quaternion_norms = np.linalg.norm(self.qpos[:, 3:7], axis=1)
        if not np.allclose(quaternion_norms, 1.0, rtol=0.0, atol=1e-5):
            raise ValueError("Root quaternions must be unit length.")

    @property
    def duration(self) -> float:
        return len(self.qpos) / self.fps

    def crop(self, start: float, end: float) -> "G1Trajectory":
        """Keep frames with timestamps in [start, end), in source seconds."""
        if not 0 <= start < end <= self.duration:
            raise ValueError(f"Expected 0 <= start < end <= {self.duration:g} seconds.")

        timestamps = np.arange(len(self.qpos)) / self.fps
        first, stop = np.searchsorted(timestamps, (start, end), side="left")
        if first == stop:
            raise ValueError("The requested interval contains no sampled frames.")
        return G1Trajectory(self.qpos[first:stop].copy(), self.fps)

    @classmethod
    def load(cls, path: Path) -> "G1Trajectory":
        archive = np.load(path, allow_pickle=False)
        if isinstance(archive, np.ndarray):
            raise ValueError(f"{path}: expected an NPZ with qpos and fps.")
        with archive:
            if not {"qpos", "fps"}.issubset(archive.files):
                raise ValueError(f"{path}: expected an NPZ with qpos and fps.")
            return cls(archive["qpos"], float(archive["fps"].item()))

    def save(self, path: Path) -> None:
        with _staged_output(path) as temporary, temporary.open("wb") as file:
            np.savez_compressed(file, qpos=self.qpos, fps=self.fps)


def load_reference(sample: Path, scene: Path) -> G1Trajectory:
    model = _load_model(scene)

    from gear_sonic.utils.teleop.gmr_retargeter import G1_ISAACLAB_JOINT_NAMES
    from gear_sonic_deploy.visualize_motion import load_anim_data

    (motion,) = load_anim_data(str(sample))
    qpos = np.column_stack(
        (motion["root_trans_offset"], motion["root_rot"], motion["dof"])
    )
    trajectory = G1Trajectory(qpos, REFERENCE_FPS)

    # Check the upstream loader's conversion against the scene's named joints.
    source_joints = np.loadtxt(sample / "joint_pos.csv", delimiter=",", skiprows=1, ndmin=2)
    indices = [model.joint(name).qposadr.item() for name in G1_ISAACLAB_JOINT_NAMES]
    if not np.array_equal(qpos[:, indices], source_joints):
        raise ValueError(f"{sample}: joint CSV does not match the MuJoCo joint mapping.")
    return trajectory


def render(trajectory: G1Trajectory, scene: Path, output: Path) -> None:
    model = _load_model(scene)

    import imageio.v2 as imageio
    import mujoco

    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.azimuth = 135
    camera.elevation = -18
    camera.distance = 3.2
    with (
        _staged_output(output) as temporary,
        mujoco.Renderer(model, height=360, width=640) as renderer,
        imageio.get_writer(
            temporary, fps=trajectory.fps, codec="libx264", macro_block_size=8
        ) as writer,
    ):
        for pose in trajectory.qpos:
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            camera.lookat[:] = (pose[0], pose[1], 0.75)
            renderer.update_scene(data, camera=camera)
            writer.append_data(renderer.render())


def _load_model(scene: Path):
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(scene))
    if model.nq != G1_QPOS_SIZE:
        raise ValueError(f"{scene}: expected {G1_QPOS_SIZE} qpos values, got {model.nq}.")
    return model


@contextmanager
def _staged_output(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        yield temporary
        temporary.replace(path)
