"""Edit one interval on a uniformly sampled G1 motion."""

import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from edit_contract_plus import canonical_interval, frame_interval, snap_frame
from trajectory import G1Trajectory


def anchor_frames(motion: G1Trajectory, start: float, end: float, *, stable=False) -> tuple[int, int]:
    """Return the nearest sampled poses delimiting a source interval."""
    if stable:
        return frame_interval(motion, start, end, anchors=True)
    if not 0 <= start < end <= motion.duration:
        raise ValueError("Choose a time range inside the motion.")
    last = len(motion.qpos) - 1
    left = min(last, math.floor(start * motion.fps + 0.5))
    right = min(last, math.floor(end * motion.fps + 0.5))
    if right <= left:
        raise ValueError("Choose an interval bounded by two different source poses.")
    return left, right


def sample_poses(poses: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Linearly interpolate translation/joints and slerp the root rotation."""
    frames = np.arange(len(poses))
    columns = [0, 1, 2, *range(7, poses.shape[1])]
    result = np.empty((len(indices), poses.shape[1]), dtype=np.float64)
    for column in columns:
        result[:, column] = np.interp(indices, frames, poses[:, column])
    rotations = Rotation.from_quat(poses[:, [4, 5, 6, 3]])
    result[:, 3:7] = Slerp(frames, rotations)(indices).as_quat()[:, [3, 0, 1, 2]]
    return result


def retime_interval(motion: G1Trajectory, start: float, end: float, factor: float, *, stable=False) -> G1Trajectory:
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("Choose a finite, positive playback speed.")
    if stable:
        start, end = canonical_interval(motion, start, end)
    if not 0 <= start < end <= motion.duration:
        raise ValueError("Choose a time range inside the motion.")
    if start == 0 and end == motion.duration:
        return G1Trajectory(motion.qpos, motion.fps * factor)

    left, right = anchor_frames(motion, start, end, stable=stable)
    old = right - left
    requested = old / factor
    if not math.isfinite(requested) or requested > 20_000:
        raise ValueError("This edit would create more than 20,000 preview frames.")
    new = max(1, math.floor((snap_frame(requested, 2) if stable else requested) + 0.5))
    if new == old:
        return motion

    # Integrate a symmetric cosine speed ramp so the time warp meets the
    # adjoining source segments at unit slope.
    ramp = min(new / 4, old / 4, motion.fps / 4)
    pace = (old - ramp) / (new - ramp)
    time = np.arange(new + 1, dtype=float)
    half = np.minimum(time, new - time)
    mapped = pace * half + (1 - pace) * ramp / 2
    near = half < ramp
    mapped[near] = pace * half[near] + (1 - pace) * (
        half[near] / 2 + ramp / (2 * np.pi) * np.sin(np.pi * half[near] / ramp)
    )
    indices = np.where(time <= new / 2, mapped, old - mapped)
    poses = sample_poses(motion.qpos[left:right + 1], indices.clip(0, old))
    poses[[0, -1]] = motion.qpos[[left, right]]
    return replace_frames(motion, left, right, poses)


def replace_frames(motion: G1Trajectory, left: int, right: int, poses: np.ndarray) -> G1Trajectory:
    return G1Trajectory(
        np.concatenate((motion.qpos[:left], poses, motion.qpos[right + 1:])),
        motion.fps,
    )


def blend_boundaries(source: np.ndarray, generated: np.ndarray, fps: float, *,
                     preserve_start: bool = True, preserve_end: bool = True) -> np.ndarray:
    """Cross-fade generated motion against the original poses at the preserved cuts."""
    ramp = max(1, min(round(fps * 0.3), (len(source) - 1) // 2))
    frames = np.arange(len(source))
    if not preserve_start and not preserve_end:
        return generated.copy()
    distance = np.minimum(frames, frames[::-1]) if preserve_start and preserve_end else (
        frames if preserve_start else frames[::-1]
    )
    weight = np.minimum(distance / ramp, 1.0)
    weight = weight ** 2 * (3 - 2 * weight)
    result = source + (generated - source) * weight[:, None]

    source_rotation = Rotation.from_quat(source[:, [4, 5, 6, 3]])
    target_rotation = Rotation.from_quat(generated[:, [4, 5, 6, 3]])
    delta = (source_rotation.inv() * target_rotation).as_rotvec()
    result[:, 3:7] = (
        source_rotation * Rotation.from_rotvec(delta * weight[:, None])
    ).as_quat()[:, [3, 0, 1, 2]]
    # Keep unconstrained interior samples, including any free endpoint, verbatim.
    if preserve_start and preserve_end:
        result[[0, -1]] = source[[0, -1]]
    else:
        result[weight == 1] = generated[weight == 1]
        anchor = 0 if preserve_start else -1
        result[anchor] = source[anchor]
    return result
