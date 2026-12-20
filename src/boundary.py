"""Resolve pose constraints against the same anchors used by the splicer."""
from dataclasses import dataclass

from motion_ops import anchor_frames


MODES = {
    "auto": None,
    "both": (True, True),
    "start": (True, False),
    "end": (False, True),
    "free": (False, False),
}


@dataclass(frozen=True)
class Boundary:
    mode: str
    preserve_start: bool
    preserve_end: bool
    left: int
    right: int

    def plan_fields(self, fps):
        return {
            "mode": self.mode,
            "start": "preserved" if self.preserve_start else "free",
            "end": "preserved" if self.preserve_end else "free",
            "frames": [self.left, self.right],
            "sample_times_s": [self.left / fps, self.right / fps],
        }


def resolve_boundary(motion, start, end, mode, *, stable=True):
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("Choose a supported boundary constraint mode.")
    left, right = anchor_frames(motion, start, end, stable=stable)
    seams = (left > 0, right < len(motion.qpos) - 1)
    preserve = seams if mode == "auto" else MODES[mode]
    for edge, required, fixed in zip(("start", "end"), seams, preserve):
        if required and not fixed:
            raise ValueError(f"The {edge} touches retained motion. Keep that boundary or use Auto.")
    return Boundary(mode, *preserve, left, right)
