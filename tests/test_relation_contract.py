"""E+ integration regressions. Earlier tests retain the E characterizations."""

import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from edit_contract_plus import frame_interval
from edit_decision import PROFILES, Rejected, guard_plus, validate_plan
from hierarchical_nlp import Semantics
from motion_ops import anchor_frames, retime_interval
from trajectory import G1Trajectory
from webapp import Workspace


def motion(fps=50):
    poses = np.zeros((455, 36))
    poses[:, 0] = np.arange(len(poses))
    poses[:, 3] = 1
    return G1Trajectory(poses, fps)


class ContractTests(unittest.TestCase):
    def ws(self, profile, parser=None):
        with (
            patch("webapp.G1Trajectory.load", return_value=motion()),
            patch("webapp.robot_geometry", return_value=({}, {})),
        ):
            return Workspace(
                Path("test.npz"), Path("scene.xml"), Path("vendor"), object(), parser, profile
            )

    def test_temporal_fronting_and_real_second_edit(self):
        class Parser:
            parser_name = "structured"

            def predict(self, text, context, **flags):
                return (
                    {
                        "operation": "replace",
                        "scope": {"start_s": 1.65, "end_s": 5.0},
                        "parameters": {"prompt": "one forward hop followed by steady walking"},
                        "preserve_outside": False,
                    },
                    Semantics("replace", "absolute", "", {}),
                )

        text = "In the part between 1.65 and 5 seconds, drop in one forward hop followed by steady walking."
        legacy = self.ws("E", Parser()).edit(text, "original", dispatch_only=True)
        self.assertEqual(legacy["decision"]["reason"], "multiple_edits")
        plus = self.ws("E+", Parser())
        self.assertEqual(plus.edit(text, "original", dispatch_only=True)["status"], "dispatchable")
        for tail in (" Then crop the final second.", " and subsequently trim the opening."):
            invalid = plus.edit(text.rstrip(".") + tail, "original", dispatch_only=True)
            self.assertEqual(invalid["decision"]["reason"], "multiple_edits")
        guard_plus("Replace from 1 to 3 seconds with a wave then raise the right arm.")

    def test_disjoint_and_negation_are_blocked_before_model(self):
        ws = self.ws("E+")
        for text in (
            "Export a single clip made of the first 1.45 seconds and the last 2.3 seconds.",
            "Make the export out of the initial 2 seconds plus the final 3 seconds.",
            "Take out from 1.5 to 3 seconds and connect the fragments.",
            "Export from 1 to 2 seconds and from 4 to 5 seconds together.",
        ):
            with self.subTest(text=text):
                reply = ws.edit(text, "original")
                self.assertEqual(reply["decision"]["reason"], "unsupported_disjoint_crop")
        blocked = ws.edit(
            "For the shorter copy, do not discard material prior to 1.8 seconds.", "original"
        )
        self.assertEqual(blocked["decision"]["reason"], "negated_edit")
        valid = ws.edit(
            "Replace from 1 to 3 seconds with a wave and do not change the rest.",
            "original",
            dispatch_only=True,
        )
        self.assertEqual(valid["status"], "dispatchable")
        self.assertTrue(valid["decision"]["plan"]["preserve_outside"])
        front = ws.edit(
            "Do not change the rest; replace from 1 to 3 seconds with a wave.",
            "original",
            dispatch_only=True,
        )
        self.assertEqual(front["status"], "dispatchable")
        guard_plus("Retain the final three seconds and throw away the beginning.")

    def test_stable_anchors_crop_and_end_contract(self):
        m = motion()
        literal, computed = 6.95, m.duration - 2.15
        self.assertEqual(anchor_frames(m, 0, literal, stable=True), (0, 348))
        self.assertEqual(anchor_frames(m, 0, computed, stable=True), (0, 348))
        self.assertEqual(anchor_frames(m, 0, 6.94999, stable=True), (0, 347))
        self.assertEqual(frame_interval(m, 0, literal, anchors=False), (0, 348))
        self.assertEqual(frame_interval(m, 0, 6.94 + 0.01, anchors=False), (0, 348))
        self.assertEqual(
            frame_interval(m, 0, math.nextafter(m.duration, math.inf), anchors=False), (0, 455)
        )
        self.assertEqual(frame_interval(m, 0, m.duration, anchors=True), (0, 454))
        with self.assertRaises(ValueError):
            frame_interval(m, 0, m.duration + 0.001, anchors=True)
        with self.assertRaises(ValueError):
            frame_interval(m, 6.945, 6.946, anchors=True)
        with self.assertRaises(ValueError):
            frame_interval(m, 6.941, 6.959, anchors=False)

    def test_executor_uses_same_intervals_and_supports_noninteger_fps(self):
        m = motion(30000 / 1001)
        a, b = 15 / m.fps, 22 / m.fps
        self.assertEqual(frame_interval(m, a, b, anchors=False), (15, 22))
        step = {
            "operation": "crop",
            "scope": {"start_s": math.nextafter(a, math.inf), "end_s": b},
            "parameters": {},
            "preserve_outside": False,
        }
        validate_plan(m, step, "Crop from 0.5 to 0.7 seconds.", PROFILES["E+"], {})
        edited, _ = Workspace.execute_direct(m, step, stable=True)
        np.testing.assert_array_equal(edited.qpos, m.qpos[15:22])
        m = motion()
        a = retime_interval(m, 2, 6.95, 0.8, stable=True)
        b = retime_interval(m, 2, m.duration - 2.15, 0.8, stable=True)
        np.testing.assert_array_equal(a.qpos, b.qpos)

    def test_labeled_absolute_bounds_do_not_become_suffix(self):
        m = motion()
        text = "Play faster in the segment starting at 1.2 and ending at 3.2 seconds."
        plan = {
            "operation": "retime",
            "scope": {"start_s": 1.2, "end_s": 3.2},
            "parameters": {"speed_factor": 1.2},
            "preserve_outside": False,
        }
        validate_plan(m, plan, text, PROFILES["E+"], {})
        plan["scope"]["end_s"] = 4
        with self.assertRaises(Rejected) as error:
            validate_plan(m, plan, text, PROFILES["E+"], {})
        self.assertEqual(error.exception.reason, "labeled_bounds_conflict")
