"""Characterizations of three independent E issues. The execution contract stays frozen."""

import unittest

import numpy as np

from edit_decision import ADDITIONAL_EDIT, PROFILES, Rejected, request_guard, validate_plan
from motion_ops import anchor_frames
from trajectory import G1Trajectory


class FrozenEngineeringIssues(unittest.TestCase):
    def setUp(self):
        poses = np.zeros((455, 36))
        poses[:, 3] = 1
        self.motion = G1Trajectory(poses, 50)

    def test_temporal_preface_is_currently_counted_as_another_edit(self):
        text = "In the part between 1.65 and 5 seconds, drop in one forward hop followed by steady walking."
        self.assertEqual([m["verb"] for m in ADDITIONAL_EDIT.finditer(text)], ["drop"])
        with self.assertRaises(Rejected) as error:
            request_guard(text, routing=True, validation=True)
        self.assertEqual(error.exception.reason, "multiple_edits")
        request_guard(
            "Drop in one forward hop followed by steady walking between 1.65 and 5 seconds.",
            routing=True,
            validation=True,
        )

    def test_disjoint_export_can_currently_pass_with_only_one_interval(self):
        text = "Export a single clip made of the first 1.45 seconds and the last 2.3 seconds."
        plan = {
            "operation": "crop",
            "scope": {"start_s": 0.0, "end_s": 2.3},
            "parameters": {},
            "preserve_outside": False,
        }
        trace = {}
        request_guard(text, routing=True, validation=True)
        validate_plan(self.motion, plan, text, PROFILES["E"], trace)
        self.assertIsNone(trace["scope_side_evidence"])
        with self.assertRaises(Rejected) as error:
            validate_plan(
                self.motion,
                plan,
                "Combine the first 1.45 seconds and the last 2.3 seconds.",
                PROFILES["E"],
                {},
            )
        self.assertEqual(error.exception.reason, "unsupported_disjoint_crop")

    def test_half_frame_rounding_can_currently_depend_on_float_arithmetic(self):
        literal = 6.95
        computed = self.motion.duration - 2.15
        self.assertAlmostEqual(literal, computed)
        self.assertEqual(anchor_frames(self.motion, 0.0, literal)[1], 348)
        self.assertEqual(anchor_frames(self.motion, 0.0, computed)[1], 347)
