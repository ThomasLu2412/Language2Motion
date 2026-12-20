"""Deterministic contract tests independent of model weights or the Kimodo worker."""

import unittest

import numpy as np

from edit_contract_final import crop_set, merge, split_preservation
from edit_decision import PROFILES, Rejected, guard_grounded, validate_plan
from motion_ops import anchor_frames, retime_interval
from trajectory import G1Trajectory
from webapp import Workspace


class FinalContractTests(unittest.TestCase):
    def setUp(self):
        q = np.zeros((455, 36))
        q[:, 0] = np.arange(len(q)) / 50
        q[:, 3] = 1.0
        self.motion = G1Trajectory(q, 50)

    def test_grounded_set_arithmetic(self):
        self.assertEqual(crop_set("Delete from 0 to 2 seconds.", 9.1).intervals, ((2.0, 9.1),))
        self.assertEqual(
            crop_set("Keep from 1 to 2 seconds and from 2 to 4 seconds.", 9.1).intervals,
            ((1.0, 4.0),),
        )
        self.assertEqual(
            crop_set(
                "Remove the interior between 0.85 and 4.25 seconds and save both remaining sides together.",
                9.1,
            ).intervals,
            ((0.0, 0.85), (4.25, 9.1)),
        )
        self.assertEqual(
            crop_set("Export the first 2 seconds and the last 3 seconds.", 9.1).intervals,
            ((0.0, 2.0), (6.1, 9.1)),
        )
        self.assertEqual(
            crop_set(
                "Keep between 1 and 2 seconds together with from 4 to 5 seconds.", 9.1
            ).intervals,
            ((1.0, 2.0), (4.0, 5.0)),
        )
        self.assertEqual(merge([(3.0, 5.0), (1.0, 3.0)]), ((1.0, 5.0),))
        self.assertIsNone(
            crop_set("Shear off the first 1.2 seconds and retain everything else.", 9.1)
        )

    def test_unsupported_set_and_legal_replacement_idiom(self):
        with self.assertRaises(Rejected) as error:
            guard_grounded("Remove between 1 and 2 seconds and save both parts.", 9.1)
        self.assertEqual(error.exception.reason, "unsupported_disjoint_crop")
        with self.assertRaises(Rejected) as error:
            guard_grounded("Join a bit from the opening and some from the ending.", 9.1)
        self.assertEqual(error.exception.reason, "set_relation_unclear")
        guard_grounded(
            "In the part between 1.65 and 5 seconds, drop in one forward hop followed by steady walking.",
            9.1,
        )

    def test_direction_and_named_endpoint_validation(self):
        wrong = {
            "operation": "retime",
            "scope": {"start_s": 2.05, "end_s": 3.55},
            "parameters": {"speed_factor": 1 / 1.16},
            "preserve_outside": True,
        }
        text = "Between 2.05 and 3.55 seconds, trim the time by 16%, preserving everything outside."
        with self.assertRaises(Rejected) as error:
            validate_plan(self.motion, wrong, text, PROFILES["E-final"], {})
        self.assertEqual(error.exception.reason, "grounded_speed_direction_conflict")
        wrong["parameters"]["speed_factor"] = 1 / 0.84
        validate_plan(self.motion, wrong, text, PROFILES["E-final"], {})
        crop = {
            "operation": "crop",
            "scope": {"start_s": 2.2, "end_s": 9.1},
            "parameters": {},
            "preserve_outside": False,
        }
        text = "End the export at 2.2 seconds, including all the footage that leads up to it."
        with self.assertRaises(Rejected) as error:
            validate_plan(self.motion, crop, text, PROFILES["E-final"], {})
        self.assertEqual(error.exception.reason, "grounded_scope_conflict")

    def test_replacement_and_negation_do_not_bind_target_or_outside_clause(self):
        text = "After the 1.6-second mark, replace the movement with turning the torso right while moving sideways but leave all other footage alone."
        wrong = {
            "operation": "replace",
            "scope": {"start_s": 0.0, "end_s": 1.6},
            "parameters": {"prompt": "turning the torso right while moving sideways"},
            "preserve_outside": True,
        }
        with self.assertRaises(Rejected) as error:
            validate_plan(self.motion, wrong, text, PROFILES["E-final"], {})
        self.assertEqual(error.exception.reason, "grounded_scope_conflict")
        wrong["scope"] = {"start_s": 1.6, "end_s": 9.1}
        validate_plan(self.motion, wrong, text, PROFILES["E-final"], {})
        with self.assertRaises(Rejected) as error:
            guard_grounded("For footage prior to 4.85 seconds don't slow playback by 27%.", 9.1)
        self.assertEqual(error.exception.reason, "negated_edit")
        for sentence in (
            "Replace from 1 to 3 seconds with a wave and do not change the rest.",
            "Replace from 1 to 3 seconds with a wave, with all other footage preserved.",
        ):
            self.assertEqual(
                split_preservation(sentence),
                ("Replace from 1 to 3 seconds with a wave", True, False),
            )

    def test_frame_only_isolated_from_semantics_and_uses_real_executors(self):
        frame_policy = PROFILES["E-frames"]
        self.assertFalse(frame_policy.revised_contract)
        self.assertFalse(PROFILES["E-semantics"].stable_frames)
        self.assertTrue(frame_policy.stable_frames)
        m = self.motion
        literal, computed = 6.95, m.duration - 2.15
        self.assertNotEqual(anchor_frames(m, 1, literal), anchor_frames(m, 1, computed))
        self.assertEqual(
            anchor_frames(m, 1, literal, stable=True), anchor_frames(m, 1, computed, stable=True)
        )
        np.testing.assert_array_equal(
            retime_interval(m, 1, literal, 1.2, stable=True).qpos,
            retime_interval(m, 1, computed, 1.2, stable=True).qpos,
        )
        req = {
            "operation": "crop",
            "scope": {"start_s": 0.0, "end_s": m.duration},
            "parameters": {},
            "preserve_outside": False,
        }
        crop, _ = Workspace.execute_direct(m, req, stable=frame_policy.stable_frames)
        np.testing.assert_array_equal(crop.qpos, m.qpos)
