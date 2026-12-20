import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from generation import DEMO_INSTRUCTION, DEMO_PROMPT, replacement_request
from motion_ops import blend_boundaries, retime_interval
from trajectory import G1Trajectory


class MotionOperationsTests(unittest.TestCase):
    def setUp(self):
        qpos = np.zeros((455, 36))
        qpos[:, 0] = np.arange(455) / 50
        angles = (np.arange(455) / 455)[:, None]
        qpos[:, 3:7] = Rotation.from_euler("z", angles).as_quat()[:, [3, 0, 1, 2]]
        qpos[:, 7] = np.sin(np.arange(455) / 30)
        self.motion = G1Trajectory(qpos, 50)

    def test_slow_interval_preserves_source_poses_before_and_after(self):
        slower = retime_interval(self.motion, 2, 4, .8)
        self.assertEqual((len(slower.qpos), slower.duration, slower.fps), (480, 9.6, 50))
        np.testing.assert_array_equal(slower.qpos[:101], self.motion.qpos[:101])
        np.testing.assert_array_equal(slower.qpos[225:], self.motion.qpos[200:])
        step = np.diff(slower.qpos[99:103, 0])
        self.assertLess(abs(step[0] - step[1]), 0.001)

    def test_speed_up_keeps_suffix(self):
        faster = retime_interval(self.motion, 2, 4, 1.25)
        self.assertEqual(len(faster.qpos), 435)
        np.testing.assert_array_equal(faster.qpos[180:], self.motion.qpos[200:])

    def test_boundary_blend_keeps_both_anchors_and_generated_center(self):
        source = self.motion.qpos[100:251]
        generated = source.copy()
        generated[:, 7] += 0.5
        edited = blend_boundaries(source, generated, self.motion.fps)
        np.testing.assert_array_equal(edited[[0, -1]], source[[0, -1]])
        np.testing.assert_allclose(edited[15:-15], generated[15:-15])

    def test_replacement_extracts_bounds_and_free_text(self):
        self.assertEqual(replacement_request(DEMO_INSTRUCTION + "."), (2, 5, DEMO_PROMPT))
        self.assertIsNone(replacement_request("Crop from 2 to 5 seconds"))
        with self.assertRaisesRegex(ValueError, "start time"):
            replacement_request("Replace the motion with a wave")


if __name__ == "__main__":
    unittest.main()
