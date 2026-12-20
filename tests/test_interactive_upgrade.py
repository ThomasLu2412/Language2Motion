from pathlib import Path
from threading import Event
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from boundary import resolve_boundary
from motion_ops import blend_boundaries
from replacement_language import edge_replacement
from trajectory import G1Trajectory
from webapp import Workspace


def track(frames=455):
    qpos = np.zeros((frames, 36))
    qpos[:, 3] = 1
    qpos[:, 0] = np.arange(frames) / 1000
    return G1Trajectory(qpos, 50)


class BoundaryTests(unittest.TestCase):
    def test_auto_uses_actual_frame_neighbors(self):
        motion = track()
        for start, end, expected in [
            (1, 3, (True, True)), (0, 3, (False, True)), (1, 9.1, (True, False)),
            (0, 9.1, (False, False)), (.001, 9.08, (False, False)),
        ]:
            resolved = resolve_boundary(motion, start, end, "auto")
            self.assertEqual((resolved.preserve_start, resolved.preserve_end), expected)

    def test_free_endpoint_cannot_break_a_retained_segment(self):
        with self.assertRaisesRegex(ValueError, "end touches"):
            resolve_boundary(track(), 0, 3, "free")
        self.assertTrue(resolve_boundary(track(), 0, 3, "both").preserve_start)

    def test_one_sided_blend_preserves_the_free_end_verbatim(self):
        source = track(101).qpos
        generated = source.copy()
        generated[:, 2] += .2
        generated[:, 7:] += .7
        generated[:, 3:7] = Rotation.from_rotvec([0, 0, .5]).as_quat(scalar_first=True)
        for start, end in [(True, False), (False, True), (True, True), (False, False)]:
            result = blend_boundaries(source, generated, 50, preserve_start=start, preserve_end=end)
            np.testing.assert_allclose(np.linalg.norm(result[:, 3:7], axis=1), 1)
            for index, fixed in ((0, start), (-1, end)):
                np.testing.assert_array_equal(result[index], (source if fixed else generated)[index])

    def test_ending_language_uses_valid_tail_selection_or_documented_default(self):
        self.assertEqual(edge_replacement("Make the robot sit down at the end.", 9.1)[:2], (6.1, 9.1))
        self.assertEqual(edge_replacement("Make the robot sit down at the end.", 9.1, (8, 9.1))[:2], (8, 9.1))
        self.assertEqual(edge_replacement("Replace the first 2 seconds with a wave.", 9.1)[:2], (0, 2))


class HistoriesTests(unittest.TestCase):
    def setUp(self):
        self.generator = Mock()
        catalog = Mock(default_id="A", entries={"A": {"name": "A"}})
        catalog.load.side_effect = lambda key: track(300)
        with (patch("webapp.G1Trajectory.load", return_value=track()),
              patch("webapp.robot_geometry", return_value=({}, {}))):
            self.ws = Workspace(Path("A.npz"), Path("scene.xml"), Path("vendor"), self.generator,
                                decision_profile="Interactive", catalog=catalog)

    def test_branches_and_selection_epoch_are_source_specific(self):
        a0, b0 = (self.ws.view(motion, "original") for motion in ("A", "B"))
        self.assertNotEqual(a0["selection_epoch"], b0["selection_epoch"])
        first = self.ws.edit("Crop from 1 to 7 seconds.", "original", motion_id="A")["track"]
        second = self.ws.edit("Crop from 0 to 2 seconds.", first["id"], motion_id="A")["track"]
        third = self.ws.edit("Crop from 2 to 5 seconds.", "original", motion_id="A")["track"]
        fourth = self.ws.edit("Crop from 1 to 3 seconds.", first["id"], motion_id="A")["track"]
        b_first = self.ws.edit("Crop from 1 to 3 seconds.", "original", motion_id="B")["track"]
        self.assertEqual([v["parent_number"] for v in (first, second, third, fourth)], [0, 1, 0, 1])
        self.assertEqual([v["number"] for v in (first, second, third, fourth, b_first)], [1, 2, 3, 4, 1])
        self.assertEqual(self.ws.view("A", fourth["id"])["track"]["qpos"], first["qpos"][50:150])
        self.assertEqual(self.ws.edit("Crop this section.", "original", {
            "version": "original", "epoch": a0["selection_epoch"], "start_s": 1, "end_s": 2,
        }, motion_id="B")["decision"]["reason"], "selection_expired")

    def test_pending_source_is_pinned_and_result_keeps_its_parent(self):
        release = Event()

        def replace(source, *args, **kwargs):
            if not release.wait(timeout=5):
                raise RuntimeError("Test timed out")
            return source, {}

        self.generator.replace.side_effect = replace
        parent = self.ws.edit("Crop from 0 to 4 seconds.", "original", motion_id="B")["track"]
        response = self.ws.edit("Replace the last 2 seconds with a bow.", parent["id"], motion_id="B",
                                boundary_mode="auto")
        try:
            self.assertEqual(response["status"], "pending")
            for i in range(10):
                self.ws.view(f"other-{i}", "original")
            self.assertEqual(len(self.ws.histories), 8)
            self.assertIn(parent["id"], self.ws.histories["B"].versions)
        finally:
            release.set()
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            result = self.ws.jobs[response["job"]]
            if result["status"] == "completed":
                self.assertEqual(result["track"]["parent"], parent["id"])
                self.assertEqual(result["track"]["motion_id"], "B")
                return
            time.sleep(.01)
        self.fail("Pending generation never completed")
