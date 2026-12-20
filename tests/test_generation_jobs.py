import time
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np

from trajectory import G1Trajectory
from webapp import MAX_EDITS, Workspace


class GenerationJobsTests(unittest.TestCase):
    instruction = "Replace the motion from 1 to 3 seconds with a short dance."

    def setUp(self):
        poses = np.zeros((455, 36))
        poses[:, 3] = 1
        self.motion = G1Trajectory(poses, 50)
        self.generator = Mock()
        with (patch("webapp.G1Trajectory.load", return_value=self.motion),
              patch("webapp.robot_geometry", return_value=({}, {}))):
            self.ws = Workspace(Path("source.npz"), Path("scene.xml"), Path("vendor"),
                                self.generator, decision_profile="E-final")

    def edit(self, instruction=None):
        return self.ws.edit(instruction or self.instruction, "original")

    def terminal(self, job):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with self.ws.lock:
                result = self.ws.jobs[job]
            if result["status"] != "pending":
                return result
            time.sleep(0.01)
        self.fail("Generation never reached a terminal state")

    def test_busy_and_duplicate_share_a_single_worker_slot(self):
        entered = Event()
        release = Event()

        def replace(*args, **kwargs):
            entered.set()
            if not release.wait(timeout=5):
                raise RuntimeError("Test did not release generation")
            return self.motion, {}

        self.generator.replace.side_effect = replace
        try:
            running = self.edit()
            self.assertTrue(entered.wait(timeout=5))
            duplicate = self.edit()
            self.assertEqual(running["job"], duplicate["job"])
            for _ in range(3):
                rejected = self.edit("Replace the motion from 2 to 4 seconds with a bow.")
                self.assertEqual(rejected["status"], "busy")
                self.assertEqual(rejected["decision"]["reason"], "kimodo_busy")
                self.assertFalse(rejected["decision"]["stages"]["kimodo_dispatched"])
            self.assertEqual(len(self.ws.jobs), 1)
            self.generator.replace.assert_called_once()
        finally:
            release.set()
        self.assertEqual(self.terminal(running["job"])["status"], "completed")

    def test_expected_and_unexpected_job_errors_release_the_slot(self):
        self.generator.replace.side_effect = [ValueError("invalid pose"), KeyError("missing"),
                                              (self.motion, {})]
        failed = self.terminal(self.edit()["job"])
        self.assertIn("invalid pose", failed["message"])
        with self.assertLogs("webapp", level="ERROR"):
            failed = self.terminal(self.edit()["job"])
        self.assertEqual(failed["status"], "generation_failed")
        self.assertEqual(failed["decision"]["reason"], "kimodo_generation_failed")
        self.assertEqual(self.terminal(self.edit()["job"])["status"], "completed")

    def test_failed_thread_launch_releases_the_slot(self):
        with patch("webapp.Thread") as thread, self.assertLogs("webapp", level="ERROR"):
            thread.return_value.start.side_effect = RuntimeError("thread launch failed")
            failure = self.edit()
        self.assertEqual(failure["status"], "generation_failed")
        self.assertEqual(failure["decision"]["reason"], "kimodo_launch_failed")
        self.assertFalse(failure["decision"]["stages"]["kimodo_dispatched"])
        self.assertEqual(self.ws.jobs, {})
        self.generator.replace.return_value = (self.motion, {})
        self.assertEqual(self.terminal(self.edit()["job"])["status"], "completed")

    def test_job_history_is_bounded(self):
        self.ws.jobs.update({str(index): {"status": "completed"} for index in range(MAX_EDITS)})
        self.generator.replace.return_value = (self.motion, {})
        self.terminal(self.edit()["job"])
        self.assertEqual(len(self.ws.jobs), MAX_EDITS)
        self.assertNotIn("0", self.ws.jobs)
