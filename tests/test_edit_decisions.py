import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from edit_decision import PROFILES, Rejected, fallback_allowed, request_guard, selected_interval
from hierarchical_nlp import INTENTS, SCOPES, TAGS, Semantics
from nlp import interpret
from structured_nlp import AXES, DIRECTIONS, STATUSES, best_span, decode_plan
from trajectory import G1Trajectory
from webapp import Workspace


class SelectionTests(unittest.TestCase):
    def workspace(self, profile="E", parser=None):
        qpos = np.zeros((455, 36))
        qpos[:, 3] = 1
        with (patch("webapp.G1Trajectory.load", return_value=G1Trajectory(qpos, 50)),
              patch("webapp.robot_geometry", return_value=({}, {}))):
            return Workspace(Path("input.npz"), Path("scene.xml"), Path("vendor"), object(), parser, profile)

    def selection(self, ws, start=1.4, end=3.0, version="original"):
        return {"version": version, "epoch": ws.selection_epoch, "start_s": start, "end_s": end}

    def test_selection_version_or_session_expiry(self):
        ws = self.workspace()
        for selected in (self.selection(ws, version="old"), {**self.selection(ws), "epoch": "old"}):
            result = ws.edit("Crop this section.", "original", selected)
            self.assertEqual(result["decision"]["reason"], "selection_expired")
            self.assertEqual(result["status"], "needs_clarification")

    def test_missing_invalid_and_valid_selection(self):
        ws = self.workspace()
        missing = ws.edit("Crop this section.", "original")
        self.assertEqual(missing["decision"]["reason"], "selection_missing")
        invalid = ws.edit("Crop this section.", "original", self.selection(ws, start=4))
        self.assertEqual(invalid["decision"]["reason"], "selection_invalid")
        valid = ws.edit("Crop this section.", "original", self.selection(ws))
        self.assertEqual(valid["status"], "completed")
        self.assertEqual(len(valid["track"]["qpos"]), 80)
        old = ws.edit("Crop this section.", valid["track"]["id"], self.selection(ws))
        self.assertEqual(old["decision"]["reason"], "selection_expired")

    def test_bad_numeric_payload_does_not_crash(self):
        for value in (False, 10**500, float("nan"), "1.4"):
            result = selected_interval({"version": "original", "epoch": "here",
                                        "start_s": value, "end_s": 3}, "original", "here", 9.1)
            self.assertEqual(result, (None, "selection_invalid"))

    def test_dispatch_and_validation_are_separate(self):
        ws = self.workspace()
        result = ws.edit("Replace the motion from 1 to 2 seconds with a hop.", "original", dispatch_only=True)
        self.assertEqual(result["status"], "dispatchable")
        self.assertEqual(result["decision"]["stages"], {
            "parsed": True, "validated": True, "direct_completed": False,
            "kimodo_dispatchable": True, "kimodo_dispatched": False, "kimodo_completed": False,
        })
        short = ws.edit("Replace the motion from 1 to 1.1 seconds with a hop.", "original", dispatch_only=True)
        self.assertEqual(short["decision"]["reason"], "replacement_length")
        self.assertFalse(short["decision"]["stages"]["validated"])

    def test_selected_plan_cannot_expand_to_another_range(self):
        class Parser:
            parser_name = "structured"
            def predict(self, text, motion, **kwargs):
                return {"operation": "crop", "scope": {"start_s": 0.0, "end_s": 9.1},
                        "parameters": {}, "preserve_outside": False}, Semantics("crop", "whole", "", {})

        ws = self.workspace(parser=Parser())
        result = ws.edit("Export the marked passage on its own.", "original", self.selection(ws))
        self.assertEqual(result["decision"]["reason"], "selection_scope_conflict")


class GateTests(unittest.TestCase):
    def test_replacement_internal_sequence_is_one_edit(self):
        request_guard("Replace the motion from 1 to 3 seconds with a wave then a step.",
                      routing=True, validation=True)
        request_guard("Retain the final three seconds and throw away the beginning.",
                      routing=True, validation=True)

    def test_true_multiple_edits_are_rejected_even_with_recognizable_first_clause(self):
        for text in (
            "Replace the motion from 1 to 3 seconds with a wave then crop the last second.",
            "Retain the last two seconds and make the final second 10% faster.",
            "Keep only the last four seconds then crop the first second and discard the rest.",
        ):
            with self.subTest(text=text), self.assertRaises(Rejected) as ctx:
                request_guard(text, routing=True, validation=True)
            self.assertEqual(ctx.exception.reason, "multiple_edits")

    def test_scope_ambiguity_on_rule_and_neural_replacement(self):
        for text in (
            "Replace the entire motion with a wave whenever it seems natural.",
            "Swap the motion for a small bow whenever it looks right.",
        ):
            with self.subTest(text=text), self.assertRaises(Rejected) as ctx:
                request_guard(text, routing=True, validation=True)
            self.assertEqual(ctx.exception.reason, "unresolved_timing")

    def test_real_scope_and_parameter_errors_are_not_neural_recovery_cases(self):
        context = {"current_version": "original", "versions": {"original": {"duration_s": 9.1}}}
        for text in ("Crop from 5 to 2 seconds.", "Slow down during the turn."):
            self.assertFalse(fallback_allowed(interpret(text, context), text, True))

    def test_new_keep_span_checks_numeric_overlap_and_nonlinguistic_fragment(self):
        logs = torch.zeros((3, len(TAGS))).tolist()
        groups = [([0], 0, 1), ([1], 2, 3), ([2], 4, 5)]
        for i in range(3):
            logs[i][TAGS.index("B-keep")] = i + 1
        self.assertEqual(best_span("6 x 7", groups, logs, "keep", excluded=[(2, 3)], evidence=True), "")
        self.assertEqual(best_span("6 x 7", groups, logs, "keep", excluded=[(0, 1), (4, 5)], evidence=True), "x")

    def test_whole_requires_positive_evidence_for_neural_replacement(self):
        def logits(labels, label):
            values = torch.zeros(len(labels))
            values[labels.index(label)] = 10
            return values

        for text, success in (("Swap the motion for a bow.", False),
                              ("Swap the entire motion for a bow.", True)):
            offsets = [(text.index("bow"), text.index("bow") + 3)]
            args = torch.zeros((1, len(TAGS)))
            args[0, TAGS.index("B-target")] = 10
            output = (logits(INTENTS, "replace"), args, logits(SCOPES, "whole"),
                      logits(AXES, "speed"), logits(DIRECTIONS, "increase"),
                      logits((False, True), False), logits(STATUSES, "ready"))
            result = decode_plan(text, offsets, output, {"duration_s": 9.1}, guarded=True)
            self.assertEqual(result is not None, success)


if __name__ == "__main__":
    unittest.main()
