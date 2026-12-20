import json
from pathlib import Path
import unittest

from nlp import ground_intent, interpret, parse_intent


CONTEXT_FILE = Path(__file__).resolve().parents[1] / "examples" / "nlp_context.json"


class EnglishEditTests(unittest.TestCase):
    def setUp(self):
        self.context = json.loads(CONTEXT_FILE.read_text(encoding="utf-8"))

    def grounded(self, text):
        result = interpret(text, self.context)
        self.assertEqual(result["status"], "grounded", result)
        return result["plan"]

    def test_equivalent_speed_requests_resolve_to_same_plan(self):
        expected = {
            "operation": "retime",
            "scope": {"start_s": 1.4, "end_s": 3.0},
            "parameters": {"speed_factor": 0.8},
        }
        for text in (
            "Slow this section down by 20%",
            "Reduce the speed by 20 percent from 1.4 to 3 seconds",
            "Make the current selection 20% slower",
            "Set playback speed to 0.8x between 1.4 and 3 seconds",
        ):
            with self.subTest(text=text):
                self.assertEqual(self.grounded(text)["steps"], [expected])

    def test_duration_change_uses_inverse_speed_ratio(self):
        plan = self.grounded("Make this clip 20% longer")
        self.assertAlmostEqual(plan["steps"][0]["parameters"]["speed_factor"], 1 / 1.2)
        self.assertEqual(plan["steps"][0]["scope"], {"start_s": 0, "end_s": 9.1})

    def test_pose_offsets_and_spatial_relations_are_distinct(self):
        offset = self.grounded("Raise the left hand by 5 centimeters during the wave")["steps"][0]
        self.assertEqual(offset["scope"], {"start_s": 2.0, "end_s": 3.2})
        self.assertEqual(offset["parameters"]["delta_m"], 0.05)
        relation = self.grounded("Lift the left hand above the right shoulder during the wave")
        self.assertEqual(relation["steps"][0]["parameters"], {
            "kind": "relation", "body_part": "left_hand", "relation": "above",
            "landmark": "right_shoulder",
        })

    def test_target_and_preservation_stay_in_grounded_plan(self):
        plan = self.grounded("After the second footfall, walk to B and keep the prefix unchanged")
        self.assertEqual(plan["steps"][0]["scope"], {"start_s": 2.4, "end_s": 9.1})
        self.assertEqual(plan["steps"][0]["parameters"], {
            "kind": "destination", "target": "B", "position_m": [1.5, 0.3, 0.0], "frame": "world",
        })
        self.assertEqual(plan["preserve"][0]["scope"], "before_edits")
        toward = self.grounded("After the second footfall, head toward B")["steps"][0]
        self.assertEqual(toward["parameters"]["kind"], "toward_target")

    def test_order_and_source_version(self):
        plan = self.grounded(
            "On the previous version, crop from 1 to 2 seconds "
            "then turn right 30 degrees after 4 seconds"
        )
        self.assertEqual(plan["source_version"], "demo-g1-previous")
        self.assertEqual([step["operation"] for step in plan["steps"]], ["crop", "replan"])
        self.assertEqual(plan["steps"][1]["scope"], {"start_s": 4, "end_s": 8})
        self.assertEqual(plan["steps"][1]["parameters"]["yaw_delta_deg"], -30)

    def test_targeted_clarification_keeps_known_intent(self):
        cases = {
            "Slow this section down a little": ("retime", "amount"),
            "Raise the left hand slightly during the wave": ("pose", "amount"),
            "Raise a flag then turn left 30 degrees after 2 seconds": ("replan", "instruction"),
            "Raise the left hand above the shoulder during the wave": ("pose", "landmark"),
            "After the footfall, walk to B": ("replan", "event"),
            "After the second footfall, walk to C": ("replan", "target"),
            "Slow this section down by 20% from 2 to 4 seconds": ("retime", "scope"),
        }
        for text, (operation, field) in cases.items():
            with self.subTest(text=text):
                result = interpret(text, self.context)
                expected = "unsupported" if field == "instruction" else "needs_clarification"
                self.assertEqual(result["status"], expected)
                self.assertEqual(result["intent"]["steps"][0]["operation"], operation)
                self.assertEqual(result["issues"][0]["field"], field)
                self.assertIsNone(result["plan"])

    def test_missing_annotations_and_out_of_range_edits(self):
        del self.context["versions"]["demo-g1"]["events"]
        result = interpret("Raise the left hand 5 cm during the wave", self.context)
        self.assertEqual(result["intent"]["steps"][0]["scope"]["name"], "wave")
        self.assertEqual(result["issues"][0]["kind"], "unresolved")
        self.assertIsNone(result["plan"])
        result = interpret("Crop from 2 to 10 seconds", self.context)
        self.assertEqual(result["status"], "invalid")
        self.assertIsNone(result["plan"])

    def test_negation_and_invalid_factors_do_not_produce_plans(self):
        self.assertEqual(interpret("Don't crop from 1 to 2 seconds", self.context)["status"], "unsupported")
        self.assertEqual(interpret("Slow this section down by 100%", self.context)["status"], "invalid")

    def test_parsing_and_grounding_can_run_independently(self):
        intent, issues = parse_intent("Walk to B after the second footfall")
        self.assertEqual(issues, [])
        self.assertEqual(ground_intent(intent, {})["status"], "needs_clarification")
        self.assertEqual(ground_intent(intent, self.context)["status"], "grounded")


if __name__ == "__main__":
    unittest.main()
