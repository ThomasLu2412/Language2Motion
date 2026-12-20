import re
import unittest

import torch

from hierarchical_nlp import INTENTS, SCOPES, TAGS
from structured_nlp import AXES, DIRECTIONS, STATUSES, decode_plan, numeric_candidates


class StructuredDecodingTests(unittest.TestCase):
    def setUp(self):
        self.motion = {"duration_s": 9.1}

    def decode(self, text, tags, intent, scope, status="ready", remove=False, axis="speed", direction="increase"):
        offsets = [m.span() for m in re.finditer(r"\w+|[^\w\s]", text)]
        token_logits = torch.zeros((len(offsets), len(TAGS)))
        for index, (start, stop) in enumerate(offsets):
            tag = tags.get(text[start:stop], "O")
            token_logits[index, TAGS.index(tag)] = 9

        def choice(values, value):
            logits = torch.zeros(len(values))
            logits[values.index(value)] = 9
            return logits

        return decode_plan(text, offsets, (
            choice(INTENTS, intent), token_logits, choice(SCOPES, scope),
            choice(AXES, axis), choice(DIRECTIONS, direction),
            choice((False, True), remove), choice(STATUSES, status),
        ), self.motion)

    def test_decimal_is_recovered_from_original_complete_span(self):
        result = self.decode(
            "Extract from 0.75 to 2.4 seconds.",
            {"0": "B-start", "75": "I-start", "2": "B-end", "4": "I-end"},
            "crop", "absolute",
        )
        self.assertEqual(result[0]["scope"], {"start_s": 0.75, "end_s": 2.4})

    def test_discard_scope_uses_complement(self):
        result = self.decode("Discard everything after 5 seconds.",
                             {"5": "B-length"}, "crop", "after", remove=True)
        self.assertEqual(result[0]["scope"], {"start_s": 0.0, "end_s": 5.0})

    def test_incomplete_request_cannot_fall_through_to_crop(self):
        self.assertIsNone(self.decode("Slow down the first 2 seconds.", {"2": "B-length"},
                                      "crop", "prefix", status="incomplete"))

    def test_unit_and_fraction_are_one_candidate(self):
        numbers = numeric_candidates("Play two and a half seconds at 0.75 times the rate.")
        self.assertEqual([(n.value, n.unit) for n in numbers],
                         [("two and a half", "seconds"), ("0.75", "times")])


if __name__ == "__main__":
    unittest.main()
