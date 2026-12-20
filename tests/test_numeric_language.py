import unittest

from numeric_language import explicit_speed_factor
from structured_nlp import numeric_candidates


class NumericLanguageTests(unittest.TestCase):
    def test_compound_time_candidates_never_leave_a_partial_candidate(self):
        for text, expected in [
            ("a second and a half", "1.5"), ("four seconds and a half", "4.5"),
            ("second and a half", "1.5"), ("half a second", "0.5"), ("half one second", "0.5"),
            ("one and a half seconds", "one and a half"),
            ("two and a half seconds", "two and a half"),
        ]:
            with self.subTest(text=text):
                command = f"Keep the opening {text}."
                match, = numeric_candidates(command, compound_numbers=True)
                self.assertEqual(match.value, expected)
                self.assertEqual(command[match.start:match.end], text)

    def test_numeric_speed_grammar_requires_a_complete_request(self):
        for text, expected in [
            ("Slow down to 75% from 2 to 4 seconds", 0.75),
            ("Slow down by 75% from 2 to 4 seconds", 0.25),
            ("Reduce duration by one third throughout", 1.5),
            ("Play at half speed between 2 and 4 seconds", 0.5),
            ("Make it twice as fast throughout", 2.0),
            ("Slow down to 115% throughout", None),
            ("Don't play at half speed throughout", None),
            ("Play at half speed or twice as fast throughout", None),
            ("Play at half speed", None),
        ]:
            with self.subTest(text=text):
                observed = explicit_speed_factor(text)
                if expected is None:
                    self.assertIsNone(observed)
                else:
                    self.assertAlmostEqual(observed, expected)
