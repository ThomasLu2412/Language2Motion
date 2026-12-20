"""Unambiguous prefix/suffix and simple ending instructions."""
import re

from hierarchical_nlp import number
from nlp import SECONDS

EDGE_REPLACE = re.compile(
    rf"replace (?:the )?(?P<edge>first|last) (?P<length>[\w .+-]+?)\s*{SECONDS}"
    r" (?:of (?:the )?(?:motion|clip) )?with (?P<target>.+)", re.I
)
CHANGE_END = re.compile(
    r"change (?:the )?(?:ending|end) so that (?:the )?(?:person|robot|g1) (?P<target>.+)", re.I
)
MAKE_END = re.compile(
    r"make (?:the )?(?:person|robot|g1) (?P<target>.+) at (?:the )?end", re.I
)


def edge_replacement(text, duration, selection=None):
    clean = text.strip().rstrip(".!?")
    if match := EDGE_REPLACE.fullmatch(clean):
        length = number(match["length"])
        start, end = (0, length) if match["edge"].lower() == "first" else (duration - length, duration)
        return start, end, match["target"], "explicit_edge"
    if match := CHANGE_END.fullmatch(clean) or MAKE_END.fullmatch(clean):
        if selection and abs(selection[1] - duration) <= 1e-8:
            return *selection, match["target"], "end_selection"
        return max(0, duration - 3), duration, match["target"], "default_last_three_seconds"
    return None
