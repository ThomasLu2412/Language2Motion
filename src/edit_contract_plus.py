"""E+ request boundaries and stable frame conversion for single-interval edits."""

import math
import re
import unicodedata


PREFACE = re.compile(
    r"^(?:(?:please|for (?:review|export|delivery))\s+)?"
    r"(?:(?:in|for|during|at|over) (?:the )?(?:part |interval |segment |stretch |span |material )?"
    r"(?:between |from |before |after )?|from |between |before |after |past |up to )"
    r"[^,;.!?]*(?:\d|seconds?|selection|highlighted|selected)[^,;!?]*$",
    re.I,
)
DISCOURSE_PREFACE = re.compile(r"^(?:for (?:review|export|delivery)|for the deliverable)$", re.I)
EDIT_NEGATION = re.compile(
    r"\b(?:do\s+not|don['’]t|never|must\s+not|should\s+not|shouldn['’]t)\s+"
    r"(?:actually\s+|ever\s+)?",
    re.I,
)
OUTSIDE_NEGATION = re.compile(
    r"^(?:change|edit|touch|modify|alter)\s+(?:the )?"
    r"(?:rest|remainder|surrounding|remaining|everything (?:else|outside)|all (?:the )?other\b|"
    r"(?:motion|footage|material) outside)\b",
    re.I,
)
EDGE = re.compile(
    r"\b(?:(?P<leading>first|front|leading|opening|initial|starting|beginning|before|prior to)|"
    r"(?P<trailing>last|back|trailing|closing|final|ending|after|past))\b",
    re.I,
)
JOIN_WORDS = re.compile(r"\b(?:and|plus|as well as|together with|followed by)\b", re.I)
ASSEMBLY = re.compile(r"\b(?:join|stitch|concatenate|combine|splice|merge|connect)\b", re.I)
CLAUSE = re.compile(r"\s*(?:[;,.]\s*|\b(?:but|and|while)\s+)", re.I)
BOUND_ROLE = re.compile(
    r"\b(?:(?P<start>starts?|starting|begins?|beginning)|(?P<end>ends?|ending|stops?|stopping))\s+at\s+",
    re.I,
)


def paired_bounds(text):
    """Read two explicitly labeled endpoints before applying one-sided heuristics."""
    from hierarchical_nlp import number
    from structured_nlp import numeric_candidates

    candidates = {n.start: n for n in numeric_candidates(text) if not n.amount}
    bounds = {}
    for label in BOUND_ROLE.finditer(text):
        candidate = candidates.get(label.end())
        if candidate is None or label.lastgroup in bounds:
            return None
        bounds[label.lastgroup] = number(candidate.value)
    return (bounds["start"], bounds["end"]) if len(bounds) == 2 else None


def outside_constraint(text):
    """Extract an explicit negative preservation clause adjacent to an edit."""
    for negation in EDIT_NEGATION.finditer(text):
        if not OUTSIDE_NEGATION.match(text[negation.end() :]):
            continue
        prefix = text[: negation.start()].strip()
        tail = text[negation.end() :].rstrip(".!? ")
        if (
            prefix
            and re.search(r"(?:[;,\.]|\b(?:and|but|while))$", prefix, re.I)
            and not re.search(r"[;,.!?]|\b(?:and|then)\b", tail, re.I)
        ):
            return re.sub(r"(?:[;,\.]|\b(?:and|but|while))$", "", prefix, flags=re.I).rstrip(), True
        if not prefix:
            adjacent = CLAUSE.search(text, negation.end())
            if adjacent and text[adjacent.end() :].strip():
                return text[adjacent.end() :].strip(), True
    return text, False


def request_shape(text):
    """Classify syntactically explicit unsupported edits before any plan is issued."""
    from edit_decision import EDIT_VERB
    from nlp import INTERVAL
    from structured_nlp import numeric_candidates

    text = " ".join(unicodedata.normalize("NFKC", text).split())
    edit = re.compile(
        rf"\b(?:{EDIT_VERB}|keep|retain|save|export|edit|change|alter|touch|modify|put in|insert)\b",
        re.I,
    )
    for negation in EDIT_NEGATION.finditer(text):
        after = text[negation.end() :]
        if edit.match(after) and not OUTSIDE_NEGATION.search(after):
            return "negated_edit"
    sides = []
    candidates = numeric_candidates(text)
    for edge in EDGE.finditer(text):
        for candidate in candidates:
            if (
                not candidate.amount
                and 0 <= candidate.start - edge.end() <= 6
                and re.fullmatch(r"\s*(?:the\s+)?", text[edge.end() : candidate.start], re.I)
            ):
                sides.append((edge.lastgroup, edge.start(), candidate.end))
                break
    if any(
        a != b and JOIN_WORDS.search(text[stop:start]) and not edit.search(text[stop:start])
        for a, _, stop in sides
        for b, start, _ in sides
        if stop < start
    ):
        return "unsupported_disjoint_crop"
    if len(tuple(INTERVAL.finditer(text))) > 1 and JOIN_WORDS.search(text):
        return "unsupported_disjoint_crop"
    if (
        ASSEMBLY.search(text)
        and (sides or INTERVAL.search(text))
        and (
            len(sides) >= 2
            or re.search(r"\b(?:pieces|fragments|both|what is left|what remains)\b", text, re.I)
        )
    ):
        return "unsupported_disjoint_crop"
    return None


def multiple_edits(text):
    from edit_decision import ADDITIONAL_EDIT, EDIT_VERB, single_complementary_crop

    if single_complementary_crop(text):
        # The original guard only exempted one attached complement.
        return len(list(ADDITIONAL_EDIT.finditer(text))) > 1
    extra = re.compile(
        rf"(?:[,;.]\s*|\band\s+)(?:also|subsequently|after that)\s+(?P<verb>{EDIT_VERB})\b", re.I
    )
    if extra.search(text):
        return True
    prior_action = re.compile(rf"\b(?:{EDIT_VERB}|keep|retain|save|export|insert|put in)\b", re.I)
    for match in ADDITIONAL_EDIT.finditer(text):
        prefix = text[: match.start()].strip()
        if not prior_action.search(prefix) and (
            PREFACE.fullmatch(prefix) or DISCOURSE_PREFACE.fullmatch(prefix)
        ):
            continue
        if re.search(r"\b(?:replace|swap|substitute)\b[^.!?;]+\b(?:with|for)\b", prefix, re.I):
            cue = match["verb"]
            # An explicit action sequence inside the replacement description
            # has no new source interval or editor-specific command.
            tail = text[match.end() :]
            if (
                re.fullmatch(r"(?:lift|raise|move|lower|walk|go|head)\b.+", cue, re.I)
                and re.fullmatch(r"\s*then\s*", text[match.start() : match.start("verb")], re.I)
                and not EDGE.search(tail)
                and not re.search(r"\b(?:seconds?|frames?|selected)\b", tail, re.I)
            ):
                continue
        return True
    return False


def snap_frame(value, divisions=1):
    """Collapse round-off within eight float ULPs of the intended grid."""
    nearest = round(value * divisions) / divisions
    tolerance = 8 * max(math.ulp(value), math.ulp(1.0))
    return nearest if abs(value - nearest) <= tolerance else value


def canonical_interval(motion, start, end):
    duration = motion.duration

    # The track endpoint is the timestamp just after its last physical frame.
    def boundary(value):
        position = value * motion.fps
        if not math.isfinite(position):
            return value
        tick = snap_frame(position)
        if tick == 0:
            return 0.0
        if tick == len(motion.qpos):
            return duration
        return value

    start, end = boundary(start), boundary(end)
    if not 0 <= start < end <= duration:
        raise ValueError("Choose a time range inside the motion.")
    return start, end


def frame_interval(motion, start, end, *, anchors):
    start, end = canonical_interval(motion, start, end)
    if anchors:
        last = len(motion.qpos) - 1
        left, right = (
            min(last, math.floor(snap_frame(t * motion.fps, 2) + 0.5)) for t in (start, end)
        )
        if right <= left:
            raise ValueError("Choose an interval bounded by two different source poses.")
    else:
        left, right = (math.ceil(snap_frame(t * motion.fps)) for t in (start, end))
        if right <= left:
            raise ValueError("The requested interval contains no sampled frames.")
    return left, right
