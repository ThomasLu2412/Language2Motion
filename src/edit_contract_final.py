"""Ground high-confidence English time sets and check the single-interval contract."""

from dataclasses import dataclass
import math
import re
import unicodedata

from edit_contract_plus import EDIT_NEGATION, OUTSIDE_NEGATION, outside_constraint, paired_bounds

NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+|(?:[a-z]+(?:-[a-z]+)?)(?: and a half)?)"
UNIT = r"(?:seconds?|secs?|s)\b"
LINK = re.compile(r"\b(?:and|plus|as well as|together with|along with|followed by)\b", re.I)
CROP_VERB = re.compile(
    r"\b(?:keep|retain|preserve|save|export|deliver|extract|isolate|crop|"
    r"drop|delete|remove|discard|exclude|omit|cut away|throw away|cut)\b",
    re.I,
)
DELETE = frozenset(
    ("drop", "delete", "remove", "discard", "exclude", "omit", "cut away", "throw away")
)
REPLACE = re.compile(r"\b(?:replace|swap|substitute|insert|drop in|put in)\b", re.I)
ACTOR = re.compile(
    r"^(?:crop|cut|trim|extract|isolate|discard|delete|remove|drop|omit|exclude|keep|"
    r"retain|preserve|save|export|replace|swap|substitute|insert|retime|slow|speed up|"
    r"accelerate|decelerate|shorten|lengthen|change|modify|alter|increase|decrease|"
    r"raise|lower|reduce|touch|edit)\b",
    re.I,
)
ENDPOINT = re.compile(
    r"\b(?P<label>ends?|ending|stops?|stopping|starts?|starting|begins?|beginning)"
    r"(?:\s+(?:(?:the|this|that)\s+)?(?:export|clip|cut|excerpt|playback))?\s+at\s+"
    rf"(?P<n>{NUMBER})\s*{UNIT}",
    re.I,
)
BOUND = re.compile(
    r"\b(?:between\s+(?P<bs>" + NUMBER + r")\s*(?:" + UNIT + r")?\s+and\s+"
    rf"(?P<be>{NUMBER})\s*{UNIT}|(?:from\s+)?(?<![\w.])(?P<s>{NUMBER})\s*(?:{UNIT})?\s*"
    rf"(?:through\b|to\b|[–—-])\s*(?P<e>{NUMBER})\s*{UNIT})",
    re.I,
)
EDGE = re.compile(
    rf"\b(?P<label>first|front|starting|initial|leading|opening|before|prior to|earlier than|"
    rf"after|past|later than|beyond|last|back|final|ending|closing|trailing)"
    rf"\s+(?:the\s+)?(?P<n>{NUMBER})(?:\s*[- ]\s*|\s*){UNIT}",
    re.I,
)
FRAGMENT = re.compile(
    r"\b(?:both\s+(?:remaining\s+)?(?:sides|pieces|fragments|parts)|"
    r"(?:remaining|surviving)\s+(?:pieces|fragments|segments))\b",
    re.I,
)
ASSEMBLE = re.compile(
    r"\b(?:stitch|concatenate|combine|splice|merge|join|connect|assemble)\b", re.I
)
OBJECT_CHANGE = re.compile(
    r"\b(?P<verb>shorten|trim|cut|reduce|decrease|lower|lengthen|extend|increase|raise|add)"
    r"\s+(?:(?:the|its)\s+)?(?P<axis>(?:total\s+|running\s+|playback\s+)?(?:duration|time)|"
    r"(?:playback\s+)?(?:rate|speed|pace))\s+(?:by\b|to\b)",
    re.I,
)
INCREASE = frozenset(("lengthen", "extend", "increase", "raise", "add"))
PASSIVE_PRESERVE = re.compile(
    r"[,;]\s*with\s+(?P<object>[^,;]+?)\s+(?:preserved|unchanged|left intact)[.!?]*$", re.I
)


@dataclass(frozen=True)
class TimeTerm:
    start: float
    stop: float
    left: int
    right: int


@dataclass(frozen=True)
class CropSet:
    intervals: tuple[tuple[float, float], ...]
    uncertain: bool = False


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def split_preservation(text):
    """Peel off only closed clauses that state an outside constraint."""
    from edit_decision import OUTSIDE, supported_preservation

    clean, negative = outside_constraint(normalize(text))
    if m := PASSIVE_PRESERVE.search(clean):
        if OUTSIDE.match(m["object"]):
            return clean[: m.start()].strip(), True, False
    main, active, unsupported = supported_preservation(clean)
    return main, negative or active, unsupported


def terms(text, duration):
    from hierarchical_nlp import number

    result = []
    for m in BOUND.finditer(text):
        try:
            a, b = number(m["bs"] or m["s"]), number(m["be"] or m["e"])
        except ValueError:
            continue
        result.append(TimeTerm(a, b, *m.span()))
    front = {
        "first",
        "front",
        "starting",
        "initial",
        "leading",
        "opening",
        "before",
        "prior to",
        "earlier than",
    }
    suffix = {"last", "back", "final", "ending", "closing", "trailing"}
    for m in EDGE.finditer(text):
        if any(x.left < m.end() and m.start() < x.right for x in result):
            continue
        try:
            n = number(m["n"])
        except ValueError:
            continue
        label = m["label"].lower()
        a, b = (
            (0.0, n)
            if label in front
            else (duration - n, duration) if label in suffix else (n, duration)
        )
        result.append(TimeTerm(a, b, *m.span()))
    if not result:
        bounds = paired_bounds(text)
        if bounds is None and (m := ENDPOINT.search(text)):
            try:
                value = number(m["n"])
                bounds = (
                    (value, duration)
                    if m["label"].lower().startswith(("start", "begin"))
                    else (0.0, value)
                )
            except ValueError:
                return []
        if bounds is not None:
            result.append(TimeTerm(*bounds, 0, len(text)))
    return sorted(result, key=lambda x: x.left)


def merge(intervals):
    """Closed adjacency does not create a gap in the retained time support."""
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return tuple(merged)


def subtract(intervals, duration):
    edge = 0.0
    kept = []
    for a, b in intervals:
        if a > edge:
            kept.append((edge, a))
        edge = b
    if edge < duration:
        kept.append((edge, duration))
    return tuple(kept)


def crop_set(text, duration):
    """Interpret a coordinated time object under one retain/delete predicate."""
    text = normalize(text)
    predicates = [m for pattern in (CROP_VERB, ASSEMBLE) if (m := pattern.search(text))]
    actor = min(predicates, key=lambda m: m.start()) if predicates else None
    if actor is None or re.search(
        r"\b(?:replace|retime|speed|adjust|play|duration)\b", text[: actor.start()], re.I
    ):
        return None
    action = actor[0].lower()
    if action == "drop" and re.match(r"\s+in\b", text[actor.end() :], re.I):
        return None
    if action in {"trim", "cut"} and re.search(
        r"\b(?:time|duration|speed|rate|pace)\b", text[actor.end() : actor.end() + 24], re.I
    ):
        return None
    timing = terms(text, duration)
    set_language = ASSEMBLE.search(text) or FRAGMENT.search(text)
    # A predicate in a later conjunct cannot own a number in a previous
    # conjunct. A truly fronted time expression has no such coordinator.
    earlier_clause = any(
        term.right < actor.start()
        and (
            LINK.search(text[term.right : actor.start()]) or ";" in text[term.right : actor.start()]
        )
        for term in timing
    )
    if earlier_clause:
        return CropSet((), True) if set_language else None
    if not timing:
        return CropSet((), True) if set_language else None
    # A mixed keep/delete sequence is outside this grammar unless only the
    # numbered object is retained and the other clause simply names the rest.
    if len(timing) > 1 and any(
        CROP_VERB.search(text[x.right : y.left]) or not LINK.search(text[x.right : y.left])
        for x, y in zip(timing, timing[1:])
    ):
        return CropSet((), True) if set_language or LINK.search(text) else None
    if any(not 0 <= t.start < t.stop <= duration for t in timing):
        return CropSet((), True) if len(timing) > 1 or set_language else None
    combined = merge((t.start, t.stop) for t in timing)
    if action in DELETE:
        combined = subtract(combined, duration)
    return CropSet(combined)


def surface_rejection(text, duration):
    main, _ = outside_constraint(normalize(text))
    for negation in EDIT_NEGATION.finditer(main):
        tail = main[negation.end() :]
        if ACTOR.match(tail) and not OUTSIDE_NEGATION.match(tail):
            return "negated_edit"
    if request := crop_set(main, duration):
        if request.uncertain:
            return "set_relation_unclear"
        if len(request.intervals) != 1:
            return "unsupported_disjoint_crop"
    return None


def plan_conflict(text, plan, duration, trace):
    main, _, _ = split_preservation(text)
    actual = plan["scope"]["start_s"], plan["scope"]["end_s"]
    op = plan["operation"]
    expected = None
    if op == "crop" and (request := crop_set(main, duration)) and len(request.intervals) == 1:
        expected = request.intervals[0]
    elif op == "replace" and (actor := REPLACE.search(main)):
        # The time evidence belongs to the edited object, before the replacement target.
        obj = re.split(
            r"\s+(?:with|for|instead of)\s+", main[actor.end() :], maxsplit=1, flags=re.I
        )[0]
        scope_text = main[: actor.start()] + " " + obj
        bounds = terms(scope_text, duration)
        if len(bounds) == 1:
            expected = (bounds[0].start, bounds[0].stop)
    elif op == "retime":
        evidence = set()
        for phrase in OBJECT_CHANGE.finditer(main):
            direction = 1 if phrase["verb"].lower() in INCREASE else -1
            axis = phrase["axis"].lower()
            if axis.endswith(("time", "duration")):
                direction = -direction
            evidence.add(direction)
        if (
            len(evidence) == 1
            and next(iter(evidence)) * (plan["parameters"]["speed_factor"] - 1) < -1e-8
        ):
            return "grounded_speed_direction_conflict"
    if expected is not None:
        trace["grounded_scope_evidence"] = list(expected)
        if any(not math.isclose(a, b, rel_tol=0, abs_tol=1e-8) for a, b in zip(actual, expected)):
            return "grounded_scope_conflict"
    return None
