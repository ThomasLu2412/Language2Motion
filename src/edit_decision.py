"""Shared edit routing, version-bound selection, and plan validation."""

from dataclasses import dataclass, replace
import math
import re
import unicodedata

from generation import replacement_request
from edit_contract_plus import (
    canonical_interval, frame_interval, multiple_edits as plus_multiple_edits, outside_constraint,
    paired_bounds, request_shape,
)
from motion_ops import anchor_frames
from replacement_language import edge_replacement
from nlp import INTERVAL, interpret
from numeric_language import (
    AMBIGUOUS_HALF_TIME, THROUGH, explicit_speed_factor, normalize_explicit_speed,
)
from edit_contract_final import plan_conflict, split_preservation, surface_rejection


@dataclass(frozen=True)
class Policy:
    selection: bool = False
    edge_replacement: bool = False
    routing: bool = False
    validation: bool = False
    revised_contract: bool = False
    stable_frames: bool = False
    grounded_contract: bool = False
    compound_numbers: bool = False
    explicit_numbers: bool = False


PROFILES = {
    "A": Policy(),
    "B": Policy(selection=True),
    "C": Policy(routing=True),
    "D": Policy(validation=True),
    "E": Policy(selection=True, routing=True, validation=True),
    "E+": Policy(selection=True, routing=True, validation=True, revised_contract=True, stable_frames=True),
    "E-frames": Policy(selection=True, routing=True, validation=True, stable_frames=True),
    "E-semantics": Policy(selection=True, routing=True, validation=True, revised_contract=True, grounded_contract=True),
    "E-final": Policy(selection=True, routing=True, validation=True, revised_contract=True,
                      stable_frames=True, grounded_contract=True),
}
PROFILES["E-final-compound"] = replace(PROFILES["E-final"], compound_numbers=True)
PROFILES["E-final-numeric"] = replace(PROFILES["E-final-compound"], explicit_numbers=True)

PROFILES["Interactive"] = replace(PROFILES["E-final-numeric"], edge_replacement=True)

SELECTION_REFERENCE = re.compile(
    r"\b(?:selected|highlighted|marked|picked) (?:section|window|interval|region|range|"
    r"segment|part|portion|passage|span|stretch|clip)|\b(?:selection|this (?:section|part|segment|range))\b"
    r"|\bportion you marked\b", re.I,
)
OPEN_TIMING = re.compile(
    r"\b(?:whenever|wherever|somewhere|sometime|at some point|at (?:any|whatever) time"
    r"|at the (?:right|ideal|best|appropriate) moment|when(?:ever)? (?:the timing|it) (?:feels|looks|seems)"
    r"|near the middle)\b", re.I,
)
EXPLICIT_WHOLE = re.compile(
    r"\b(?:whole|entire|full|complete) (?:clip|motion|recording|trajectory|sequence|take|piece)"
    r"|\b(?:throughout|from start to finish|all of (?:it|the|this)|every part|as a whole)\b", re.I,
)
EVENT_REFERENCE = re.compile(
    r"\b(?:after|before|during|at|when)\s+(?:the\s+)?(?:(?:first|second|third|last)\s+)?"
    r"(?:footfall|foot contact|landing|takeoff|wave|turn|jump)\b", re.I,
)
NOT_AN_EDIT = re.compile(
    r"^(?:(?:please|can you|could you|would you)\s+)*(?:count|measure|report|plot|explain|"
    r"summarize|tell me|how (?:many|long|fast|much)|what would|which joint|why)\b", re.I,
)
NEGATED_REQUEST = re.compile(
    r"^(?:(?:please|can you|could you|would you)\s+)*(?:do not|don['’]t|never|avoid|"
    r"(?:i|we) (?:don['’]t want|do not want|would rather not|shouldn['’]t|should not))\b", re.I,
)
AMBIGUOUS_REQUEST = re.compile(
    r"\b(?:either\b.*\bor|whichever|i haven['’]t decided|i['’]m undecided)\b|"
    r"\b\d+(?:\.\d+)?\s*(?:%|percent)?\s+or\s+\d", re.I,
)
EDIT_VERB = (
    r"(?:crop|cut|trim|extract|isolate|discard|delete|remove|drop|omit|throw away|replace|swap|substitute|retime|"
    r"slow(?:\s+down|(?=\s+(?:it|the|this)\b))|speed\s+up|accelerate|decelerate|"
    r"(?:make|have|let)\s+(?=[^,;.!?]{0,80}\b(?:faster|slower|longer|shorter)\b)|"
    r"(?:increase|decrease|raise|lower|reduce|change|set)\s+(?:the\s+)?"
    r"(?:(?:playback\s+)?(?:rate|speed)|duration|time|movement|action|height|(?:left|right)\s+\w+)|"
    r"(?:lift|raise|move|lower)\s+(?:its\s+|the\s+)?(?:(?:left|right)\s+)?(?:arm|hand|wrist|leg|foot)|"
    r"(?:walk|go|head|reroute)\s+(?:to|towards?))"
)
ADDITIONAL_EDIT = re.compile(
    rf"(?:[;,]\s*|[.!?]\s+|\b(?:and\s+(?:then\s+)?|then\s+|before\s+you\s+))"
    rf"(?:please\s+|you\s+)?(?P<verb>{EDIT_VERB})\b", re.I,
)
CROP_COMPLEMENT = re.compile(
    r"^(?:(?:keep|retain|save)\b.+\b(?:and|but)\s+(?:discard|remove|drop|throw away|omit)\s+"
    r"(?:the\s+)?(?:remainder|rest|beginning|ending|lead-in|opening))"
    r"|^(?:discard|remove|drop|omit|get rid of|cut away)\b.+\b(?:and|but)\s+"
    r"(?:keep|retain)\s+(?:the\s+)?(?:rest|remainder|lead-in|earlier footage|everything else)\b", re.I,
)
PRESERVE_CLAUSE = re.compile(
    r"(?:[;,.]\s*|\s+(?:and|while|but)\s+|\s+)"
    r"(?P<clause>(?:keep(?:ing)?|leave|leaving|preserv(?:e|ing)|without (?:changing|editing)|"
    r"do nothing to)\s+.+)$", re.I,
)
OUTSIDE = re.compile(
    r"^(?:the\s+)?(?:rest|remainder|remaining (?:motion|footage)|"
    r"surrounding (?:motion|footage|trajectory)|(?:motion|footage|material) outside|"
    r"all other (?:parts|footage)|everything (?:else|outside|before the edit|after the edit)|"
    r"all (?:earlier|later) (?:motion|movement)|earlier (?:motion|footage)|prefix)\b", re.I,
)
PRESERVE_VERB = re.compile(
    r"^(?:keep(?:ing)?|leave|leaving|preserv(?:e|ing)|without (?:changing|editing)|do nothing to)\s+", re.I,
)
WHOLE_WITH = re.compile(
    r"^(?:please\s+)?replace\s+(?:the\s+)?(?:(?:whole|entire|full|complete)\s+"
    r"(?:clip|motion|recording|trajectory|sequence|take|action)|(?:clip|motion|action|recording))"
    r"\s+with\s+(?P<target>.+)$", re.I,
)
WHOLE_SUFFIX = re.compile(
    r"\s+(?:throughout\s+(?:the\s+)?(?:clip|motion|recording)|from start to finish)$", re.I,
)
BODY_CONTROL = re.compile(
    r"^(?:(?:please|can you|could you|would you)\s+)*(?:move|raise|lift|lower|rotate)\s+"
    r"(?:its\s+|the\s+)?(?:(?:left|right|world)\s+)?(?:arm|hand|wrist|leg|foot|pelvis|camera)\b",
    re.I,
)


class Rejected(ValueError):
    def __init__(self, reason, message, status="needs_clarification"):
        super().__init__(message)
        self.reason, self.status = reason, status


def selected_interval(value, version, epoch, duration):
    if value is None:
        return None, "selection_missing"
    if not isinstance(value, dict):
        return None, "selection_invalid"
    if "version" not in value or "epoch" not in value:
        return None, "selection_invalid"
    if value["version"] != version or value["epoch"] != epoch:
        return None, "selection_expired"
    start, end = (value.get("start_s"), value.get("end_s"))
    if not finite(start) or not finite(end) or not 0 <= start < end <= duration:
        return None, "selection_invalid"
    return (float(start), float(end)), None


def finite(number):
    try:
        return type(number) in (int, float) and math.isfinite(number)
    except OverflowError:
        return False


def needs_selection(text):
    return bool(SELECTION_REFERENCE.search(text))


def single_complementary_crop(text):
    return bool(CROP_COMPLEMENT.fullmatch(text.strip().rstrip(".!?")))


def multiple_edits(text):
    matches = list(ADDITIONAL_EDIT.finditer(text))
    return bool(matches) and (len(matches) > 1 or not single_complementary_crop(text))


def supported_preservation(text):
    match = PRESERVE_CLAUSE.search(text)
    if not match:
        return text, False, False
    clause = match["clause"]
    # An explicit crop and its complementary discard/retain description
    # describe one operation. This phrase is not a separate preserve field.
    if single_complementary_crop(text):
        return text, False, False
    supported = OUTSIDE.search(PRESERVE_VERB.sub("", clause))
    return text[:match.start()].rstrip(" ,;."), bool(supported), not supported


def request_guard(text, routing, validation):
    if not (routing or validation):
        return
    if NEGATED_REQUEST.search(text) or NOT_AN_EDIT.search(text):
        raise Rejected("not_an_edit", "The instruction does not request a supported edit.", "unsupported")
    if AMBIGUOUS_REQUEST.search(text):
        raise Rejected("ambiguous_request", "Specify one edit and one target or time range.")
    if BODY_CONTROL.search(text):
        raise Rejected("unsupported_operation", "Joint and scene edits are not executable here.", "unsupported")
    if routing and multiple_edits(text):
        raise Rejected("multiple_edits", "Apply one edit at a time.", "unsupported")
    if validation and OPEN_TIMING.search(text) and not (INTERVAL.search(text) or needs_selection(text)):
        # Ambiguous scheduling remains ambiguous even if a clip is named.
        raise Rejected("unresolved_timing", "Specify when the edit should apply using a time range or a selection.")


def whole_replacement(text, duration):
    match = WHOLE_WITH.fullmatch(text.strip().rstrip("."))
    if not match:
        return None
    target = match["target"]
    suffix = WHOLE_SUFFIX.search(target)
    if suffix is None and not EXPLICIT_WHOLE.search(text[:match.start("target")]):
        return None
    target = target[:suffix.start()] if suffix else target
    return 0.0, duration, target.strip()


def fallback_allowed(parsed, text, routing):
    from hierarchical_nlp import can_assist, should_assist

    if not can_assist(text):
        return False
    if not routing:
        return should_assist(parsed)
    if parsed["plan"] or parsed["status"] == "invalid" or len(parsed["intent"]["steps"]) > 1:
        return False
    if any(step["operation"] not in ("crop", "retime") for step in parsed["intent"]["steps"]):
        return False
    return all(
        (issue["kind"], issue["field"]) in (("unsupported", "instruction"), ("missing", "scope"))
        for issue in parsed["issues"]
    )


def resolve_edit(text, context, parser, policy, trace, selection_error):
    normalized = " ".join(unicodedata.normalize("NFKC", text).split())
    main, negative_preserve = outside_constraint(normalized) if policy.revised_contract else (normalized, False)
    current = context["current_version"]
    motion = context["versions"][current]
    request_guard(main, policy.routing and not policy.revised_contract, policy.validation)
    if policy.revised_contract:
        if policy.grounded_contract:
            guard_grounded(normalized,motion["duration_s"])
        guard_plus(normalized)
    parsed_text, preserve, unsupported_preserve = (
        supported_preservation(main) if policy.routing else (main, False, False)
    )
    preserve = preserve or negative_preserve
    if policy.grounded_contract:
        parsed_text, preserve, unsupported_preserve = split_preservation(normalized)
    if policy.compound_numbers and AMBIGUOUS_HALF_TIME.search(parsed_text):
        raise Rejected("ambiguous_compound_time", "Write the intended number of seconds as a decimal.")
    if unsupported_preserve:
        raise Rejected("unsupported_preservation", "Only motion outside the edit can be explicitly preserved.", "unsupported")
    if policy.selection and needs_selection(parsed_text) and selection_error is not None:
        message = {
            "selection_missing": "Select a start and end time on the current track.",
            "selection_invalid": "The selection must be two times in order within the current track.",
            "selection_expired": "The selection is from another track or session. Select the range again.",
        }[selection_error]
        raise Rejected(selection_error, message)

    if policy.explicit_numbers:
        # Rewrite a leading time range on explicit editor commands only.
        parsed_text = re.sub(
            r"^((?:crop|replace(?: the motion)?|speed up|slow down)\s+(?:from\s+)?)"
            + THROUGH.pattern, r"\g<1>\g<a> to ", parsed_text, flags=re.I,
        )
        parsed_text = normalize_explicit_speed(parsed_text)
    if policy.edge_replacement:
        edge = edge_replacement(parsed_text, motion["duration_s"], motion.get("selection_s"))
        if edge is not None:
            start, end, prompt, scope_origin = edge
            trace.update(route="rule_replace", scope_origin=scope_origin)
            return current, {
                "operation": "replace", "scope": {"start_s": start, "end_s": end},
                "parameters": {"prompt": prompt}, "preserve_outside": preserve,
            }
    replacement_issue = None
    replacement = whole_replacement(parsed_text, motion["duration_s"]) if policy.validation else None
    if replacement is None:
        try:
            replacement = replacement_request(parsed_text)
        except ValueError as error:
            replacement_issue = str(error)
            if parser is None:
                raise Rejected("replacement_scope_missing", replacement_issue) from error

    if replacement is not None:
        start, end, prompt = replacement
        trace["route"] = "rule_replace"
        return current, {
            "operation": "replace", "scope": {"start_s": start, "end_s": end},
            "parameters": {"prompt": prompt}, "preserve_outside": preserve,
        }

    parsed = interpret(parsed_text, context)
    trace["rule"] = {"status": parsed["status"], "issues": parsed["issues"]}
    plan = parsed["plan"]
    if plan is not None:
        if replacement_issue:
            raise Rejected("replacement_scope_missing", replacement_issue)
        steps = plan["steps"]
        if len(steps) != 1 or (plan["preserve"] and not policy.routing):
            raise Rejected("unsupported_plan", "Apply one crop, speed edit, or replacement at a time.", "unsupported")
        trace["route"] = "rule"
        return plan["source_version"], {**steps[0], "preserve_outside": bool(preserve or plan["preserve"])}

    neural_text = main if negative_preserve else text
    allowed = parser is not None and fallback_allowed(parsed, neural_text, policy.routing)
    trace["fallback_allowed"] = allowed
    if allowed:
        trace["route"] = "neural"
        if parser.parser_name == "structured":
            raw = parser.predict(neural_text, motion, diagnostics=trace.setdefault("decode", {}),
                                 guarded=policy.validation,
                                 **({"compound_numbers": True} if policy.compound_numbers else {}))
        else:
            raw = parser.predict(neural_text, motion)
        if raw is not None:
            step, semantics = raw
            trace["scope_relation"] = semantics.scope
            trace["parser"] = parser.parser_name
            return current, {**step, "preserve_outside": bool(preserve or step["preserve_outside"])}
        reason = trace.get("decode", {}).get("reason")
        if reason in ("whole_scope_not_explicit", "selection_ungrounded"):
            raise Rejected(reason, "Specify exactly when the edit should apply.")
    if replacement_issue:
        raise Rejected("replacement_scope_missing", replacement_issue)
    issue = parsed["issues"][0] if parsed["issues"] else {}
    if not allowed:
        trace["route"] = "fallback_blocked" if parser is not None else "rule"
    raise Rejected(
        trace.get("decode", {}).get("reason") or
        ("fallback_blocked" if parser is not None and not allowed else "no_plan"),
        " ".join(item["message"] for item in parsed["issues"]) or "No supported edit plan.",
        parsed["status"],
    )


SPEED_DOWN = re.compile(r"\b(?:slower|slow(?:\s+\w+){0,3}\s+down|decelerate|more slowly|dial (?:the )?(?:playback )?rate back)\b", re.I)
SPEED_UP = re.compile(r"\b(?:faster|quicker|more quickly|speed(?:\s+\w+){0,3}\s+up|accelerate)\b", re.I)
AXIS_WORDS = {
    "speed": r"(?:playback (?:rate|speed)|speed|pace|rate of playback)",
    "time": r"(?:duration|running time|total time|time spent|time budget|time needed)",
}
RAISE = r"(?:increase|raise|boost|bump(?: up)?|add(?: \S+){0,3} to)"
LOWER = r"(?:decrease|lower|reduce|trim|shorten|take(?: \S+){0,3} off)"
TIME_SHORTER = re.compile(r"\b(?:less time|finish(?: \S+){0,4} sooner|shorter)\b", re.I)
TIME_LONGER = re.compile(r"\b(?:more time|extra time|longer)\b", re.I)


def speed_direction(text):
    """Return the playback direction supported by unambiguous surface evidence."""
    signs = set()
    for pattern, sign in ((SPEED_DOWN, -1), (SPEED_UP, 1), (TIME_SHORTER, 1), (TIME_LONGER, -1)):
        if pattern.search(text):
            signs.add(sign)
    for axis, noun in AXIS_WORDS.items():
        positive = 1 if axis == "speed" else -1
        for verb, sign in ((RAISE, positive), (LOWER, -positive)):
            if re.search(rf"\b{verb}\s+(?:(?:the|its)\s+)?{noun}\b", text, re.I):
                signs.add(sign)
    return next(iter(signs)) if len(signs) == 1 else None


DIRECTIONAL_SCOPE = re.compile(
    r"\b(?P<before>prior to|earlier than|precedes?|before|up to|first|initial|opening|leading)"
    r"\b|\b(?P<after>after|later than|follows?|beyond|starting at|last|final|trailing|closing)\b", re.I,
)
KEEP_CUE = re.compile(r"\b(?:keep|retain|save|extract|isolate|only)\b", re.I)
DROP_CUE = re.compile(r"\b(?:discard|remove[ds]?|delete[ds]?|omit|drop|cut away|throw away|trim off|get rid of)\b", re.I)
BOUND_SECONDS = re.compile(r"\b(?:seconds?|secs?)\b|\d(?:\.\d+)?s\b", re.I)
COMBINE_CUE = re.compile(r"\b(?:join|stitch|concatenate|combine)\b", re.I)


def referred_side(text):
    if INTERVAL.search(text) or needs_selection(text):
        return None
    if not BOUND_SECONDS.search(text):
        return None
    directions = {match.lastgroup for match in DIRECTIONAL_SCOPE.finditer(text)}
    if len(directions) == 1:
        return "prefix" if directions.pop() == "before" else "suffix"
    return None


def crop_side(text):
    text = re.split(r"\b(?:and|but)\s+(?=(?:keep|retain|discard|drop|throw away|omit)\b)", text, maxsplit=1,
                    flags=re.I)[0]
    side = referred_side(text)
    keep, drop = bool(KEEP_CUE.search(text)), bool(DROP_CUE.search(text))
    if side is None or keep == drop:
        return None
    return "prefix" if (side == "prefix") == keep else "suffix"


def guard_plus(text):
    main, _ = outside_constraint(text)
    reason = request_shape(main)
    if reason == "negated_edit":
        raise Rejected(reason, "The instruction forbids the requested edit.", "unsupported")
    if reason == "unsupported_disjoint_crop":
        raise Rejected(reason, "Select one continuous interval to retain.", "unsupported")
    if plus_multiple_edits(main):
        raise Rejected("multiple_edits", "Apply one edit at a time.", "unsupported")


def guard_grounded(text,duration):
    reason = surface_rejection(text,duration)
    if reason == "set_relation_unclear":
        raise Rejected(reason,"Specify the single continuous interval to keep.")
    if reason == "unsupported_disjoint_crop":
        raise Rejected(reason,"The requested edit cannot be represented as one continuous interval.","unsupported")
    if reason == "negated_edit":
        raise Rejected(reason,"The instruction forbids the requested edit.","unsupported")


def validate_plan(motion, plan, text, policy, trace):
    """Validate against exactly the version and samples the executor will read."""
    operation = plan["operation"]
    if operation not in ("crop", "retime", "replace"):
        raise Rejected("unsupported_operation", "Use a crop, speed change, or interval replacement.", "unsupported")
    start, end = (plan["scope"].get(key) for key in ("start_s", "end_s"))
    if policy.stable_frames and finite(start) and finite(end):
        start, end = canonical_interval(motion, start, end)
    if not finite(start) or not finite(end) or not 0 <= start < end <= motion.duration:
        raise Rejected("range_invalid", "The edit must lie inside the current track.", "invalid_edit")
    # Preflight uses the same frame conventions as the motion functions.
    if operation == "crop":
        if policy.stable_frames:
            frame_interval(motion, start, end, anchors=False)
        else:
            import numpy as np

            first, stop = np.searchsorted(np.arange(len(motion.qpos)) / motion.fps, (start, end))
            if first == stop:
                raise Rejected("empty_crop", "The range contains no source frames.", "invalid_edit")
    elif operation == "retime":
        factor = plan["parameters"].get("speed_factor")
        if not finite(factor) or factor <= 0 or not finite(motion.fps * factor):
            raise Rejected("speed_invalid", "Specify a finite positive speed.", "invalid_edit")
        if (start, end) != (0, motion.duration):
            left, right = anchor_frames(motion, start, end, stable=policy.stable_frames)
            if (right - left) / factor > 20_000:
                raise Rejected("retime_too_long", "The edit would create too many preview frames.", "invalid_edit")
    else:
        left, right = anchor_frames(motion, start, end, stable=policy.stable_frames)
        if not 0.5 <= (right - left) / motion.fps <= 10:
            raise Rejected("replacement_length", "Choose an interval of 0.5 to 10 seconds for replacement.", "invalid_edit")
        prompt = plan["parameters"].get("prompt", "")
        if not isinstance(prompt, str) or not prompt.strip():
            raise Rejected("replacement_target_missing", "Specify the replacement motion.")

    if not policy.validation:
        return
    if policy.grounded_contract:
        guard_grounded(text,motion.duration)
        if reason := plan_conflict(text,plan,motion.duration,trace):
            raise Rejected(reason,"The proposed plan conflicts with an explicit range or playback direction.")
    if policy.revised_contract:
        guard_plus(text)
    elif multiple_edits(text):
        raise Rejected("multiple_edits", "Apply one edit at a time.", "unsupported")
    side = None
    if operation == "crop":
        if plan["preserve_outside"]:
            raise Rejected("crop_preservation_conflict", "A crop cannot both extract the interval and preserve the rest.")
        if COMBINE_CUE.search(text) or (INTERVAL.search(text) and DROP_CUE.search(text) and not KEEP_CUE.search(text)):
            raise Rejected("unsupported_disjoint_crop", "Select one continuous interval to retain.", "unsupported")
        side = crop_side(text)
    elif operation == "retime":
        if policy.explicit_numbers:
            main, _, _ = split_preservation(text)
            expected = explicit_speed_factor(main)
            if expected is not None and not math.isclose(factor, expected, rel_tol=1e-9):
                raise Rejected("speed_amount_conflict", "The speed factor conflicts with the stated amount.")
        direction = speed_direction(text)
        trace["speed_direction_evidence"] = direction
        main, _, _ = supported_preservation(text)
        explicit = paired_bounds(main) if policy.revised_contract else None
        if explicit is not None:
            if any(not math.isclose(a,b,rel_tol=0,abs_tol=1e-9) for a,b in zip((start,end),explicit)):
                raise Rejected("labeled_bounds_conflict", "Use the explicitly specified start and end times.")
        else:
            side = referred_side(main)
        if direction is not None and (factor - 1) * direction < -1e-8:
            raise Rejected("speed_direction_conflict", "Specify whether playback speed or time should increase or decrease.")
    trace["scope_side_evidence"] = side
    if ((side == "prefix" and (start != 0 or end == motion.duration))
            or (side == "suffix" and (end != motion.duration or start == 0))):
        raise Rejected("scope_direction_conflict", "Specify the intended part with an explicit time range.")
