"""Parse English G1 edit requests and resolve their references to a motion."""

import argparse
import json
import math
from pathlib import Path
import re
import unicodedata


NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
SECONDS = r"(?:seconds?|secs?|s)\b"
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
EVENTS = ("foot contact", "footfall", "landing", "takeoff", "wave", "turn", "jump")
BODY_PART = r"(?:left|right) (?:hand|foot)|hands|feet|hand|foot|pelvis"
LANDMARK = r"(?:left |right |same-side )?shoulder|head|pelvis"
DISTANCE_UNITS = {"m": 1.0, "meter": 1.0, "cm": 0.01, "centimeter": 0.01,
                  "mm": 0.001, "millimeter": 0.001}
PARAMETER_KINDS = {
    "crop": {None},
    "retime": {"relative", "speed_factor"},
    "pose": {"vertical_offset", "relation"},
    "replan": {"heading_change", "destination", "toward_target"},
}

INTERVAL = re.compile(
    rf"(?<![\w.])(?:(?:from|between|during|at|over)\s+)?"
    rf"(?P<start>{NUMBER})\s*(?:{SECONDS}\s*)?(?:to|and|[-–—])\s*"
    rf"(?P<end>{NUMBER})\s*{SECONDS}"
)
BOUNDARY = re.compile(
    rf"\b(?P<relation>after|before|starting at)\s+(?P<time>{NUMBER})\s*{SECONDS}"
)
SELECTION = re.compile(
    r"\b(?:this (?:segment|section|part)|(?:the )?(?:current )?selection|"
    r"(?:the )?selected (?:segment|section|part|clip))\b"
)
WHOLE = re.compile(
    r"\b(?:(?:the )?(?:whole|entire) (?:motion|clip|trajectory)|this (?:clip|motion)|throughout)\b"
)
CLAUSE_SEPARATOR = re.compile(
    r";|\b(?:and\s+)?then\b|(?:,\s*|\s+and\s+)(?=(?:keep|leave|preserve)\b)"
)


def _extract_scope(clause: str, event_names: tuple[str, ...]) -> tuple[str, dict | None]:
    names = "|".join(re.escape(name) for name in sorted(event_names, key=len, reverse=True))
    ordinal = rf"(?:{'|'.join(ORDINALS)}|[0-9]+(?:st|nd|rd|th))"
    event = re.compile(
        rf"\b(?P<relation>after|before|during|at|when)\s+(?:the\s+)?"
        rf"(?:(?P<ordinal>{ordinal})\s+)?(?P<event>{names})\b"
    )
    matches = [
        (kind, match)
        for kind, pattern in (
            ("interval", INTERVAL), ("boundary", BOUNDARY), ("event", event),
            ("selection", SELECTION), ("whole", WHOLE),
        )
        for match in pattern.finditer(clause)
    ]
    if not matches:
        return clause, None

    remaining = []
    cursor = 0
    for _, match in sorted(matches, key=lambda entry: entry[1].start()):
        remaining.append(clause[cursor:match.start()])
        cursor = max(cursor, match.end())
    remaining.append(clause[cursor:])
    action = " ".join(" ".join(remaining).split()).strip(" ,")
    if len(matches) != 1:
        return action, {"kind": "ambiguous", "references": [m[0] for _, m in matches]}

    kind, match = matches[0]
    scope = {"kind": kind}
    if kind == "interval":
        scope.update(start_s=float(match["start"]), end_s=float(match["end"]))
    elif kind == "boundary":
        relation = "after" if match["relation"] == "starting at" else match["relation"]
        scope.update(relation=relation, time_s=float(match["time"]))
    elif kind == "event":
        scope.update(name=match["event"], relation=match["relation"])
        if match["ordinal"]:
            token = match["ordinal"]
            scope["occurrence"] = ORDINALS[token] if token in ORDINALS else int(token[:-2])
    return action, scope


def _retime(action: str) -> dict | None:
    match = re.fullmatch(
        rf"(?P<verb>slow(?: down)?|speed up|accelerate|decelerate|"
        rf"(?:increase|decrease|reduce) (?:the )?(?P<metric>speed|duration))"
        rf"(?: (?:it|the motion|the clip|the playback))?"
        rf"(?: by (?P<percent>{NUMBER})\s*(?:%|percent))?"
        rf"(?: (?:a little|slightly))?",
        action,
    )
    if match:
        verb = match["verb"]
        decrease = verb.startswith(("slow", "decelerate", "decrease", "reduce"))
        change = {"kind": "relative", "quantity": match["metric"] or "speed",
                  "direction": "decrease" if decrease else "increase"}
        if match["percent"] is not None:
            change["percent"] = float(match["percent"])
        return change

    match = re.fullmatch(
        rf"make(?: it)? (?P<percent>{NUMBER})\s*(?:%|percent) "
        r"(?P<direction>faster|slower|longer|shorter)",
        action,
    )
    if match:
        direction = match["direction"]
        return {"kind": "relative", "quantity": "speed" if direction in ("faster", "slower") else "duration",
                "direction": "increase" if direction in ("faster", "longer") else "decrease",
                "percent": float(match["percent"])}

    match = re.fullmatch(
        rf"(?:set (?:the )?(?:playback )?speed to|(?:play|retime)(?: it)? at)"
        rf" (?P<value>{NUMBER})\s*(?P<unit>x|×|%)", action,
    )
    if match:
        factor = float(match["value"]) / (100 if match["unit"] == "%" else 1)
        return {"kind": "speed_factor", "value": factor}
    return None


def _pose(action: str) -> dict | None:
    match = re.fullmatch(
        rf"(?P<verb>raise|lift|lower|move) (?:the )?(?P<part>{BODY_PART})"
        rf"(?: (?:by )?(?P<distance>{NUMBER})\s*(?P<unit>mm|cm|m|(?:milli|centi)?meters?)"
        rf"| (?P<relation>above|below) (?:the )?(?P<landmark>{LANDMARK})"
        rf"| (?:a little|slightly))?",
        action,
    )
    if not match:
        return None
    part = match["part"].replace(" ", "_")
    if match["relation"]:
        return {"kind": "relation", "body_part": part, "relation": match["relation"],
                "landmark": match["landmark"].replace(" ", "_")}
    if match["verb"] == "move":
        return None
    change = {"kind": "vertical_offset", "body_part": part,
              "direction": "down" if match["verb"] == "lower" else "up"}
    if match["distance"] is not None:
        change.update(value=float(match["distance"]), unit=match["unit"].removesuffix("s"))
    return change


def _route(action: str) -> dict | None:
    match = re.fullmatch(
        rf"turn (?P<side>left|right)(?: (?:by )?(?P<angle>{NUMBER})\s*(?:degrees?|°))?",
        action,
    )
    if match:
        goal = {"kind": "heading_change", "side": match["side"]}
        if match["angle"] is not None:
            goal["angle_deg"] = float(match["angle"])
        return goal

    match = re.fullmatch(
        r"(?:walk|go|head|reroute) (?P<relation>to|towards?)\s+"
        r"(?:(?:the )?(?:point|target|waypoint) )?(?P<target>[\w-]+(?: [\w-]+)*)",
        action,
    )
    if match:
        kind = "destination" if match["relation"] == "to" else "toward_target"
        return {"kind": kind, "target": match["target"]}
    return None


def _preservation(clause: str) -> dict | None:
    match = re.fullmatch(
        r"(?:keep|leave|preserve) (?:the )?"
        r"(?P<scope>prefix|earlier motion|rest|remaining motion)"
        r"(?: (?P<strength>unchanged|as is|as close as possible))?",
        clause,
    )
    if not match:
        return None
    scope = "before_edits" if match["scope"] in ("prefix", "earlier motion") else "outside_edits"
    strength = "preference" if match["strength"] == "as close as possible" else "required"
    return {"scope": scope, "attribute": "motion", "strength": strength}


class ResolutionError(ValueError):
    def __init__(self, kind: str, field: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.field = field


def _bounds(scope: dict | None, motion: dict) -> dict:
    if scope is None:
        raise ResolutionError("missing", "scope", "Which part of the motion should change?")
    kind = scope["kind"]
    duration = motion.get("duration_s")
    if duration is None:
        raise ResolutionError("missing", "duration_s", "Provide the source motion duration.")
    if not math.isfinite(duration) or duration <= 0:
        raise ResolutionError("invalid", "duration_s", "The duration must be finite and positive.")

    if kind == "interval":
        start, end = scope["start_s"], scope["end_s"]
    elif kind == "whole":
        start, end = 0, duration
    elif kind == "selection":
        selection = motion.get("selection_s")
        if selection is None:
            raise ResolutionError("missing", "selection", "Select a segment or provide a time range.")
        start, end = selection
    elif kind == "boundary":
        start, end = (scope["time_s"], duration) if scope["relation"] == "after" else (0, scope["time_s"])
    elif kind == "ambiguous":
        raise ResolutionError("ambiguous", "scope", "Which of the time references should apply?")
    elif kind == "event":
        start, end = _event_bounds(scope, motion.get("events", {}), duration)
    else:
        raise ResolutionError("invalid", "scope", f"Unknown scope kind '{kind}'.")

    if not 0 <= start < end <= duration:
        raise ResolutionError("invalid", "scope", f"The scope must lie within 0–{duration:g} s.")
    return {"start_s": start, "end_s": end}


def _event_bounds(scope: dict, events: dict, duration: float) -> tuple[float, float]:
    name = scope["name"]
    matches = next((items for key, items in events.items() if key.casefold() == name), [])
    occurrence = scope.get("occurrence")
    if occurrence is None and len(matches) > 1:
        raise ResolutionError("ambiguous", "event", f"Which occurrence of '{name}' did you mean?")
    if not matches or (occurrence is not None and not 1 <= occurrence <= len(matches)):
        raise ResolutionError("unresolved", "event", f"Provide the '{name}' event time or a time range.")
    event = matches[0 if occurrence is None else occurrence - 1]
    start = event.get("start_s", event.get("time_s"))
    end = event.get("end_s", event.get("time_s"))
    if start is None or end is None:
        raise ResolutionError("unresolved", "event", f"Provide a timestamp or both bounds for '{name}'.")
    if not 0 <= start <= end <= duration:
        raise ResolutionError("invalid", "event", f"The '{name}' annotation is outside the source duration.")
    relation = scope["relation"]
    if relation == "after":
        return end, duration
    if relation == "before":
        return 0, start
    if start == end:
        raise ResolutionError("unresolved", "event", f"Provide an interval around the '{name}' event.")
    return start, end


def _ground_parameters(operation: str, params: dict, targets: dict) -> dict:
    kind = params.get("kind")
    if operation not in PARAMETER_KINDS:
        raise ResolutionError("unsupported", "operation", f"Unknown operation '{operation}'.")
    if kind not in PARAMETER_KINDS[operation]:
        raise ResolutionError("invalid", "parameters", f"Invalid parameters for '{operation}'.")
    if operation == "retime":
        if kind == "speed_factor":
            factor = params["value"]
        else:
            amount = params.get("percent")
            if amount is None:
                raise ResolutionError("missing", "amount", "How much should the speed or duration change?")
            if amount <= 0:
                raise ResolutionError("invalid", "amount", "Give a positive percentage.")
            sign = -1 if params["direction"] == "decrease" else 1
            ratio = 1 + sign * amount / 100
            if ratio <= 0:
                raise ResolutionError("invalid", "amount", "The resulting speed and duration must be positive.")
            factor = 1 / ratio if params["quantity"] == "duration" else ratio
        if not math.isfinite(factor) or factor <= 0:
            raise ResolutionError("invalid", "amount", "The resulting speed factor must be finite and positive.")
        return {"speed_factor": factor}

    if kind == "vertical_offset":
        part = params["body_part"]
        if part in ("hand", "foot"):
            raise ResolutionError("ambiguous", "body_part", f"Which {part}, left or right?")
        value = params.get("value")
        if value is None:
            raise ResolutionError("missing", "amount", f"How far should the {part.replace('_', ' ')} move?")
        if not math.isfinite(value) or value <= 0:
            raise ResolutionError("invalid", "amount", "Give a finite positive distance.")
        scale = DISTANCE_UNITS[params["unit"]]
        sign = -1 if params["direction"] == "down" else 1
        return {"kind": kind, "body_part": part, "delta_m": sign * value * scale, "axis": "world_z"}

    if kind == "relation":
        part = params["body_part"]
        landmark = params["landmark"]
        if part in ("hand", "foot"):
            raise ResolutionError("ambiguous", "body_part", f"Which {part}, left or right?")
        if landmark == "shoulder":
            raise ResolutionError("ambiguous", "landmark", "Which shoulder should be the reference?")
        if landmark == "same-side_shoulder":
            side = part.partition("_")[0]
            if side not in ("left", "right"):
                raise ResolutionError("ambiguous", "landmark", "Which shoulder should be the reference?")
            return {**params, "landmark": f"{side}_shoulder"}
        return params

    if kind == "heading_change":
        angle = params.get("angle_deg")
        if angle is None:
            raise ResolutionError("missing", "angle", "How many degrees should the turn be?")
        if not math.isfinite(angle) or not 0 < angle <= 360:
            raise ResolutionError("invalid", "angle", "Give a turn angle from above 0 to 360 degrees.")
        return {"kind": kind, "yaw_delta_deg": angle if params["side"] == "left" else -angle,
                "reference": "heading_at_edit_start"}

    if kind in ("destination", "toward_target"):
        target = params["target"]
        matches = [(name, xyz) for name, xyz in targets.items() if name.casefold() == target]
        if len(matches) != 1:
            issue = "ambiguous" if matches else "unresolved"
            raise ResolutionError(issue, "target", f"Which scene coordinate should '{target}' refer to?")
        name, xyz = matches[0]
        if len(xyz) != 3 or not all(math.isfinite(value) for value in xyz):
            raise ResolutionError("invalid", "target", "A scene target requires three finite coordinates.")
        return {"kind": kind, "target": name, "position_m": xyz, "frame": "world"}
    return params


def parse_intent(text: str, event_names: tuple[str, ...] = EVENTS) -> tuple[dict, list]:
    """Extract source references, ordered edits and preservation requirements."""
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split()).strip(" .")
    version_match = re.match(r"^(?:on|in|using|from) (?:the )?(original|previous|current) "
                             r"(?:motion|version)[, ]+", normalized)
    source_ref = version_match[1] if version_match else "current"
    if version_match:
        normalized = normalized[version_match.end():]
    intent = {"source_ref": source_ref, "steps": [], "preserve": []}
    issues = []
    for clause in CLAUSE_SEPARATOR.split(normalized):
        clause = clause.strip(" ,.")
        if not clause:
            continue
        preservation = _preservation(clause)
        if preservation is not None:
            intent["preserve"].append(preservation)
            continue

        action, scope = _extract_scope(clause, event_names)
        action = re.sub(r"^slow (?:the )?(?:motion|clip|playback) down\b", "slow down", action)
        if action in ("crop", "cut", "extract", "trim"):
            operation, params = "crop", {}
        else:
            for operation, parser in (("retime", _retime), ("pose", _pose), ("replan", _route)):
                params = parser(action)
                if params is not None:
                    break
            else:
                issues.append({"kind": "unsupported", "field": "instruction", "text": clause,
                               "message": "This edit expression is outside the first-version grammar."})
                continue

        intent["steps"].append({"operation": operation, "scope": scope, "parameters": params})
    return intent, issues


def ground_intent(intent: dict, context: dict, parse_issues: tuple | list = ()) -> dict:
    """Resolve symbolic intent against the selected source and scene."""
    source_ref = intent["source_ref"]
    version = context.get(f"{source_ref}_version")
    motion = context.get("versions", {}).get(version, {})
    issues = list(parse_issues)
    grounded_steps = []

    for step, edit in enumerate(intent["steps"], start=1):
        operation, scope, params = edit["operation"], edit["scope"], edit["parameters"]
        grounded = {"operation": operation}
        for field, resolve, arguments in (
            ("scope", _bounds, (scope, motion)),
            ("parameters", _ground_parameters, (operation, params, context.get("targets", {}))),
        ):
            if field == "scope" and version is None and scope is not None:
                continue
            try:
                grounded[field] = resolve(*arguments)
            except ResolutionError as error:
                issues.append({"kind": error.kind, "step": step, "field": error.field, "message": str(error)})
        grounded_steps.append(grounded)

    if not intent["steps"] and not issues:
        issues.append({"kind": "missing", "field": "instruction", "message": "What should change?"})
    if intent["steps"] and version is None:
        issues.append({"kind": "unresolved", "field": "source_version",
                       "message": f"Which motion is the {source_ref} version?"})

    kinds = {issue["kind"] for issue in issues}
    if "unsupported" in kinds:
        status = "unsupported"
    elif "invalid" in kinds:
        status = "invalid"
    else:
        status = "needs_clarification" if issues else "grounded"
    plan = None if issues else {
        "source_version": version, "steps": grounded_steps, "preserve": intent["preserve"]
    }
    return {"schema_version": 1, "status": status, "source_version": version,
            "intent": intent, "plan": plan, "issues": issues}


def interpret(text: str, context: dict) -> dict:
    annotated_names = (
        name.casefold()
        for version in context.get("versions", {}).values()
        for name in version.get("events", {})
    )
    event_names = tuple(dict.fromkeys((*EVENTS, *annotated_names)))
    intent, issues = parse_intent(text, event_names)
    return ground_intent(intent, context, issues)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instruction", help="English edit request.")
    parser.add_argument("--context", type=Path, help="JSON with source versions, selections, events and targets.")
    args = parser.parse_args()
    try:
        context = json.loads(args.context.read_text(encoding="utf-8")) if args.context else {}
        if not isinstance(context, dict):
            raise ValueError("Expected a JSON object for the context.")
        result = interpret(args.instruction, context)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, TypeError, AttributeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
