"""Supervision for edit applicability and compositional semantic relations."""

from dataclasses import dataclass
import random

from nlp_training_data import (
    Example, SCOPES, TARGETS, annotated, normalized_text, rendered_number, synthetic,
)


@dataclass(frozen=True)
class StructuredExample:
    command: Example
    status: str
    remove: bool = False


WINDOWS = {
    "absolute": (
        "between {start} and {end} seconds", "from {start} through {end} seconds",
        "at {start}–{end} s", "the span spanning {start} to {end} seconds",
        "the bit that starts at {start} and ends at {end} seconds",
        "the section around {start} to {end} seconds",
        "from the {start} second mark until {end} seconds",
    ),
    "prefix": (
        "the opening {length} seconds", "the first {length} seconds", "the initial {length}-second stretch",
        "the leading {length} seconds", "the start of the clip, for {length} seconds",
    ),
    "suffix": (
        "the final {length} seconds", "the trailing {length} seconds",
        "the concluding {length}-second stretch", "the last {length} seconds",
        "the closing {length} seconds",
    ),
    "before": ("what comes before {length} seconds", "up to the {length} second mark",
               "everything prior to {length} seconds"),
    "after": ("anything after {length} seconds", "everything from {length} seconds onward",
              "the part past the {length} second mark", "the part beyond {length} seconds"),
    "whole": ("the full recording", "the whole sequence", "this clip", "the motion from start to finish"),
    "selection": ("the highlighted part", "the selected window", "the marked portion", "this section"),
}
VALID_WINDOWS = {
    **SCOPES,
    "absolute": ("the material bounded by {start} and {end} seconds",
                 "the stretch starting at {start} seconds and stopping at {end} seconds"),
    "prefix": ("the beginning {length}-second slice", "the first {length} seconds in the recording"),
    "suffix": ("the ending {length}-second slice", "the last {length} seconds in the recording"),
    "before": ("everything preceding {length} seconds", "the part earlier than {length} seconds"),
    "after": ("everything following {length} seconds", "the part later than {length} seconds"),
    "whole": ("the entire recording", "this entire sequence"),
    "selection": ("the selected portion", "the highlighted stretch"),
}
RETIME_PAIRS = {
    "speed_up": (
        "Bump up the playback speed of {window} by {amount}", "Have {window} move {amount} quicker",
        "Give {window} a {amount} boost in speed", "For {window}, turn the rate up {amount}",
        "I need {window} to play {amount} faster", "Pick up the pace {amount} during {window}",
        "I'd like the pace for {window} to go up {amount}", "Make {window} speedier by {amount}",
        "Can {window} be played {amount} faster", "Play {window} {amount} more quickly",
    ),
    "speed_down": (
        "Bump down the playback speed of {window} by {amount}", "Have {window} move {amount} slower",
        "Give {window} a {amount} drop in speed", "For {window}, dial the rate back {amount}",
        "I need {window} to play {amount} slower", "Ease off the pace {amount} during {window}",
        "I'd like the pace for {window} to go down {amount}", "Make {window} slower by {amount}",
        "Can {window} be played {amount} slower", "Play {window} {amount} more slowly",
    ),
    "longer": (
        "Bump up the time spent on {window} by {amount}", "Have {window} last {amount} longer",
        "Give {window} {amount} extra time", "For {window}, extend the length by {amount}",
        "I need {window} to take {amount} more time", "Make the duration of {window} go up {amount}",
        "Add {amount} onto how long {window} takes", "Let {window} breathe for {amount} more time",
        "Could {window} finish {amount} later", "I want the running time of {window} to be {amount} greater",
    ),
    "shorter": (
        "Bump down the time spent on {window} by {amount}", "Have {window} last {amount} less time",
        "Give {window} {amount} less time", "For {window}, shorten the length by {amount}",
        "I need {window} to take {amount} less time", "Make the duration of {window} go down {amount}",
        "Take {amount} off how long {window} takes", "Compress {window} to spend {amount} less time",
        "Could {window} finish {amount} sooner", "I want the running time of {window} to be {amount} lower",
    ),
    "factor": (
        "Set the rate for {window} at {amount}", "Could {window} be played at {amount} speed",
        "Use {amount} playback speed on {window}", "Run {window} at {amount} the original rate",
        "In {window}, aim for a rate of {amount}", "Put {window} at {amount} its original speed",
    ),
}
VALID_RETIME = {
    "speed_up": ("I need a {amount} increase in pace when you play {window}",
                 "Let me see {window} play back {amount} faster"),
    "speed_down": ("I need a {amount} decrease in pace when you play {window}",
                   "Let me see {window} play back {amount} slower"),
    "longer": ("Arrange for {window} to require {amount} more time to complete",
               "Can you add {amount} to the time needed for {window}"),
    "shorter": ("Arrange for {window} to require {amount} less time to complete",
                "Can you deduct {amount} from the time needed for {window}"),
    "factor": ("Could you choose {amount} as the playback rate for {window}",
               "I want a multiplier of {amount} for the speed in {window}"),
}
CROPS = (
    "Give me a separate clip of just {window}", "Export nothing but {window}",
    "The excerpt I want is {window}", "Ditch everything except {window}",
    "Only {window} belongs in my new clip", "Retain {window} and discard the remainder",
    "Keep {window} as its own excerpt", "Save a cut consisting solely of {window}",
    "Take only {window}", "Please isolate {window}",
)
VALID_CROPS = (
    "I only need an excerpt covering {window}", "Limit the output to {window}",
    "Make a shorter copy using only {window}",
)
DISCARD = (
    "Discard {window}", "Remove {window}", "Drop {window} and keep everything else",
    "Delete {window}", "Trim off {window}", "Throw away {window}",
)
VALID_DISCARD = ("Omit {window}", "Cut away {window}", "Get rid of {window}")
REPLACEMENTS = (
    "In {window}, sub in {target} for the existing motion", "For {window}, put in {target} instead",
    "Make {window} consist of {target} instead", "Let {target} stand in for the movement in {window}",
    "Where the original motion occurs in {window}, trade it for {target}",
    "I want to see {target} instead of what's there in {window}",
    "{window} should now be {target}", "Have {target} take over {window}",
    "For {window}, have it perform {target} in place of the current movement",
    "Switch the action in {window} to {target}", "Use {target} as the new movement for {window}",
)
VALID_REPLACE = (
    "Would {target} work in place of the current action in {window}",
    "I would like the movement in {window} to become {target}",
    "Have the character perform {target} in {window} instead of the existing action",
)
MORE_TARGETS = (
    "a brief nod followed by a turn", "three quick steps with relaxed arms",
    "raising its left hand over its head", "a low dip and then a return to standing",
    "two short hops and a bow", "a still pose with both elbows folded",
    "a wide step to the left followed by a slight lean", "walking quietly without moving either arm",
    "stepping backward then turning ninety degrees", "a gentle wave with an open hand",
    "standing still and tilting the head", "shifting its weight to the right foot and waving",
    "a step forward and a light bow", "turning clockwise while lowering the arms",
    "one hand waving at shoulder height", "a brief pause with the arms outstretched",
)
QUERIES = (
    "Count the steps {window}", "How many turns occur {window}", "Tell me the speed of the robot {window}",
    "Can you check the heading {window}", "Explain what the robot is doing {window}",
    "Please plot the speed {window}", "Show me where the robot lands {window}",
    "Can you measure the duration {window}", "Which joint moves the most {window}",
    "Summarize the action {window}", "Check whether its feet touch the ground {window}",
    "Play the recording so I can watch {window} without editing it", "Don't cut {window}",
    "What if {window} took {amount} less time, just tell me",
    "Is {window} moving {amount} faster right now", "Raise the right arm {window} by five centimeters",
    "Move the motion to another scene", "Keep {window} exactly as it is",
    "Keep either {window} or the last few seconds, I haven't decided",
)
VALID_QUERIES = (
    "Could you calculate the step count in {window}", "Which way is it facing during {window}",
    "Let me know how much time the robot spends walking in {window}",
    "Please tell me whether the robot moves {amount} faster in {window}",
    "Can you show the existing motion in {window} without applying an edit",
    "I would prefer that you didn't cut {window}", "Make the floor a different color",
)


def generated(size, seed, validation=False, exclude=()):
    rng = random.Random(seed)
    seen = {normalized_text(text) for text in exclude}
    stop = len(seen) + size
    windows = VALID_WINDOWS if validation else WINDOWS
    while len(seen) < stop:
        operation = rng.choices(("crop", "retime", "replace", "other"), (25, 42, 22, 18))[0]
        scope = rng.choices(tuple(windows), (30, 18, 18, 9, 8, 9, 8))[0]
        status = "other" if operation == "other" else rng.choices(("ready", "incomplete"), (88, 12))[0]
        remove = operation == "crop" and scope in ("prefix", "suffix", "before", "after") and rng.random() < 0.48
        change = rng.choice(tuple(RETIME_PAIRS)) if operation == "retime" else ""
        start = rng.choice((0.15, 0.25, 0.35, 0.5, 0.6, 0.75, 1, 1.25, 1.5, 2, 2.4, 2.75, 3.5, 4, 4.6))
        end = round(start + rng.choice((0.7, 1.2, 1.5, 1.8, 2, 2.1, 2.45, 3, 3.5)), 2)
        length = rng.choice((0.5, 0.85, 1, 1.25, 1.5, 1.7, 2, 2.25, 2.5, 2.65, 3, 3.5, 4, 4.5, 5.6, 6))
        percentage = rng.choice((5, 8, 12, 15, 18, 20, 22, 24, 25, 28, 30, 35, 40, 45, 50, 55, 65))
        factor = rng.choice((0.45, 0.55, 0.63, 0.7, 0.75, 0.8, 0.9, 1.15, 1.25, 1.35, 1.6, 1.75, 2))
        amount = (f"{factor:g}" + rng.choice(("x", "×", " times")) if change == "factor"
                  else rendered_number(rng, percentage, 0.42) + rng.choice(("%", " percent", " per cent")))

        def time_value(value):
            return rendered_number(rng, value, .46) if value % .5 == 0 else f"{value:g}"

        fields = dict(start=time_value(start), end=time_value(end), length=time_value(length),
                      amount=amount, target=rng.choice((*TARGETS, *MORE_TARGETS)))
        marked = {key: f"[{key}:{value}]" for key, value in fields.items()}
        marked["window"] = rng.choice(windows[scope]).format(**marked)
        if operation == "retime":
            templates = VALID_RETIME if validation else RETIME_PAIRS
            line = rng.choice(templates[change]).format(**marked)
            if status == "incomplete":
                line = rng.choice(("Could you speed up {window} a little", "Slow down {window}",
                                   "I'd like {window} to run longer", "Make {window} take a bit less time",
                                   "Could you change the playback rate of {window}",
                                   "Adjust the speed by {amount} at some point")).format(**marked)
        elif operation == "crop":
            templates = ((VALID_DISCARD if validation else DISCARD) if remove
                         else (VALID_CROPS if validation else CROPS))
            line = rng.choice(templates).format(**marked)
            if status == "incomplete":
                line = rng.choice(("Trim the opening", "Cut a bit off the end",
                                   "Extract the middle section", "Keep only some of the recording"))
        elif operation == "replace":
            templates = VALID_REPLACE if validation else REPLACEMENTS
            line = rng.choice(templates).format(**marked)
            if status == "incomplete":
                line = rng.choice(("Replace the movement with {target}", "Put {target} in somewhere",
                                   "Swap out {window}", "Change the action in {window}")).format(**marked)
        else:
            line = rng.choice(VALID_QUERIES if validation else QUERIES).format(**marked)
        if status == "ready" and operation in ("retime", "replace") and rng.random() < .28:
            line += rng.choice((
                ", leaving [keep:everything else] as it was", ". Keep [keep:the rest of the motion] unchanged",
                ", without changing [keep:the surrounding trajectory]", " and leave [keep:all other parts] alone",
                ". Preserve [keep:everything outside that part]", ", with [keep:the remainder] kept intact",
            ))
        if rng.random() < .32:
            line = rng.choice(("Please ", "For this version, ", "Hey, ", "For this edit, ")) + line[0].lower() + line[1:]
        line += rng.choice((".", "?", ".", ""))
        example = annotated(line, operation, scope if status == "ready" else "",
                            change if status == "ready" else "", "generated")
        if status == "other":
            example = Example(example.text, example.intent, "", "", (), example.group)
        key = normalized_text(example.text)
        if key in seen:
            continue
        seen.add(key)
        yield StructuredExample(example, status, remove)


def training_pool(size, seed, exclude=()):
    rows = list(generated(size, seed, exclude=exclude))
    older = synthetic(size // 3, seed + 1, exclude=(*exclude, *(r.command.text for r in rows)))
    rows.extend(StructuredExample(row, "other" if row.intent == "other" else "ready") for row in older)
    return rows
