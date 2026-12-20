"""Create annotated English commands for training and load the held-out suite."""

from dataclasses import dataclass
from pathlib import Path
import random
import re

from hierarchical_nlp import SMALL, TENS


@dataclass(frozen=True)
class Example:
    text: str
    intent: str
    scope: str
    change: str
    spans: tuple[tuple[str, int, int], ...]
    group: str = ""


ANNOTATION = re.compile(r"\[(start|end|length|amount|target|keep):([^\]]+)\]")


def annotated(line, intent, scope, change, group=""):
    text, spans = "", []
    cursor = 0
    for match in ANNOTATION.finditer(line):
        text += line[cursor:match.start()]
        role, phrase = match.groups()
        spans.append((role, len(text), len(text) + len(phrase)))
        text += phrase
        cursor = match.end()
    return Example(text + line[cursor:], intent, scope, change, tuple(spans), group)


def held_out(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            group, intent, scope, change, text = line.split("\t", 4)
            yield annotated(text, intent, scope, change, group)


SCOPES = {
    "absolute": (
        "from {start} to {end} seconds", "between {start} and {end} seconds",
        "during {start}–{end} seconds", "from {start}s through {end}s",
        "over the span from {start} seconds to {end} seconds", "in the {start} to {end} second window",
    ),
    "prefix": (
        "the first {length} seconds", "the opening {length} seconds", "the initial {length} seconds",
        "the first {length} seconds of the clip", "the first {length} seconds of this motion",
    ),
    "suffix": (
        "the last {length} seconds", "the final {length} seconds", "the closing {length} seconds",
        "the last {length} seconds of the clip", "the final {length} seconds of this motion",
    ),
    "whole": ("the whole clip", "the full motion", "this entire trajectory", "the complete take", "all of it"),
    "selection": ("this section", "the current selection", "the highlighted span", "the selected interval"),
    "before": ("before {length} seconds", "up to {length} seconds", "prior to {length} seconds"),
    "after": ("after {length} seconds", "starting at {length} seconds", "from {length} seconds onward"),
}
VALIDATION_SCOPES = {
    "absolute": ("for the interval from {start} to {end} seconds", "across {start} to {end} seconds"),
    "prefix": ("the first {length} seconds of the recording", "the opening {length}-second stretch"),
    "suffix": ("the last {length} seconds of the recording", "the closing {length}-second stretch"),
    "whole": ("the entire sequence", "the clip as a whole"),
    "selection": ("the marked range", "this selected part"),
    "before": ("before the {length}-second mark", "through the {length}-second mark"),
    "after": ("after the {length}-second mark", "past the {length}-second mark"),
}
RETIME = {
    "speed_down": (
        "Slow down {window} by {amount}", "Reduce playback speed by {amount} for {window}",
        "Make {window} {amount} slower", "Could you lower the speed of {window} by {amount}",
        "Let {window} run {amount} slower", "Take {amount} off the speed of {window}",
        "{window}, play it {amount} more slowly", "Drop the playback rate by {amount} in {window}",
    ),
    "speed_up": (
        "Speed up {window} by {amount}", "Increase the playback speed by {amount} for {window}",
        "Make {window} {amount} faster", "Could you boost the speed of {window} by {amount}",
        "Let {window} run {amount} faster", "Add {amount} to the speed of {window}",
        "{window}, play it {amount} faster", "Raise the playback rate by {amount} in {window}",
    ),
    "longer": (
        "Give {window} {amount} more time", "Make {window} {amount} longer",
        "Stretch {window} so it lasts {amount} longer", "Extend the duration of {window} by {amount}",
        "Add {amount} to the duration of {window}", "Make the timing of {window} {amount} longer",
        "Could {window} take {amount} more time", "Increase the running time of {window} by {amount}",
    ),
    "shorter": (
        "Give {window} {amount} less time", "Make {window} {amount} shorter",
        "Compress the timing of {window} by {amount}", "Cut the duration of {window} by {amount}",
        "Remove {amount} of the duration of {window}", "Make the timing of {window} {amount} shorter",
        "Could {window} take {amount} less time", "Decrease the running time of {window} by {amount}",
    ),
    "factor": (
        "Play {window} at {amount}", "Set playback speed to {amount} for {window}",
        "Use a playback rate of {amount} in {window}", "Retime {window} to {amount} speed",
        "{window} should run at {amount} its original speed", "Apply {amount} playback speed to {window}",
    ),
}
VALIDATION_RETIME = {
    "speed_down": ("Can we play {window} at a speed {amount} lower", "Set {window} to go {amount} slower"),
    "speed_up": ("Can we play {window} at a speed {amount} higher", "Set {window} to go {amount} faster"),
    "longer": ("Let {window} run for {amount} more time", "Increase the length in time of {window} by {amount}"),
    "shorter": ("Let {window} run for {amount} less time", "Reduce the length in time of {window} by {amount}"),
    "factor": ("I want {window} to play at {amount} speed", "Run {window} at {amount} the source rate"),
}
CROP = (
    "Crop {window}", "Extract {window}", "Keep only {window}",
    "Trim the clip to {window}", "Isolate {window} as a new clip",
    "Cut out a clip containing {window}", "Save me a clip with just {window}",
    "{window} is the only part I want to retain", "Pull out {window} and discard everything else",
)
VALIDATION_CROP = ("I want just {window} as a separate take", "Take {window} out as its own clip")
REPLACE = (
    "Replace {window} with {target}", "Swap {window} for {target}", "Put {target} in place of {window}",
    "Use {target} instead of the original action in {window}", "Substitute {target} for the action in {window}",
    "Change the movement in {window} to {target}", "Make the robot perform {target} in {window}",
    "{window}, insert {target} in place of what is there", "Remove the movement in {window} and put in {target}",
)
VALIDATION_REPLACE = (
    "Can {target} take the place of the movement in {window}",
    "Change what the robot does in {window} so that it performs {target}",
)
TARGETS = (
    "a brief squat", "a small jump", "a slow bow", "a left-hand wave", "a backward step",
    "two forward steps", "a turn to the left", "a pause while standing", "a short dance",
    "a deep crouch followed by rising", "a walk with raised arms", "a small sideways step",
    "a nod and a hand gesture", "a quick step and a turn", "a slow forward walk",
    "standing with both hands above its head", "a long lunge", "a wave of the right arm",
)
NEGATIVE = (
    "Can you smooth the motion {window}", "Change the motion {window}",
    "Show a plot of the speed {window}", "What's the speed {window}",
    "Which way is the robot moving {window}", "Could we see {window} again",
    "Can you make {window} more dramatic", "Lift the left hand {window} by {amount}",
    "Move the start point to another building", "The robot should look happier {window}",
    "Set the floor color to blue", "Make the timing of {window} different",
    "Don't shorten {window} by {amount}", "Do not change the speed of {window} by {amount}",
    "Never cut {window}", "We should not replace {window} with {target}",
    "Slow {window} down a little", "Can we have {window} slightly longer",
    "Speed it up by {amount}", "Replace the movement with {target}",
    "Show me {window} at {amount} without editing it",
    "Keep {window} exactly as it is", "Give it {amount} more time",
    "Crop {window} and then speed up {window} by {amount}",
    "I don't want a clip with just {window}", "Why was {window} cut",
)
VALIDATION_NEGATIVE = (
    "Play it back so I can inspect its path {window}", "Add markers to {window}",
    "I would rather not trim {window}", "Can you make it faster",
    "Could we add a little duration to {window}", "Should we leave the speed of {window} alone",
    "Do not swap {window} for {target}", "What if {window} were {amount} longer",
    "Repeat the entire movement twice", "Move the right wrist in {window}",
)
KEEP = (
    ", and leave [keep:the rest] as is", ", preserving [keep:everything outside that part]",
    ". Keep [keep:the unedited portions] intact", ", but leave [keep:everything else] unchanged",
    ", and keep [keep:the motion outside it] the same",
)
PROMPTS = ("", "", "", "Please ", "Could you ", "For this take, ", "I'd like you to ")


def number_words(value):
    whole = int(value)
    if whole < 20:
        word = SMALL[whole]
    else:
        tens = next(name for name, number in TENS.items() if number == whole // 10 * 10)
        word = tens + ("-" + SMALL[whole % 10] if whole % 10 else "")
    return word + (" and a half" if value != whole else "")


def rendered_number(rng, value, word_probability=0.3):
    return number_words(value) if rng.random() < word_probability else f"{value:g}"


def normalized_text(text):
    return text.casefold().rstrip(".!?")


def synthetic(size: int, seed: int, validation: bool = False, exclude=()):
    rng = random.Random(seed)
    seen = {normalized_text(text) for text in exclude}
    stop = len(seen) + size
    while len(seen) < stop:
        intent = rng.choices(("crop", "retime", "replace", "other"), (24, 41, 23, 23))[0]
        scope = rng.choices(tuple(SCOPES), (32, 18, 18, 10, 9, 6, 7))[0]
        if intent == "replace" and scope == "whole":
            scope = "absolute"
        change = rng.choice(tuple(RETIME)) if intent == "retime" else ""
        start = rng.choice((0, 0.5, 1, 1.2, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6))
        end = min(8.5, start + rng.choice((0.5, 1.0, 1.5, 1.75, 2, 2.25, 2.5, 3, 4)))
        length = rng.choice((0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7))
        percent = rng.choice((5, 8, 10, 12, 15, 16, 18, 20, 25, 30, 33, 35, 40, 45, 50, 60, 70))
        factor = rng.choice((0.45, 0.5, 0.65, 0.75, 0.8, 0.85, 0.9, 1.1, 1.25, 1.4, 1.5, 2))
        amount = (rng.choice((f"{factor:g}x", f"{factor:g}×", f"{factor:g} times")) if change == "factor"
                  else rendered_number(rng, percent) + rng.choice(("%", "%", " percent", " per cent")))
        n_start = rendered_number(rng, start) if start % 0.5 == 0 else f"{start:g}"
        n_end = rendered_number(rng, end) if end % 0.5 == 0 else f"{end:g}"
        n_length = rendered_number(rng, length)
        time_templates = VALIDATION_SCOPES if validation else SCOPES
        time_pattern = rng.choice(time_templates[scope])
        if "{start}s" in time_pattern:
            n_start, n_end = f"{start:g}", f"{end:g}"
        values = {
            "start": n_start, "end": n_end, "length": n_length,
            "amount": amount, "target": rng.choice(TARGETS),
        }
        marked = {key: f"[{key}:{value}]" for key, value in values.items()}
        marked["window"] = time_pattern.format(**marked)

        if intent == "retime":
            templates = (VALIDATION_RETIME if validation else RETIME)[change]
        elif intent == "crop":
            templates = VALIDATION_CROP if validation else CROP
        elif intent == "replace":
            templates = VALIDATION_REPLACE if validation else REPLACE
        else:
            templates = VALIDATION_NEGATIVE if validation else NEGATIVE
        template = rng.choice(templates)
        sentence = template.format(**marked)
        if rng.random() < 0.34 and intent in ("retime", "replace"):
            sentence += rng.choice(KEEP)
        if template[0] != "{" and rng.random() < 0.45 and intent != "other":
            sentence = rng.choice(PROMPTS) + sentence[0].lower() + sentence[1:]
        sentence += rng.choice(("", ".", ".", "?", "!"))
        if intent == "other":
            sentence = ANNOTATION.sub(r"\2", sentence)
            scope = ""
        example = annotated(sentence, intent, scope, change, "validation" if validation else "train")
        key = normalized_text(example.text)
        if key in seen:
            continue
        seen.add(key)
        yield example
