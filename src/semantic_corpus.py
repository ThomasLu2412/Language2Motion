"""Fixed semantic-family corpora, independent plan labels, and reproducible pairing."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random

from nlp_training_data import Example, annotated, held_out, normalized_text, rendered_number
from structured_nlp_data import StructuredExample, generated, training_pool
from train_hierarchical_nlp import MOTION, TEST_FILE
from train_structured_nlp import FRESH_TEST, PROJECT, expected

ROOT = PROJECT / "outputs/semantic-training"
HOLDOUT_140 = PROJECT / "examples/decision_holdout.tsv"
# Each family defines a contrast set. The numeric draw and target are shared by
# all variants in a group. Raw scope refers to the interval named by the text;
# gold scope is the interval actually retained after applying crop polarity.
TRAIN = (
    (
        "crop_polarity",
        "edge-off",
        (
            (
                "crop prefix keep",
                "Include the first {n} seconds in the excerpt, with the rest removed.",
            ),
            ("crop prefix drop", "Cut the first {n} seconds off the clip, leaving what follows."),
            (
                "crop suffix keep",
                "Include the last {n} seconds in the excerpt, with the rest removed.",
            ),
            (
                "crop suffix drop",
                "Cut the last {n} seconds off the clip, leaving what precedes them.",
            ),
        ),
    ),
    (
        "crop_polarity",
        "named-side",
        (
            (
                "crop before keep",
                "Keep the footage before {n} seconds, dropping the portion that follows.",
            ),
            (
                "crop before drop",
                "Drop the footage before {n} seconds, keeping the portion that follows.",
            ),
            (
                "crop after keep",
                "Keep the footage after {n} seconds, dropping the portion that precedes it.",
            ),
            (
                "crop after drop",
                "Drop the footage after {n} seconds, keeping the portion that precedes it.",
            ),
        ),
    ),
    (
        "crop_polarity",
        "secondary-unsized",
        (
            ("crop after keep", "Discard the lead-in and retain the action after {n} seconds."),
            ("crop before keep", "Discard the ending and retain the action before {n} seconds."),
            ("crop after drop", "Retain the lead-in and discard the action after {n} seconds."),
            ("crop before drop", "Retain the ending and discard the action before {n} seconds."),
        ),
    ),
    (
        "crop_polarity",
        "passive",
        (
            (
                "crop prefix keep",
                "I want the initial {n} seconds retained and whatever follows excluded.",
            ),
            (
                "crop prefix drop",
                "I want the initial {n} seconds excluded and whatever follows retained.",
            ),
            (
                "crop suffix keep",
                "I want the trailing {n} seconds retained and whatever precedes them excluded.",
            ),
            (
                "crop suffix drop",
                "I want the trailing {n} seconds excluded and whatever precedes them retained.",
            ),
        ),
    ),
    (
        "range",
        "retained-complement",
        (
            ("crop prefix keep", "For the deliverable the leading {n} seconds are enough."),
            ("crop suffix keep", "For the deliverable the closing {n} seconds are enough."),
            ("crop before keep", "Create a cut with just the material earlier than {n} seconds."),
            ("crop after keep", "Create a cut with just the material later than {n} seconds."),
        ),
    ),
    (
        "range",
        "bound-order",
        (
            (
                "crop absolute keep",
                "Make a separate take with a start of {s} seconds and an end of {e} seconds.",
            ),
            (
                "crop absolute keep",
                "I need the material ending at {e} seconds, with the cut starting at {s} seconds.",
            ),
            (
                "crop selection keep",
                "Only include the portion that has been highlighted for {use}.",
            ),
            ("crop absolute keep", "Take just the section bounded by {s} and {e} sec for export."),
        ),
    ),
    (
        "retime",
        "verb-axis",
        (
            ("retime absolute speed_up", "Bump the playback speed by {p} over {s} to {e} seconds."),
            (
                "retime absolute speed_down",
                "Cut the playback speed by {p} over {s} to {e} seconds.",
            ),
            ("retime absolute longer", "Bump the time spent by {p} over {s} to {e} seconds."),
            ("retime absolute shorter", "Cut the time spent by {p} over {s} to {e} seconds."),
            ("retime absolute factor", "Use {f} the regular pace from {s} to {e} seconds."),
        ),
    ),
    (
        "retime",
        "early-late",
        (
            ("retime prefix speed_up", "The first {n} seconds have to move {p} quicker."),
            ("retime prefix speed_down", "The first {n} seconds have to move {p} more slowly."),
            ("retime prefix shorter", "The first {n} seconds should finish {p} sooner."),
            ("retime prefix longer", "The first {n} seconds should finish {p} later."),
        ),
    ),
    (
        "retime",
        "relation-marker",
        (
            ("retime after shorter", "Past {n} seconds, give it {p} less time."),
            ("retime before shorter", "Up to {n} seconds, give it {p} less time."),
            ("retime after longer", "Past {n} seconds, give it {p} additional time."),
            ("retime before longer", "Up to {n} seconds, give it {p} additional time."),
        ),
    ),
    (
        "retime",
        "equal-duration-paraphrase",
        (
            ("retime suffix longer", "For the last {n} seconds, allow {p} extra playing time."),
            (
                "retime suffix longer",
                "The final {n} seconds ought to spend {p} longer on the screen.",
            ),
            ("retime suffix shorter", "For the last {n} seconds, shave {p} off playback time."),
            ("retime suffix factor", "Give the final {n} seconds a rate multiplier of {f}."),
        ),
    ),
    (
        "preserve",
        "outer-retime",
        (
            (
                "retime absolute speed_up",
                "Increase playback speed by {p} from {s} until {e} seconds.",
            ),
            (
                "retime absolute speed_up +",
                "Increase playback speed by {p} from {s} until {e} seconds; keep {rest} intact.",
            ),
            (
                "retime prefix shorter +",
                "Let the opening {n} seconds take {p} less time and leave {rest} alone.",
            ),
            (
                "retime suffix factor +",
                "For the last {n} seconds use {f} playback, preserving {rest}.",
            ),
        ),
    ),
    (
        "preserve",
        "outside-replace",
        (
            ("replace absolute", "Switch {s} through {e} seconds to {target}."),
            (
                "replace absolute +",
                "Switch {s} through {e} seconds to {target}, with {rest} left as it was.",
            ),
            (
                "replace prefix +",
                "For the first {n} seconds sub in {target} and leave {rest} untouched.",
            ),
            (
                "replace suffix +",
                "Replace the last {n} seconds with {target}, leaving {rest} unchanged.",
            ),
        ),
    ),
    (
        "compound_target",
        "full-target",
        (
            ("replace prefix", "Let {target} stand in for what happens in the first {n} seconds."),
            (
                "replace after",
                "In the part after {n} seconds, put in {target} instead of the current action.",
            ),
            (
                "replace absolute",
                "Trade the old movement between {s} and {e} seconds for {target}.",
            ),
            (
                "replace selection",
                "For {use}, in the highlighted section substitute {target} for the existing action.",
            ),
        ),
    ),
    (
        "compound_target",
        "bounded-versus-steps",
        (
            ("replace absolute", "Put {target} in place of what happens from {s} to {e} seconds."),
            (
                "other -",
                "Put {plain} in place of what happens from {sa} to {ea} seconds, then crop the final second.",
            ),
            (
                "replace suffix",
                "The last {n} seconds should show {target} in place of the previous action.",
            ),
            (
                "other -",
                "Replace the last {na} seconds with {plain} and slow the opening section down.",
            ),
        ),
    ),
    (
        "unsupported",
        "single-versus-disjoint",
        (
            ("crop prefix keep", "Export a clip with the opening {n} seconds on their own."),
            (
                "other -",
                "Export one clip consisting of the opening {na} seconds and the closing {ea} seconds.",
            ),
            ("other -", "Delete between {sa} and {ea} seconds and splice together what is left."),
            ("other -", "Find the average pace between {sa} and {ea} seconds without editing."),
        ),
    ),
    (
        "unsupported",
        "unsupported-control",
        (
            (
                "other -",
                "Move the robot's left wrist up during {sa} to {ea} seconds, keeping every other joint fixed.",
            ),
            ("other -", "Shift the course to a different destination after {na} seconds."),
            ("other -", "Please don't touch the opening {na} seconds."),
            (
                "other -",
                "Use either the first {na} seconds or the section from {sa} to {ea}; you decide.",
            ),
        ),
    ),
    (
        "missing",
        "actionability",
        (
            (
                "replace absolute",
                "Between {s} and {e} seconds replace the current action with {target}.",
            ),
            (
                "replace ? ",
                "For {use}, replace the current action with {target} sometime when it fits.",
            ),
            ("retime prefix ?", "Could the first {n} seconds last a little longer?"),
            ("retime ? ", "Slow playback down by {p} somewhere in the recording."),
            ("crop ? ", "Export a bit of the opening for {use} without choosing a time yet."),
        ),
    ),
    (
        "missing",
        "selection-context",
        (
            ("retime selection speed_down", "Reduce the speed of the selected portion by {p}."),
            ("retime ? ", "Reduce the speed by {p} at whatever time works."),
            ("replace ? ", "During the first {n} seconds switch to something different."),
            ("other -", "Does the marked section seem {pa} faster already?"),
        ),
    ),
)
# Validation and test use separate phrases, different target banks, and separate
# numeric seeds. Shared semantic labels are intentional.
DEV = (
    (
        "crop_polarity",
        "dev-leave",
        (
            ("crop prefix keep", "Leave just the opening {n} seconds for my copy."),
            ("crop prefix drop", "Leave out the opening {n} seconds from my copy."),
            ("crop suffix keep", "Leave just the closing {n} seconds for my copy."),
            ("crop suffix drop", "Leave out the closing {n} seconds from my copy."),
        ),
    ),
    (
        "crop_polarity",
        "dev-restrict",
        (
            ("crop before keep", "Restrict the output to footage prior to {n} seconds."),
            (
                "crop before drop",
                "Throw out footage prior to {n} seconds, then save the remainder.",
            ),
            ("crop after keep", "Restrict the output to footage past {n} seconds."),
            ("crop after drop", "Throw out footage past {n} seconds, then save the remainder."),
        ),
    ),
    (
        "range",
        "dev-excerpt",
        (
            (
                "crop absolute keep",
                "Generate a standalone extract with {s} seconds as the start and {e} seconds as the finish.",
            ),
            (
                "crop selection keep",
                "Use the currently marked portion exclusively in the clip for {use}.",
            ),
            (
                "crop after keep",
                "The new recording should start at {n} seconds and continue to the end.",
            ),
        ),
    ),
    (
        "retime",
        "dev-distribute",
        (
            (
                "retime absolute speed_up",
                "Raise the rate at which {s} to {e} seconds plays by {p}.",
            ),
            (
                "retime absolute speed_down",
                "Lower the rate at which {s} to {e} seconds plays by {p}.",
            ),
            ("retime absolute longer", "Add {p} to the running time from {s} to {e} seconds."),
            (
                "retime absolute shorter",
                "Remove {p} from the running time from {s} to {e} seconds.",
            ),
            (
                "retime absolute factor",
                "Apply a playback factor of {f} to the span from {s} to {e} seconds.",
            ),
        ),
    ),
    (
        "preserve",
        "dev-surround",
        (
            (
                "retime suffix longer +",
                "Please extend the duration of the last {n} seconds by {p} while keeping {rest} the same.",
            ),
            (
                "replace prefix +",
                "I'd like {target} instead for the initial {n} seconds; preserve {rest}.",
            ),
            ("retime suffix longer", "Please extend the duration of the last {n} seconds by {p}."),
        ),
    ),
    (
        "compound_target",
        "dev-sequence",
        (
            ("replace absolute", "Make the action from {s} to {e} seconds become {target}."),
            (
                "replace before",
                "Up to {n} seconds, show {target} rather than the current behavior.",
            ),
            ("replace selection", "For {use}, let the marked range consist of {target} instead."),
        ),
    ),
    (
        "unsupported",
        "dev-out-of-domain",
        (
            ("other -", "Estimate how far it travels during the final {na} seconds."),
            (
                "other -",
                "Make one excerpt out of the first {na} seconds plus the final {ea} seconds.",
            ),
            (
                "other -",
                "Crop at {sa} through {ea} seconds, and then insert {plain} in the closing second.",
            ),
            ("other -", "Set the elbow angle in the opening {na} seconds."),
        ),
    ),
    (
        "missing",
        "dev-underdefined",
        (
            ("retime prefix ?", "Make the first {n} seconds a little quicker."),
            ("replace ? ", "For {use}, use {target} at the right moment."),
            ("replace prefix ?", "Swap the first {n} seconds for some other motion."),
        ),
    ),
)
TEST = (
    (
        "crop_polarity",
        "test-archive-edge",
        (
            (
                "crop prefix keep",
                "For the archive copy I want only the leading {n} seconds included.",
            ),
            ("crop prefix drop", "For the archive copy I want the leading {n} seconds omitted."),
            (
                "crop suffix keep",
                "For the archive copy I want only the trailing {n} seconds included.",
            ),
            ("crop suffix drop", "For the archive copy I want the trailing {n} seconds omitted."),
        ),
    ),
    (
        "crop_polarity",
        "test-complement",
        (
            (
                "crop before keep",
                "The opening material preceding {n} seconds stays in the deliverable; lose the tail.",
            ),
            (
                "crop before drop",
                "The opening material preceding {n} seconds goes in the bin; leave the tail.",
            ),
            (
                "crop after keep",
                "The material following {n} seconds stays in the deliverable; lose the lead-in.",
            ),
            (
                "crop after drop",
                "The material following {n} seconds goes in the bin; leave the lead-in.",
            ),
        ),
    ),
    (
        "crop_polarity",
        "test-object-binding",
        (
            (
                "crop after keep",
                "Get rid of the introduction. What I want saved is what happens after {n} seconds.",
            ),
            (
                "crop before keep",
                "Get rid of the conclusion. What I want saved is what happens before {n} seconds.",
            ),
            (
                "crop after drop",
                "The introduction should stay. What I want gone is what happens after {n} seconds.",
            ),
            (
                "crop before drop",
                "The conclusion should stay. What I want gone is what happens before {n} seconds.",
            ),
        ),
    ),
    (
        "range",
        "test-ends",
        (
            (
                "crop before keep",
                "End the export at {n} seconds, including all the footage that leads up to it.",
            ),
            (
                "crop after keep",
                "Start the export at {n} seconds, including all the footage that comes next.",
            ),
            (
                "crop prefix keep",
                "I only need a self-contained cut of the beginning, {n} seconds of it.",
            ),
            (
                "crop suffix keep",
                "I only need a self-contained cut of the ending, {n} seconds of it.",
            ),
        ),
    ),
    (
        "range",
        "test-window-inverse",
        (
            (
                "crop absolute keep",
                "The deliverable is the window bracketed by {s} seconds at its start and {e} at its end.",
            ),
            (
                "crop absolute keep",
                "Deliver up to {e} seconds with {s} seconds as the starting point for the excerpt.",
            ),
            (
                "crop selection keep",
                "I'd like a separate file for {use} that contains just the picked passage.",
            ),
            (
                "crop absolute keep",
                "With the lead-in and tail both gone, leave the stretch from {s} through {e} seconds.",
            ),
        ),
    ),
    (
        "range",
        "test-retime-boundary",
        (
            (
                "retime before speed_down",
                "Play back at {p} below the normal speed until the {n}-second point.",
            ),
            (
                "retime after speed_down",
                "Play back at {p} below the normal speed past the {n}-second point.",
            ),
            (
                "retime before longer",
                "Allow {p} more time for the material that precedes {n} seconds.",
            ),
            (
                "retime after longer",
                "Allow {p} more time for the material that follows {n} seconds.",
            ),
        ),
    ),
    (
        "retime",
        "test-axis-contrast",
        (
            (
                "retime absolute speed_up",
                "For {s}–{e} seconds, push the rate of playback {p} higher.",
            ),
            (
                "retime absolute speed_down",
                "For {s}–{e} seconds, push the rate of playback {p} lower.",
            ),
            ("retime absolute longer", "For {s}–{e} seconds, push the running time {p} higher."),
            ("retime absolute shorter", "For {s}–{e} seconds, push the running time {p} lower."),
        ),
    ),
    (
        "retime",
        "test-fractional-window",
        (
            (
                "retime prefix factor",
                "Set the leading {n} seconds to a factor of {f} relative to the source.",
            ),
            (
                "retime suffix factor",
                "Set the trailing {n} seconds to a factor of {f} relative to the source.",
            ),
            ("retime prefix speed_up", "The initial {n} seconds ought to pass {p} more quickly."),
            ("retime suffix speed_down", "The closing {n} seconds ought to pass {p} more slowly."),
        ),
    ),
    (
        "retime",
        "test-time-budget",
        (
            (
                "retime absolute longer",
                "Allocate {p} additional time to the portion that starts at {s} and ends at {e} seconds.",
            ),
            (
                "retime absolute shorter",
                "Allocate {p} less time to the portion that starts at {s} and ends at {e} seconds.",
            ),
            (
                "retime selection factor",
                "I want the selected interval played with a speed multiplier of {f}.",
            ),
            ("retime whole longer", "Let the recording as a whole occupy {p} more time."),
        ),
    ),
    (
        "preserve",
        "test-preserve-contrast",
        (
            (
                "retime prefix speed_down",
                "The pace of the beginning should drop by {p} for {n} seconds.",
            ),
            (
                "retime prefix speed_down +",
                "The pace of the beginning should drop by {p} for {n} seconds. Keep {rest} as it was.",
            ),
            (
                "retime suffix shorter +",
                "Reduce the time needed for the ending {n} seconds by {p}, without changing {rest}.",
            ),
            (
                "retime absolute speed_up +",
                "Play back {p} faster over the segment starting at {s} and ending at {e} seconds; leave {rest} intact.",
            ),
        ),
    ),
    (
        "preserve",
        "test-preserve-target",
        (
            (
                "replace absolute",
                "What I'd rather see from {s} to {e} seconds is {target} in place of this motion.",
            ),
            (
                "replace absolute +",
                "What I'd rather see from {s} to {e} seconds is {target}, with {rest} preserved.",
            ),
            (
                "replace before +",
                "Up until {n} seconds the revised movement is {target}. Keep {rest} as before.",
            ),
            (
                "replace after +",
                "After the {n}-second mark, replace the movement with {target} but leave {rest} alone.",
            ),
        ),
    ),
    (
        "compound_target",
        "test-whole-target",
        (
            ("replace prefix", "The opening {n} seconds need a new movement, namely {target}."),
            ("replace suffix", "The ending {n} seconds need a new movement, namely {target}."),
            (
                "replace absolute",
                "For the section extending from {s} to {e} seconds, the substitute action is {target}.",
            ),
            (
                "replace selection",
                "Use {target} in substitution for the original action within the selection.",
            ),
        ),
    ),
    (
        "compound_target",
        "test-internal-and-external",
        (
            (
                "replace absolute",
                "At {s} through {e} seconds swap the existing sequence for {target}.",
            ),
            (
                "other -",
                "At {sa} through {ea} seconds swap the sequence for {plain}, and then retime the ending to 0.8x.",
            ),
            (
                "replace suffix",
                "For the closing {n} seconds I'd prefer the movement to be {target}.",
            ),
            (
                "other -",
                "For the closing {na} seconds swap in {plain}, then extract the initial section.",
            ),
        ),
    ),
    (
        "unsupported",
        "test-disjoint",
        (
            (
                "crop prefix keep",
                "The leading {n} seconds should make up the entire exported excerpt.",
            ),
            (
                "other -",
                "Make the exported excerpt out of the leading {na} seconds plus the final {ea} seconds.",
            ),
            ("other -", "Take out {sa} to {ea} seconds in the middle and connect the fragments."),
            ("other -", "Could you list the turns that occur in the leading {na} seconds?"),
        ),
    ),
    (
        "unsupported",
        "test-control-alternatives",
        (
            (
                "other -",
                "Hold the left knee fixed and shift only the right shoulder between {sa} and {ea} seconds.",
            ),
            ("other -", "Rotate the scene to face a new direction after {na} seconds."),
            ("other -", "I only wanted to view motion after {na} seconds, without making an edit."),
            (
                "other -",
                "I haven't picked between trimming before {na} seconds and trimming after it.",
            ),
        ),
    ),
    (
        "missing",
        "test-uncertain-time",
        (
            ("replace suffix", "Show {target} instead for the final {n} seconds."),
            ("replace ? ", "Show {target} instead at whichever instant will look good."),
            ("retime suffix ?", "Can the ending {n} seconds go a little slower?"),
            ("retime ? ", "Turn the rate down by {p} at a suitable time."),
        ),
    ),
    (
        "missing",
        "test-unsupplied-object",
        (
            (
                "replace absolute ?",
                "In the span from {s} to {e} seconds swap in a different action, which I'll decide later.",
            ),
            ("crop ? ", "Can you give me an excerpt of the useful bit for {use}?"),
            ("retime prefix ?", "Give the leading {n} seconds a bit more time."),
            (
                "other -",
                "What if the pace were changed by {pa} during {sa} to {ea} seconds? Just tell me.",
            ),
        ),
    ),
    (
        "unsupported",
        "test-polarity-none",
        (
            ("crop before keep", "For the shorter copy, retain all material prior to {n} seconds."),
            (
                "crop before drop",
                "For the shorter copy, discard all material prior to {n} seconds.",
            ),
            ("other -", "For the shorter copy, do not discard material prior to {na} seconds."),
            ("other -", "How much material occurs prior to {na} seconds in this copy?"),
        ),
    ),
)
TARGETS = {
    "train": (
        "a deliberate step backward followed by turning left",
        "marching slowly then crossing both forearms",
        "a forward lunge with the right wrist above shoulder height",
        "stepping twice to the left and pausing upright",
        "swinging the left arm forward while taking short steps",
        "a shallow crouch then standing with folded arms",
        "a pronounced nod followed by looking down to the right",
        "a quiet shuffle backward without moving either arm",
        "walking with the palms raised then pivoting clockwise",
        "a small hop forward followed by leaning to the left",
        "stepping sideways while gradually raising the right elbow",
        "a deep bow and a slow return to standing",
        "a smooth shoulder turn followed by three uneven steps",
        "a wide side step then an open hand aimed forward",
        "brisk marching backward followed by lowering both hands",
        "standing and slowly raising one arm above the head",
    ),
    "dev": (
        "tilting the upper body slightly forward then facing left",
        "lifting both hands and shuffling to the right",
        "one exaggerated step backward with the hands low",
        "very slowly bending the knees and rising with palms open",
        "placing its left foot forward then looking over the right shoulder",
        "a wide turn followed by a short kneel",
    ),
    "test": (
        "briskly marching forward then planting the right foot",
        "a slight lean backward with the left hand raised",
        "a wide step to the right followed by a pronounced shoulder dip",
        "lifting the right forearm and slowly shuffling backward",
        "a quick turn to the left then pausing with both arms down",
        "two steps forward while opening the left hand",
        "slowly lowering into a squat then shifting weight to the right",
        "a shallow bow followed by looking leftward",
        "reaching forward with both hands before stepping back",
        "turning the torso right while moving sideways",
        "a gradual rise from kneeling with the right hand steady",
        "walking backward with the palms turned outward",
    ),
}
PRESERVE = {
    "train": (
        "the rest",
        "the surrounding trajectory",
        "everything outside that interval",
        "the remaining motion",
    ),
    "dev": ("the motion outside the edit", "the remainder", "the rest of the recording"),
    "test": (
        "the rest of the motion",
        "the surrounding footage",
        "everything outside this slice",
        "all other footage",
    ),
}


@dataclass(frozen=True)
class Item:
    row: StructuredExample
    family: str
    contrast: str
    selection: list | None
    gold: dict | None


def gold_plan(intent, scope, change, remove, kept, start, end, length, percent, factor, target):
    duration = Fraction("9.1")
    bounds = {
        "absolute": (start, end),
        "selection": (start, end),
        "prefix": (0, length),
        "suffix": (duration - length, duration),
        "before": (0, length),
        "after": (length, duration),
        "whole": (0, duration),
    }
    a, b = bounds[scope]
    if remove:
        assert (a == 0) != (b == duration)
        a, b = (b, duration) if a == 0 else (0, a)
    assert 0 <= a < b <= duration
    args = {}
    if intent == "replace":
        assert Fraction("0.5") <= b - a <= 10
        args["prompt"] = target
    elif intent == "retime":
        p = Fraction(percent, 100)
        args["speed_factor"] = float(
            {
                "speed_up": 1 + p,
                "speed_down": 1 - p,
                "longer": 1 / (1 + p),
                "shorter": 1 / (1 - p),
                "factor": factor,
            }[change]
        )
    return {
        "operation": intent,
        "scope": {"start_s": float(a), "end_s": float(b)},
        "parameters": args,
        "preserve_outside": kept,
    }


def scenarios(split, count, seed):
    bank = {"train": TRAIN, "dev": DEV, "test": TEST}[split]
    rng = random.Random(seed)
    seen = set()
    uses = tuple(
        f"{a} {b}"
        for a in (
            "a quick",
            "a close",
            "an initial",
            "the last",
            "a side-by-side",
            "a technical",
            "a short",
            "a second",
            "a still-frame",
            "a working",
            "a rough",
            "a detailed",
        )
        for b in (
            "review",
            "replay",
            "comparison",
            "preview",
            "inspection",
            "check",
            "walkthrough",
            "demo",
        )
    )
    for group, family, variants in bank:
        emitted = 0
        attempts = 0
        while emitted < count:
            attempts += 1
            if attempts > count * 2500:
                raise ValueError(f"Not enough distinct combinations in {family}.")
            # Shared parameters define a minimal semantic contrast group.
            s = Fraction(rng.randrange(8, 66), 20)
            e = s + Fraction(rng.randrange(25, 69), 20)
            n = Fraction(rng.randrange(16, 84), 20)
            p = rng.choice((8, 12, 15, 18, 20, 22, 25, 28, 30, 35, 40, 45, 55))
            f = Fraction(rng.choice((52, 61, 70, 78, 83, 90, 110, 125, 135, 145, 165)), 100)
            target = rng.choice(TARGETS[split])

            def display(v):
                return (
                    rendered_number(rng, float(v), 0.42)
                    if (v * 2).denominator == 1
                    else f"{float(v):g}"
                )

            sa, ea, na = (display(x) for x in (s, e, n))
            pa = rendered_number(rng, p, 0.4) + rng.choice(("%", " percent", " per cent"))
            fields = dict(
                sa=sa,
                ea=ea,
                na=na,
                pa=pa,
                plain=target,
                use=rng.choice(uses),
                s=f"[start:{sa}]",
                e=f"[end:{ea}]",
                n=f"[length:{na}]",
                p=f"[amount:{pa}]",
                f=f"[amount:{float(f):g}{rng.choice(('x','×',' times'))}]",
                target=f"[target:{target}]",
                rest=f"[keep:{rng.choice(PRESERVE[split])}]",
            )
            members = []
            for spec, template in variants:
                intent, scope, *modifiers = spec.split()
                status = (
                    "other"
                    if scope == "-"
                    else ("incomplete" if scope == "?" or "?" in modifiers else "ready")
                )
                change = next(
                    (
                        c
                        for c in modifiers
                        if c in ("speed_up", "speed_down", "longer", "shorter", "factor")
                    ),
                    "",
                )
                remove = "drop" in modifiers
                kept = "+" in modifiers
                gold = (
                    gold_plan(intent, scope, change, remove, kept, s, e, n, p, f, target)
                    if status == "ready"
                    else None
                )
                text = template.format(**fields)
                entry = annotated(text, intent, scope if status == "ready" else "", change, group)
                selection = [float(s), float(e)] if scope == "selection" else None
                members.append(
                    Item(
                        StructuredExample(entry, status, remove),
                        family,
                        f"{split}:{family}:{emitted}",
                        selection,
                        gold,
                    )
                )
            keys = {normalized_text(m.row.command.text) for m in members}
            # Some unsupported templates don't mention every drawn variable.
            if len(keys) != len(members) or seen.intersection(keys):
                continue
            seen.update(keys)
            emitted += 1
            yield from members


def item_json(entry):
    return {
        "group": entry.row.command.group,
        "instruction": entry.row.command.text,
        "gold": entry.gold,
        "selection_s": entry.selection,
        "family": entry.family,
        "contrast": entry.contrast,
        "annotation": asdict(entry.row),
    }


def exclusions():
    old = [e.text for path in (FRESH_TEST, TEST_FILE) for e in held_out(path)]
    previous = [
        line.split("\t")[1]
        for line in HOLDOUT_140.read_text().splitlines()
        if line and not line.startswith("#")
    ]
    return old, previous


def has_preservation(row):
    return any(role == "keep" for role, _, _ in row.command.spans)


def retain_basics(original, extra):
    head, tail = original[: 12800 - len(extra)], original[12800 - len(extra) :]
    alternatives = defaultdict(list)

    def stratum(row):
        return row.command.intent, row.status, row.command.scope, row.command.change

    for row in reversed(tail):
        if has_preservation(row):
            alternatives[stratum(row)].append(row)
    remaining = 2400 - sum(map(has_preservation, head + extra))
    for index in reversed(range(len(head))):
        row = head[index]
        candidates = alternatives[stratum(row)]
        if remaining and candidates and not has_preservation(row):
            head[index] = candidates.pop()
            remaining -= 1
    if remaining:
        raise ValueError("Could not retain enough preservation examples.")
    return head


def make(output):
    output.mkdir(parents=True, exist_ok=True)
    old, previous = exclusions()
    legacy_dev = list(generated(420, 21941, validation=True, exclude=old))
    original = training_pool(9600, 24071, exclude=(*old, *(e.command.text for e in legacy_dev)))
    test = list(scenarios("test", 3, 28351))
    dev = list(scenarios("dev", 12, 29989))
    # Fixed mix. This preserves a substantial sampling of the previous data.
    extra = list(scenarios("train", 73, 27109))
    rng = random.Random(30637)
    rng.shuffle(original)
    forbidden = {normalized_text(t) for t in old + previous}
    dev_keys = {normalized_text(e.row.command.text) for e in dev}
    test_keys = {normalized_text(e.row.command.text) for e in test}
    assert not (dev_keys & test_keys or (dev_keys | test_keys) & forbidden)
    blocked = forbidden | dev_keys | test_keys
    extra = [item for item in extra if normalized_text(item.row.command.text) not in blocked]
    t2extra = [i.row for i in extra]
    keys = {normalized_text(r.command.text) for r in t2extra}
    supporting = [e for e in original if normalized_text(e.command.text) not in (keys | blocked)]
    t2 = t2extra + retain_basics(supporting, t2extra)
    assert len(t2) == len(original) == 12800
    assert not {normalized_text(r.command.text) for r in original} & blocked
    stable_dev = [
        Item(
            r,
            "legacy-validation",
            f"legacy{j}",
            MOTION["selection_s"] if r.command.scope == "selection" else None,
            expected(r),
        )
        for j, r in enumerate(legacy_dev[:84])
    ]
    validation = [*dev, *stable_dev]
    for name, data in (
        ("train-t1", (asdict(r) for r in original)),
        ("train-t2", (asdict(r) for r in t2)),
        ("development", map(item_json, validation)),
        ("frozen-test", map(item_json, test)),
    ):
        path = output / (name + ".jsonl")
        with path.open("x") as stream:
            for value in data:
                stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
    meta = {
        "T1": summary(original, 0, 0),
        "T2": summary(t2, len(TRAIN), len({i.contrast for i in extra})),
        "T2_new": len(t2extra),
        "T2_retained": len(t2) - len(t2extra),
        "dev_count": len(validation),
        "dev_new": len(dev),
        "dev_families": len(DEV),
        "test_count": len(test),
        "test_families": len(TEST),
        "test_group_count": len({i.contrast for i in test}),
        "test_valid": sum(i.gold is not None for i in test),
        "test_groups": dict(Counter(i.row.command.group for i in test)),
        "hashes": {
            name: hashlib.sha256((output / name).read_bytes()).hexdigest()
            for name in (
                "train-t1.jsonl",
                "train-t2.jsonl",
                "development.jsonl",
                "frozen-test.jsonl",
            )
        },
        "provenance": "Authored English template banks and synthetic numeric/target substitutions. No user recordings.",
    }
    with (output / "corpus.json").open("x") as stream:
        json.dump(meta, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps(meta, ensure_ascii=False))


def summary(rows, new_families, contrast):
    texts = {normalized_text(row.command.text) for row in rows}
    return {
        "size": len(rows),
        "duplicates": len(rows) - len(texts),
        "new_families": new_families,
        "contrast_groups": contrast,
        "intent": dict(Counter(r.command.intent for r in rows)),
        "status": dict(Counter(r.status for r in rows)),
        "ready_scope": dict(Counter(r.command.scope for r in rows if r.status == "ready")),
        "ready_adjustment": dict(Counter(r.command.change for r in rows if r.command.change)),
        "crop_drop": sum(r.remove for r in rows if r.status == "ready"),
        "keep": sum(map(has_preservation, rows)),
    }


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def annotation(data):
    input_row = data["command"]
    return StructuredExample(
        Example(**{**input_row, "spans": tuple(map(tuple, input_row["spans"]))}),
        data["status"],
        data["remove"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=ROOT / "corpus")
    make(cli.parse_args().output)
