"""Fixed text relation annotations for the T2 corpus and a new family holdout."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re

from nlp_training_data import annotated, normalized_text
from semantic_corpus import PROJECT, ROOT as SEMANTIC, exclusions, gold_plan, scenarios
from structured_nlp import numeric_candidates
from train_semantic_nlp import corpus

ROOT = PROJECT / "outputs/relation-modeling"
PREDICATES = ("main", "complement", "preserve", "inside_target", "second", "negation", "condition")
ARGUMENTS = (
    "start",
    "end",
    "length",
    "amount",
    "target",
    "keep",
    "window",
    "other_range",
    "negation",
    "condition",
)
SCOPES = ("prefix", "suffix", "before", "after")
CHANGES = ("speed_up", "speed_down", "longer", "shorter", "factor")
RELATIONS = (
    "none",
    "start",
    "end",
    *SCOPES,
    "selection",
    "whole",
    *(f"{p}_{s}" for s in SCOPES for p in ("keep", "drop")),
    *CHANGES,
    "target",
    "preserve",
    "keep_other",
    "drop_other",
    "inside_target",
    "negates",
    "condition",
    "disjoint",
)

# Verbatim anchors in the authored T2 templates, in original variant order.
# An empty anchor masks that predicate rather than creating a fake span.
TRAIN_ANCHORS = {
    "edge-off": ("Include|removed", "Cut|leaving", "Include|removed", "Cut|leaving"),
    "named-side": ("Keep|dropping", "Drop|keeping", "Keep|dropping", "Drop|keeping"),
    "secondary-unsized": ("retain|Discard", "retain|Discard", "discard|Retain", "discard|Retain"),
    "passive": ("retained|excluded", "excluded|retained", "retained|excluded", "excluded|retained"),
    "retained-complement": ("", "", "Create a cut", "Create a cut"),
    "bound-order": ("Make a separate take", "", "include", "Take"),
    "verb-axis": ("Bump", "Cut", "Bump", "Cut", "Use"),
    "early-late": ("move", "move", "finish", "finish"),
    "relation-marker": ("give", "give", "give", "give"),
    "equal-duration-paraphrase": ("allow", "spend", "shave", "Give"),
    "outer-retime": ("Increase", "Increase|keep", "take|leave", "use|preserving"),
    "outside-replace": ("Switch", "Switch|left", "sub in|leave", "Replace|leaving"),
    "full-target": ("stand in", "put in", "Trade", "substitute"),
    "bounded-versus-steps": ("Put", "Put|crop", "show", "Replace|slow"),
    "single-versus-disjoint": ("Export", "Export", "Delete|splice", ""),
    "unsupported-control": ("Move|keeping", "Shift", "touch|don't", ""),
    "actionability": (
        "replace",
        "replace|sometime when it fits",
        "last",
        "Slow playback down|somewhere",
        "Export|without choosing a time yet",
    ),
    "selection-context": ("Reduce", "Reduce|at whatever time works", "switch", ""),
}

MARKER = re.compile(r"\[([a-z_]+)\|([^\]]+)\]")
TARGET_VERBS = re.compile(
    r"\b(?:walking|walks?|stepping|steps?|turning|turns?|hopping|hops?|rocking|reaching|"
    r"lifting|lowering|leaning|waving|bows?|bowing|marching|paus(?:e|ing)|standing|"
    r"raising|swaying|shifting|crouching|rising|nods?|nodding|squatting|planting|pivoting|"
    r"pointing|drifting|settling|holding|crossing|stamping|circling|sidestepping)\b",
    re.I,
)
WINDOW = re.compile(
    r"\b(?:opening|leading|first|initial|final|closing|last|trailing|"
    r"earlier than|later than|up to|past|before|after|highlighted|selected|selection|whole|entire)\b",
    re.I,
)
COMPLEMENT = re.compile(
    r"\b(?:the rest|what follows|what precedes(?: them)?|the portion that (?:follows|precedes it)|"
    r"the lead-in|the ending|whatever follows|whatever precedes them)\b",
    re.I,
)


def locate(text, phrase, blocked=()):
    for hit in re.finditer(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text, re.I):
        if not any(a < hit.end() and hit.start() < b for a, b in blocked):
            return hit.span()
    return None


def graph(text, spec, spans, marked, *, disjoint=False):
    intent, scope, *modifiers = spec.split()
    adjustment = next((x for x in modifiers if x in CHANGES), None)
    remove = "drop" in modifiers
    predicates = [s for s in marked if s[0] in PREDICATES]
    args = [
        s
        for s in [*spans, *marked]
        if s[0] in ARGUMENTS
        and not any(
            a <= s[1] and s[2] <= b and role == "target" and s[0] != "target"
            for role, a, b in spans
        )
    ]
    target = next(((a, b) for role, a, b in spans if role == "target"), None)
    if target and not any(role == "inside_target" for role, _, _ in predicates):
        predicates.extend(
            ("inside_target", m.start(), m.end()) for m in TARGET_VERBS.finditer(text, *target)
        )
    if scope in ("selection", "whole") and not any(x[0] == "window" for x in args):
        hint = WINDOW.search(text)
        if hint:
            args.append(("window", *hint.span()))
    if disjoint and not any(x[0] == "other_range" for x in args):
        args.extend(
            ("other_range", c.start, c.end) for c in numeric_candidates(text) if not c.amount
        )
    predicates = sorted(set(predicates), key=lambda s: s[1:])
    args = sorted(set(args), key=lambda s: s[1:])
    edges = []
    for i, (p, _, _) in enumerate(predicates):
        for j, (a, _, _) in enumerate(args):
            edge = None
            if p == "main":
                if a in ("start", "end", "target", "preserve"):
                    edge = a
                elif a == "length" and scope in SCOPES:
                    edge = f"{'drop' if remove else 'keep'}_{scope}" if intent == "crop" else scope
                elif a == "amount":
                    edge = adjustment
                elif a == "window" and scope in ("selection", "whole"):
                    edge = scope
                elif a == "other_range" and disjoint:
                    edge = "disjoint"
                elif a == "negation":
                    edge = "negates"
                elif a == "condition":
                    edge = "condition"
            elif p == "complement" and a == "other_range":
                edge = "keep_other" if remove else "drop_other"
            elif p == "preserve" and a == "keep":
                edge = "preserve"
            elif p == "inside_target" and a == "target":
                edge = "inside_target"
            elif p in ("negation", "condition") and p == a:
                edge = "negates" if p == "negation" else p
            if edge is not None:
                edges.append((i, j, edge))
    return {
        "predicates": predicates,
        "arguments": args,
        "edges": edges,
        "supervised": bool(predicates),
        "spec": spec,
    }


def template_graph(item, variant):
    c = item.row.command
    spec = " ".join((c.intent, c.scope or "-", c.change, "drop" if item.row.remove else "")).strip()
    group = item.family
    anchor, _, auxiliary = TRAIN_ANCHORS[group][variant].partition("|")
    blocked = [(a, b) for role, a, b in c.spans if role == "target"]
    explicit = []
    if anchor and (pos := locate(c.text, anchor, blocked)):
        explicit.append(("main", *pos))
    if auxiliary and (pos := locate(c.text, auxiliary, blocked)):
        auxiliary_role = (
            "complement"
            if group in ("edge-off", "named-side", "secondary-unsized", "passive")
            else (
                "preserve"
                if group in ("outer-retime", "outside-replace") or auxiliary == "keeping"
                else (
                    "condition"
                    if group in ("actionability", "selection-context")
                    else "negation" if auxiliary == "don't" else "second"
                )
            )
        )
        explicit.append((auxiliary_role, *pos))
        if auxiliary_role in ("condition", "negation"):
            explicit.append((auxiliary_role, *pos))
        if auxiliary_role == "complement":
            # Find the unquantified complementary object, excluding the numbered object.
            q = [m for m in COMPLEMENT.finditer(c.text) if abs(m.start() - pos[0]) < 38]
            if q:
                explicit.append(
                    ("other_range", *min(q, key=lambda m: abs(m.start() - pos[0])).span())
                )
    return graph(
        c.text,
        spec,
        c.spans,
        explicit,
        disjoint=group == "single-versus-disjoint" and variant in (1, 2),
    )


# Three independent numeric draws per family. Predicate markers name the author-
# identified span. Ordinary argument markers are the unchanged seven-head schema.
DEVELOPMENT = (
    (
        "boundary",
        (
            ("crop before", "Could you [main|save] what is prior to {n} seconds for delivery?"),
            ("crop after", "Could you [main|save] what is later than {n} seconds for delivery?"),
            (
                "crop before drop",
                "[main|Discard] what is prior to {n} seconds and [complement|retain] [other_range|the latter part].",
            ),
            (
                "crop after drop",
                "[main|Discard] what is later than {n} seconds and [complement|retain] [other_range|the earlier part].",
            ),
        ),
    ),
    (
        "inverted-object",
        (
            (
                "crop prefix",
                "[complement|Omit] [other_range|the tail] while you [main|extract] the initial {n} seconds.",
            ),
            (
                "crop suffix",
                "[complement|Omit] [other_range|the lead-in] while you [main|extract] the final {n} seconds.",
            ),
            (
                "crop prefix drop",
                "[complement|Save] [other_range|the tail] while you [main|omit] the initial {n} seconds.",
            ),
            (
                "crop suffix drop",
                "[complement|Save] [other_range|the lead-in] while you [main|omit] the final {n} seconds.",
            ),
        ),
    ),
    (
        "objects",
        (
            (
                "retime absolute speed_up",
                "From {s} to {e} seconds [main|raise] the playback rate by {p}.",
            ),
            (
                "retime absolute speed_down",
                "From {s} to {e} seconds [main|reduce] the playback rate by {p}.",
            ),
            (
                "retime absolute longer",
                "From {s} to {e} seconds [main|raise] the total running time by {p}.",
            ),
            (
                "retime absolute shorter",
                "From {s} to {e} seconds [main|reduce] the total running time by {p}.",
            ),
        ),
    ),
    (
        "target",
        (
            ("replace absolute", "During {s}–{e} seconds [main|trade] the current action for {t}."),
            (
                "replace absolute +",
                "During {s}–{e} seconds [main|trade] the current action for {t}, [preserve|leaving] {k} alone.",
            ),
            (
                "replace prefix +",
                "[main|Use] {t} in the opening {n} seconds and [preserve|keep] {k} as it was.",
            ),
            (
                "other -",
                "[main|Use] {t} in the opening {n} seconds, then [second|crop] the first second.",
            ),
        ),
    ),
    (
        "disjoint",
        (
            ("crop suffix", "[main|Export] the closing {n} seconds as its own cut."),
            (
                "other - disjoint",
                "[main|Export] a single cut using [other_range|the first {sn} seconds] and [other_range|the final {nn} seconds].",
            ),
            ("other -", "Please [negation|never] [main|export] the closing {n} seconds."),
            ("crop selection", "[main|Save] only [window|the selection] for {use}."),
        ),
    ),
    (
        "conditional",
        (
            ("replace after", "After {n} seconds, [main|put in] {t} instead of the current move."),
            (
                "replace before",
                "Before {n} seconds, [main|put in] {t} instead of the current move.",
            ),
            ("replace ? ", "[main|Put in] {t} [condition|whenever it will look best]."),
            (
                "retime ? ",
                "[main|Make] the lead-in {p} faster [condition|at some convenient time].",
            ),
        ),
    ),
    (
        "preserve",
        (
            ("retime before speed_up", "[main|Speed up] the material before {n} seconds by {p}."),
            (
                "retime before speed_up +",
                "[main|Speed up] the material before {n} seconds by {p} and [preserve|leave] {k} alone.",
            ),
            (
                "retime after shorter +",
                "[main|Shorten] the time needed after {n} seconds by {p}, [preserve|preserving] {k}.",
            ),
            (
                "other -",
                "[main|Speed up] the material before {n} seconds by {p}, then [second|replace] the last second.",
            ),
        ),
    ),
    (
        "absolute",
        (
            ("crop absolute", "For review [main|isolate] from {s} up to {e} seconds."),
            (
                "crop absolute",
                "For review [main|extract] the interval ending at {e} seconds and beginning at {s} seconds.",
            ),
            (
                "retime absolute factor",
                "For review [main|set] playback from {s} to {e} seconds to {f}.",
            ),
            (
                "other - disjoint",
                "For review [main|delete] [other_range|{sn} to {en} seconds] and [second|join] [other_range|the remaining pieces].",
            ),
        ),
    ),
)

TEST = (
    (
        "delivery",
        (
            (
                "crop before",
                "For the rehearsal copy [main|retain] the material preceding {n} seconds.",
            ),
            (
                "crop after",
                "For the rehearsal copy [main|retain] the material following {n} seconds.",
            ),
            (
                "crop before drop",
                "For the rehearsal copy [main|lose] the material preceding {n} seconds.",
            ),
            (
                "crop after drop",
                "For the rehearsal copy [main|lose] the material following {n} seconds.",
            ),
        ),
    ),
    (
        "front-back",
        (
            (
                "crop prefix",
                "[main|Use] just the front {n} seconds as the cut and [complement|bin] [other_range|the rest].",
            ),
            (
                "crop suffix",
                "[main|Use] just the back {n} seconds as the cut and [complement|bin] [other_range|the rest].",
            ),
            (
                "crop prefix drop",
                "[main|Bin] the front {n} seconds and [complement|use] [other_range|everything else] as the cut.",
            ),
            (
                "crop suffix drop",
                "[main|Bin] the back {n} seconds and [complement|use] [other_range|everything else] as the cut.",
            ),
        ),
    ),
    (
        "swap-clause",
        (
            (
                "crop before",
                "[complement|Remove] [other_range|the epilogue]. [main|Keep] what happens earlier than {n} seconds.",
            ),
            (
                "crop after",
                "[complement|Remove] [other_range|the prologue]. [main|Keep] what happens later than {n} seconds.",
            ),
            (
                "crop before drop",
                "[complement|Keep] [other_range|the epilogue]. [main|Remove] what happens earlier than {n} seconds.",
            ),
            (
                "crop after drop",
                "[complement|Keep] [other_range|the prologue]. [main|Remove] what happens later than {n} seconds.",
            ),
        ),
    ),
    (
        "editing-note",
        (
            (
                "crop before",
                "Editing note. The take [main|cuts off] at {n} seconds, right after the buildup.",
            ),
            (
                "crop after",
                "Editing note. The take [main|begins] at {n} seconds and runs all the way out.",
            ),
            ("crop prefix", "A complete excerpt of the opening, {n} seconds in all, is enough."),
            ("crop suffix", "A complete excerpt of the ending, {n} seconds in all, is enough."),
        ),
    ),
    (
        "reversed-bounds",
        (
            (
                "crop absolute",
                "Could the excerpt that [main|goes out] end at {e} seconds and start at {s}?",
            ),
            ("crop absolute", "The excerpt has a start at {s} seconds and a stop at {e} seconds."),
            (
                "retime absolute factor",
                "For the slice with endpoint {e} and onset {s} seconds, [main|set] playback to {f}.",
            ),
            (
                "replace absolute",
                "For the slice with endpoint {e} and onset {s} seconds, [main|use] {t} instead.",
            ),
        ),
    ),
    (
        "opposite-amount",
        (
            (
                "retime absolute speed_up",
                "In {s} to {e} seconds [main|nudge] the pace upward by {p}.",
            ),
            (
                "retime absolute speed_down",
                "In {s} to {e} seconds [main|nudge] the pace downward by {p}.",
            ),
            (
                "retime absolute longer",
                "In {s} to {e} seconds [main|nudge] the running time upward by {p}.",
            ),
            (
                "retime absolute shorter",
                "In {s} to {e} seconds [main|nudge] the running time downward by {p}.",
            ),
        ),
    ),
    (
        "finish-adjustment",
        (
            (
                "retime before shorter",
                "The material until {n} seconds should [main|take] {p} less screen time.",
            ),
            (
                "retime after shorter",
                "The material beyond {n} seconds should [main|take] {p} less screen time.",
            ),
            (
                "retime before longer",
                "The material until {n} seconds should [main|take] {p} extra screen time.",
            ),
            (
                "retime after longer",
                "The material beyond {n} seconds should [main|take] {p} extra screen time.",
            ),
        ),
    ),
    (
        "playback",
        (
            (
                "retime prefix speed_down",
                "[main|Play] the opening {n} seconds {p} beneath the recorded rate.",
            ),
            (
                "retime suffix speed_down",
                "[main|Play] the closing {n} seconds {p} beneath the recorded rate.",
            ),
            (
                "retime prefix speed_up",
                "[main|Play] the opening {n} seconds {p} above the recorded rate.",
            ),
            (
                "retime suffix speed_up",
                "[main|Play] the closing {n} seconds {p} above the recorded rate.",
            ),
        ),
    ),
    (
        "protected-motion",
        (
            (
                "retime before speed_down",
                "For footage prior to {n} seconds [main|slow] playback by {p}.",
            ),
            (
                "retime before speed_down +",
                "For footage prior to {n} seconds [main|slow] playback by {p}. [preserve|Maintain] {k} exactly.",
            ),
            (
                "retime after speed_down +",
                "For footage after {n} seconds [main|slow] playback by {p}. [preserve|Maintain] {k} exactly.",
            ),
            (
                "other -",
                "For footage prior to {n} seconds [negation|don't] [main|slow] playback by {p}.",
            ),
        ),
    ),
    (
        "fronted-constraint",
        (
            (
                "replace absolute +",
                "[preserve|Leave] {k} alone, and from {s} to {e} seconds [main|substitute] {t}.",
            ),
            (
                "replace absolute +",
                "From {s} to {e} seconds [main|substitute] {t}, while [preserve|leaving] {k} alone.",
            ),
            ("replace absolute", "From {s} to {e} seconds [main|substitute] {t}."),
            (
                "other -",
                "From {s} to {e} seconds [main|substitute] {t} and subsequently [second|trim] the opening.",
            ),
        ),
    ),
    (
        "joint-or-prompt",
        (
            ("replace prefix", "For the leading {n} seconds [main|make] the action {t}."),
            ("replace suffix", "For the trailing {n} seconds [main|make] the action {t}."),
            (
                "other -",
                "For the leading {n} seconds [main|freeze] just the knee joint while the move continues.",
            ),
            ("other -", "For the trailing {n} seconds [main|raise] the wrist joint only."),
        ),
    ),
    (
        "prompt-two-acts",
        (
            (
                "replace after",
                "Once the playhead passes {n} seconds, [main|insert] {t} in place of the original footage.",
            ),
            (
                "replace before",
                "Until the playhead reaches {n} seconds, [main|insert] {t} in place of the original footage.",
            ),
            ("replace selection", "In [window|the section I selected], [main|insert] {t} instead."),
            (
                "other -",
                "Once the playhead passes {n} seconds, [main|insert] {t}, and after that [second|speed up] the last second.",
            ),
        ),
    ),
    (
        "aside-two-edits",
        (
            (
                "replace absolute",
                "At the interval between {s} and {e} seconds, [main|drop in] {t}.",
            ),
            (
                "replace absolute +",
                "At the interval between {s} and {e} seconds, [main|drop in] {t} and [preserve|leave] {k} untouched.",
            ),
            (
                "other -",
                "At the interval between {s} and {e} seconds, [main|drop in] {t} and then [second|extract] the tail.",
            ),
            (
                "other -",
                "At the interval between {s} and {e} seconds, [negation|do not] [main|drop in] {t}.",
            ),
        ),
    ),
    (
        "nonconsecutive",
        (
            (
                "crop prefix",
                "The delivered video should [main|contain] the starting {n} seconds alone.",
            ),
            (
                "other - disjoint",
                "The delivered video should [main|contain] [other_range|the starting {nn} seconds] plus [other_range|the closing {sn} seconds].",
            ),
            (
                "other - disjoint",
                "[main|Create] a single export out of [other_range|the last {nn} seconds] together with [other_range|the first {sn} seconds].",
            ),
            (
                "crop suffix",
                "The delivered video should [main|contain] the closing {n} seconds alone.",
            ),
        ),
    ),
    (
        "two-window",
        (
            (
                "crop absolute",
                "[main|Pull] out the one run of footage between {s} and {e} seconds.",
            ),
            (
                "other - disjoint",
                "[main|Pull] out [other_range|the initial {sn} seconds] as well as [other_range|the tail after {en} seconds] in the same export.",
            ),
            (
                "other - disjoint",
                "[main|Remove] [other_range|the interior between {sn} and {en} seconds] and [second|save] [other_range|both remaining sides] together.",
            ),
            (
                "other -",
                "Tell me whether the portion between {s} and {e} seconds includes a landing.",
            ),
        ),
    ),
    (
        "negated-action",
        (
            (
                "crop before",
                "Editorial request. [main|Preserve] only the timeline prior to {n} seconds.",
            ),
            (
                "other -",
                "Editorial request. [negation|Do not] [main|cut away] the timeline prior to {n} seconds.",
            ),
            (
                "replace absolute",
                "Editorial request. [main|Substitute] {t} between {s} and {e} seconds.",
            ),
            (
                "other -",
                "Editorial request. We [negation|must not] [main|substitute] {t} between {s} and {e} seconds.",
            ),
        ),
    ),
    (
        "condition",
        (
            ("replace ? ", "[main|Insert] {t} [condition|when the rhythm suits it]."),
            ("replace prefix", "[main|Insert] {t} in lieu of the opening {n} seconds."),
            ("retime ? ", "The pace should [main|fall] by {p} [condition|wherever makes sense]."),
            ("retime prefix speed_down", "The opening {n} seconds should [main|play] {p} slower."),
        ),
    ),
    (
        "need-context",
        (
            ("crop selection", "For {use}, [main|extract] only [window|the selection]."),
            ("crop ? ", "For {use}, [main|extract] only [window|the marked interval]."),
            (
                "replace absolute ?",
                "For {s} through {e} seconds, [main|insert] an action [condition|that hasn't been picked].",
            ),
            (
                "retime absolute ?",
                "For {s} through {e} seconds, [main|stretch] the duration [condition|by an unspecified amount].",
            ),
        ),
    ),
    (
        "continue-or-remove",
        (
            (
                "crop after",
                "[main|Hold onto] what happens after {n} seconds and [complement|lose] [other_range|the intro].",
            ),
            (
                "crop after drop",
                "[main|Lose] what happens after {n} seconds and [complement|hold onto] [other_range|the intro].",
            ),
            (
                "crop before",
                "[main|Hold onto] what happens before {n} seconds and [complement|lose] [other_range|the ending].",
            ),
            (
                "crop before drop",
                "[main|Lose] what happens before {n} seconds and [complement|hold onto] [other_range|the ending].",
            ),
        ),
    ),
    (
        "full-move",
        (
            ("replace whole", "[main|Replace] the [window|entire recording] with {t}."),
            ("replace ? ", "[main|Replace] the recording with {t} [condition|when it will fit]."),
            ("retime whole factor", "[main|Run] the [window|entire recording] at {f}."),
            ("other -", "[negation|Please do not] [main|run] the recording at {f}."),
        ),
    ),
)

TARGETS = {
    "dev": (
        "tilting forward, then walking left with short steps",
        "a low bow followed by sidestepping twice",
        "a sharp pivot to the right while lowering both hands",
        "holding the elbows out, then pausing without turning",
        "shuffling back and then lifting the right elbow",
    ),
    "test": (
        "stepping sideways and then pointing gently over the left shoulder",
        "taking two deliberate backward steps and circling both wrists",
        "rocking from heel to toe before turning sharply to the right",
        "walking stiffly forward while raising one hand to chin height",
        "sidestepping three times and then settling into a low squat",
        "briefly bowing with feet planted, followed by a rightward shuffle",
    ),
}


def unmark(line):
    spans, pieces = [], []
    cursor = length = 0
    for hit in MARKER.finditer(line):
        prefix = line[cursor : hit.start()]
        pieces.extend((prefix, hit[2]))
        length += len(prefix)
        spans.append((hit[1], length, length + len(hit[2])))
        length += len(hit[2])
        cursor = hit.end()
    return "".join((*pieces, line[cursor:])), spans


def authored(split, count):
    import random

    rng = random.Random(83471 if split == "dev" else 62923)
    for family, members in DEVELOPMENT if split == "dev" else TEST:
        targets = rng.sample(TARGETS[split], count)
        lengths = rng.sample(range(20, 125), count)
        percentages = rng.sample((9, 14, 19, 23, 27, 29, 32, 38, 43), count)
        factors = rng.sample((57, 69, 86, 115, 131, 157), count)
        for i in range(count):
            s = Fraction(rng.randrange(12, 52), 20)
            e = s + Fraction(rng.randrange(28, 73), 20)
            n = Fraction(lengths[i], 20)
            p = percentages[i]
            f = Fraction(factors[i], 100)
            target = targets[i]
            keep = rng.choice(
                (
                    "the motion outside the change",
                    "the rest of the recording",
                    "all other footage",
                    "the surrounding motion",
                )
            )
            use = (
                "an assembly review",
                "the daily cut",
                "the timing review",
                "the backup copy",
                "a producer preview",
            )[i]
            fields = dict(
                s=f"[start:{float(s):g}]",
                e=f"[end:{float(e):g}]",
                n=f"[length:{float(n):g}]",
                p=f"[amount:{p}%]",
                f=f"[amount:{float(f):g}x]",
                t=f"[target:{target}]",
                k=f"[keep:{keep}]",
                sn=f"{float(s):g}",
                en=f"{float(e):g}",
                nn=f"{float(n):g}",
                use=use,
            )
            for spec, template in members:
                text, marked = unmark(template.format(**fields))
                c = annotated(text, "", "", "")
                # Strip existing BIO markup after relation markers, then project marked offsets.
                full = text
                markers = list(
                    re.finditer(r"\[(?:start|end|length|amount|target|keep):([^\]]+)\]", full)
                )

                def project(index):
                    amount = 0
                    for hit in markers:
                        if hit.start() >= index:
                            break
                        amount += max(0, min(index, hit.start(1)) - hit.start())
                        amount += max(0, min(index, hit.end()) - hit.end(1))
                    return index - amount

                marked = [(role, project(a), project(b)) for role, a, b in marked]
                c_intent, scope, *mods = spec.split()
                ready = scope not in ("?", "-") and "?" not in mods
                status = "ready" if ready else ("other" if scope == "-" else "incomplete")
                change = next((x for x in mods if x in CHANGES), "")
                remove = "drop" in mods
                gold = (
                    gold_plan(c_intent, scope, change, remove, "+" in mods, s, e, n, p, f, target)
                    if ready
                    else None
                )
                yield {
                    "instruction": c.text,
                    "gold": gold,
                    "selection_s": [float(s), float(e)] if scope == "selection" else None,
                    "family": f"{split}-{family}",
                    "group": family,
                    "contrast": f"{split}-{family}-{i}",
                    "annotation": {
                        "command": {
                            "text": c.text,
                            "intent": c_intent,
                            "scope": scope if ready else "",
                            "change": change,
                            "spans": c.spans,
                            "group": family,
                        },
                        "status": status,
                        "remove": remove,
                    },
                    "relation": graph(c.text, spec, c.spans, marked, disjoint="disjoint" in mods),
                }


def write(output):
    output.mkdir(parents=True)
    train = corpus(SEMANTIC / "corpus", "train-t2.jsonl")
    indices = Counter()
    relations = {}
    families = Counter()
    for item in scenarios("train", 73, 27109):
        variant = indices[item.contrast]
        indices[item.contrast] += 1
        relations[item.row.command.text] = template_graph(item, variant)
        families[item.family] += 1
    original = {r["command"]["text"] for r in train}
    assert set(relations) <= original
    # Legacy samples retain every seven-head label. They do not receive guessed relation labels.
    paired = [
        {"index": i, "relation": relations.get(r["command"]["text"])} for i, r in enumerate(train)
    ]
    data = {
        "train-relations": paired,
        "development": list(authored("dev", 5)),
        "frozen-test": list(authored("test", 3)),
    }
    blocked = {normalized_text(t) for group in exclusions() for t in group}
    blocked |= {normalized_text(t) for t in original}
    blocked |= {
        normalized_text(r["instruction"]) for r in corpus(SEMANTIC / "corpus", "frozen-test.jsonl")
    }
    for name in ("development", "frozen-test"):
        keys = {normalized_text(r["instruction"]) for r in data[name]}
        assert len(keys) == len(data[name]) and not keys.intersection(blocked)
        blocked.update(keys)
    meta = {
        "families": families,
        "predicates": PREDICATES,
        "arguments": ARGUMENTS,
        "relations": RELATIONS,
        "files": {},
    }
    for name, rows in data.items():
        path = output / f"{name}.jsonl"
        edge_types = Counter()
        predicate_types = Counter()
        supervised = 0
        n_edges = 0
        for row in rows:
            g = row["relation"]
            if g is None:
                continue
            supervised += g["supervised"]
            n_edges += bool(g["edges"])
            predicate_types.update(s[0] for s in g["predicates"])
            edge_types.update(s[2] for s in g["edges"])
        with path.open("x") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        meta["files"][name] = {
            "total": len(rows),
            "supervised": supervised,
            "with_edges": n_edges,
            "edge_counts": edge_types,
            "predicate_counts": predicate_types,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (output / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")


def load(directory, name):
    path = directory / f"{name}.jsonl"
    manifest = json.loads((directory / "manifest.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files"][name]["sha256"]:
        raise ValueError(f"Relations or test data changed: {path}")
    return [json.loads(line) for line in path.read_text().splitlines()]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=ROOT / "corpus")
    write(cli.parse_args().output)
