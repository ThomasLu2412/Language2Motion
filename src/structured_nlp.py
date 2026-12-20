"""Hierarchical parser with complete number spans and explicit edit relations."""

from dataclasses import dataclass
import itertools
from pathlib import Path
import re

import torch
from torch import nn

from numeric_language import COMPOUND_TIME, compound_seconds

from hierarchical_nlp import (
    ENCODER_DIR, INTENTS, MAX_TOKENS, SCOPES, TAGS,
    EditHeads, Semantics, can_assist, number, should_assist, to_plan, tokenizer_and_encoder,
)


AXES = ("speed", "duration", "factor")
DIRECTIONS = ("increase", "decrease")
STATUSES = ("ready", "incomplete", "other")
TIME_ROLES = ("start", "end", "length")
NUMERIC_ROLES = (*TIME_ROLES, "amount")
WORD_UNITS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).replace(" ", "|")
WORD_TENS = "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
NUMERIC = re.compile(
    rf"(?<![\w.])(?P<value>[+-]?(?:\d+(?:\.\d+)?|\.\d+)|"
    rf"(?:(?:{WORD_TENS})(?:[ -](?:{WORD_UNITS}))?|(?:{WORD_UNITS}))(?: and a half)?|(?:(?:a )?half))"
    r"(?P<unit>\s*(?:%|percent\b|per cent\b|×|x\b|times\b|seconds?\b|secs?\b|s\b))?"
    r"(?!\w|\.\d)",
    re.I,
)
SELECTION = re.compile(r"\b(?:selected|selection|highlighted|marked|picked)\b|\bthis (?:part|segment|section|range)\b", re.I)
WHOLE = re.compile(
    r"\b(?:whole|entire|full|all of|every part|start to finish|clip as a whole|complete|throughout)\b"
    r"|\b(?:this|the) (?:clip|motion|recording|sequence|take)\b",
    re.I,
)
PROMPT_WORD = re.compile(r"[a-z]+", re.I)
NON_ACTION = {"a", "an", "the", "it", "this", "that", "something", "anything", "else", "of", "and", "or"}


class StructuredEditHeads(EditHeads):
    def __init__(self):
        super().__init__()
        self.change = self.mlp(1568, len(AXES))
        self.direction = self.mlp(1568, len(DIRECTIONS))
        self.crop_mode = self.mlp(1568, 2)
        self.actionability = self.mlp(768, len(STATUSES))

    def forward(self, hidden, tokens):
        intent, arguments, scope, amount = self.representations(hidden, tokens)
        return (intent, arguments, self.scope(scope), self.change(amount), self.direction(amount),
                self.crop_mode(scope), self.actionability(hidden[:, 0]))


@dataclass(frozen=True)
class Candidate:
    value: str
    unit: str
    start: int
    end: int
    evidence: tuple[int, int] | None = None

    @property
    def amount(self):
        return self.unit in ("%", "percent", "per cent", "x", "×", "times")


def numeric_candidates(text, *, compound_numbers=False):
    compounds = [
        Candidate(compound_seconds(match), "seconds", *match.span(),
                  evidence=match.span("half") if match["half"] else None)
        for match in COMPOUND_TIME.finditer(text)
    ] if compound_numbers else []
    candidates = list(compounds)
    for match in NUMERIC.finditer(text):
        if any(match.start() < item.end and match.end() > item.start for item in compounds):
            continue
        value = match["value"]
        # An en dash or a hyphen between digits is an interval separator.
        if value.startswith("-") and re.search(r"\d\s*$", text[:match.start()]):
            value = value[1:]
        unit = (match["unit"] or "").lower().strip()
        try:
            number(value)
        except ValueError:
            continue
        candidates.append(Candidate(value, unit, match.start(), match.end()))
    return sorted(candidates, key=lambda item: item.start)


def token_groups(text, offsets):
    for match in re.finditer(r"\w+(?:['’–-]\w+)*", text):
        left, right = match.span()
        ids = [i for i, (a, b) in enumerate(offsets) if a < right and left < b]
        if ids:
            yield ids, left, right


def best_span(text, groups, logs, role, *, excluded=(), evidence=False):
    """Highest-scoring single contiguous span, aligned to source word boundaries."""
    begin = TAGS.index("B-" + role)
    inside = begin + 1
    best = (0.25, "")
    active_score = float("-inf")
    active_start = 0
    # Compute a tied span decision rather than assembling independent BIO runs.
    for ids, left, right in groups:
        if any(left < end and start < right for start, end in excluded):
            active_score = float("-inf")
            continue
        start_score = logs[ids[0]][begin] + sum(logs[i][inside] for i in ids[1:])
        continuation = sum(logs[i][inside] for i in ids)
        reference = sum(logs[i][0] for i in ids)
        extension = active_score + continuation - reference
        if start_score - reference > extension:
            active_score, active_start = start_score - reference, left
        else:
            active_score = extension
        if active_score > best[0]:
            phrase = text[active_start:right].strip(" ,.;!?")
            if not evidence or any(w.lower() not in NON_ACTION for w in PROMPT_WORD.findall(phrase)):
                best = (active_score, phrase)
    return best[1]


def numeric_roles(text, offsets, logs, scope, operation, axis, *, bound=None, diagnostics=None, compound_numbers=False):
    time_slots = (
        ("start", "end") if scope == "absolute" else
        ("length",) if scope in ("prefix", "suffix", "before", "after") else ()
    )
    candidates = numeric_candidates(text, compound_numbers=compound_numbers)
    selected = {}
    for roles, source in (
        (time_slots, [c for c in candidates if not c.amount]),
        (("amount",) if operation == "retime" else (),
         [c for c in candidates if c.amount and ((axis == "factor") == (c.unit in ("x", "×", "times")))]),
    ):
        if not roles:
            continue
        if len(source) < len(roles):
            if diagnostics is not None:
                diagnostics["numeric"] = {"reason": "missing_candidates", "roles": roles}
            return None

        def score(item, role):
            left, right = item.evidence or (item.start, item.end)
            indices = [i for i, (a, b) in enumerate(offsets) if a < right and left < b]
            start = TAGS.index("B-" + role)
            return sum(max(logs[i][start], logs[i][start + 1]) - logs[i][0] for i in indices) / max(1, len(indices))

        choices = list(itertools.permutations(source, len(roles)))
        combinations = [tuple(score(item, role) for item, role in zip(items, roles)) for items in choices]
        order = sorted(range(len(choices)), key=lambda i: sum(combinations[i]), reverse=True)
        winner = order[0]
        if diagnostics is not None:
            diagnostics.setdefault("numeric_batches", []).append({
                "roles": roles,
                "choices": [(item.value, item.unit, item.start, item.end) for item in choices[winner]],
                "scores": combinations[winner],
                "margin": sum(combinations[winner]) - sum(combinations[order[1]]) if len(order) > 1 else None,
            })
        if min(combinations[winner]) < -1.25:
            if diagnostics is not None:
                diagnostics["numeric"] = {"reason": "weak_binding", "roles": roles}
            return None
        if len(order) > 1 and sum(combinations[winner]) - sum(combinations[order[1]]) < 0.5:
            if diagnostics is not None:
                diagnostics["numeric"] = {"reason": "ambiguous_binding", "roles": roles}
            return None
        for item, role in zip(choices[winner], roles):
            suffix = item.unit if item.unit in ("x", "×", "%") else " " + item.unit
            selected[role] = [item.value + (suffix if role == "amount" else "")]
            if bound is not None:
                bound.append((item.start, item.end))
    return selected


def decode_plan(text, offsets, outputs, motion, threshold=0.65, confidence_floor=0.6, *,
                guarded=False, diagnostics=None, compound_numbers=False):
    """Decode one grounded plan and the evidence used to produce it."""
    if not can_assist(text):
        return None
    intent, arguments, scope, axis, direction, crop, status = outputs

    def choose(logits, labels):
        probabilities = logits.softmax(-1)
        index = int(probabilities.argmax())
        return labels[index], float(probabilities[index])

    operation, p_intent = choose(intent, INTENTS)
    applicability, p_ready = choose(status, STATUSES)
    kind, p_scope = choose(scope, SCOPES)
    metric, p_axis = choose(axis, AXES)
    motion_direction, p_direction = choose(direction, DIRECTIONS)
    remove, p_crop = choose(crop, (False, True))
    if diagnostics is not None:
        names = ("intent", "scope", "axis", "direction", "remove", "actionability")
        diagnostics["heads"] = dict(zip(names,
            ((operation, p_intent), (kind, p_scope), (metric, p_axis), (motion_direction, p_direction),
             (remove, p_crop), (applicability, p_ready)),
        ))
        diagnostics["head_probabilities"] = {
            name: dict(zip(map(str, labels), logits.softmax(-1).tolist()))
            for name, labels, logits in zip(
                names, (INTENTS, SCOPES, AXES, DIRECTIONS, (False, True), STATUSES),
                (intent, scope, axis, direction, crop, status),
            )
        }

    def reject(reason):
        if diagnostics is not None:
            diagnostics["reason"] = reason
        return None

    if applicability != "ready" or operation == "other" or p_ready < threshold:
        return reject("actionability_or_intent")
    if min(p_intent, p_scope) < confidence_floor:
        return reject("low_intent_or_scope_confidence")
    if operation == "retime" and (p_axis < confidence_floor or (metric != "factor" and p_direction < confidence_floor)):
        return reject("low_change_confidence")
    if kind == "whole" and not WHOLE.search(text):
        return reject("whole_scope_not_explicit")
    if guarded:
        from edit_decision import EXPLICIT_WHOLE, needs_selection

        selection_ref = needs_selection(text)
        if kind == "whole" and operation == "replace" and not EXPLICIT_WHOLE.search(text):
            return reject("whole_scope_not_explicit")
    else:
        selection_ref = SELECTION.search(text)
    if kind == "selection" and (not selection_ref or motion.get("selection_s") is None):
        return reject("selection_ungrounded")

    logs = arguments.log_softmax(-1).tolist()
    bound = []
    spans = numeric_roles(text, offsets, logs, kind, operation, metric, bound=bound, diagnostics=diagnostics,
                          compound_numbers=compound_numbers)
    if spans is None:
        return reject("numeric_binding")
    groups = list(token_groups(text, offsets))
    if operation == "replace":
        target = best_span(text, groups, logs, "target")
        if not any(w.lower() not in NON_ACTION for w in PROMPT_WORD.findall(target)):
            return reject("target_ungrounded")
        spans["target"] = [target]
    if operation in ("retime", "replace"):
        keep = best_span(text, groups, logs, "keep", excluded=bound if guarded else (), evidence=guarded)
        if guarded:
            from edit_decision import supported_preservation

            main, outside, unsupported = supported_preservation(text)
            if unsupported:
                return reject("unsupported_preservation")
            keep = (keep or text[len(main):].strip(" ,;.")) if outside else ""
        if keep:
            spans["keep"] = [keep]
    if operation == "crop" and remove:
        if p_crop < confidence_floor or kind not in ("prefix", "before", "suffix", "after"):
            return reject("unsupported_crop_complement")
        if kind == "suffix":
            spans["length"] = [str(motion["duration_s"] - number(spans["length"][0]))]
        kind = "after" if kind in ("prefix", "before") else "before"

    if metric == "factor":
        change = "factor"
    elif metric == "speed":
        change = "speed_up" if motion_direction == "increase" else "speed_down"
    else:
        change = "longer" if motion_direction == "increase" else "shorter"
    semantics = Semantics(operation, kind, change, spans)
    if diagnostics is not None:
        diagnostics["spans"] = spans
        diagnostics["numeric_spans"] = bound
    plan = to_plan(semantics, motion)
    return (plan, semantics) if plan is not None else reject("ungrounded_plan")


class StructuredParser:
    parser_name = "structured"

    def __init__(self, path: Path, encoder_dir: Path = ENCODER_DIR, device: str = "cpu"):
        self.device = device
        self.tokenizer, self.encoder = tokenizer_and_encoder(encoder_dir, device)
        self.heads = StructuredEditHeads().to(device)
        weights = torch.load(path, map_location=device, weights_only=True)
        self.heads.load_state_dict(weights["heads"])
        if weights["encoder_tail"]:
            self.encoder.transformer.layer[-weights["tuned_layers"]:].load_state_dict(weights["encoder_tail"])
        self.threshold = weights["threshold"]
        self.confidence_floor = weights["confidence_floor"]
        self.heads.eval()

    @torch.inference_mode()
    def predict(self, text: str, motion: dict, rule_result: dict | None = None, *,
                guarded=False, diagnostics=None, compound_numbers=False):
        if not can_assist(text) or (rule_result is not None and not should_assist(rule_result)):
            return None
        batch = self.tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
        offsets = batch.pop("offset_mapping")[0]
        if len(offsets) > MAX_TOKENS:
            if diagnostics is not None:
                diagnostics["reason"] = "token_limit"
            return None
        hidden = self.encoder(**batch.to(self.device)).last_hidden_state
        tokens = (offsets[:, 1] > offsets[:, 0]).to(self.device)[None]
        outputs = [item[0].cpu() for item in self.heads(hidden, tokens)]
        return decode_plan(text, offsets.tolist(), outputs, motion, self.threshold, self.confidence_floor,
                           guarded=guarded, diagnostics=diagnostics, compound_numbers=compound_numbers)
