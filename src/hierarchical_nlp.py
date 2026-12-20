"""Layered intent, argument, and relation prediction for English motion edits."""

from dataclasses import dataclass
from pathlib import Path
import os
import re

import torch
from torch import nn

from nlp import _ground_parameters, ResolutionError


PROJECT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT / "outputs/hierarchical-nlp"
ENCODER_DIR = Path(os.environ.get("L2M_ENCODER_DIR", MODEL_DIR / "distilbert-base-uncased"))
INTENTS = ("crop", "retime", "replace", "other")
SCOPES = ("absolute", "prefix", "suffix", "whole", "selection", "before", "after")
CHANGES = ("speed_up", "speed_down", "longer", "shorter", "factor")
ROLES = ("start", "end", "length", "amount", "target", "keep")
TAGS = ("O", *(f"{prefix}-{role}" for role in ROLES for prefix in ("B", "I")))
MAX_TOKENS = 72
SMALL = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
TENS = {word: index * 10 for index, word in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2
)}
NUMBER_WORDS = {**dict(zip(SMALL, range(len(SMALL)))), **TENS}
NEGATIVE_EDIT = re.compile(
    r"(?:^|[.!?]\s+|\bplease\s+)(?:do\s+not|don['’]t|never)\b|"
    r"\b(?:should\s+not|shouldn['’]t|would\s+rather\s+not)\b",
    re.IGNORECASE,
)
OTHER_VERSION = re.compile(r"\b(?:original|previous) (?:motion|version|clip|take)\b", re.I)
SELECTED_SCOPE = re.compile(
    r"\b(?:selected|selection|highlighted|marked)\b|\bthis (?:part|segment|section|range)\b",
    re.IGNORECASE,
)


class EditHeads(nn.Module):
    def __init__(self, hierarchical: bool = True):
        super().__init__()
        self.hierarchical = hierarchical
        self.intent = self.mlp(768, len(INTENTS))
        self.intent_vectors = nn.Parameter(torch.randn(len(INTENTS), 32) * 0.2)
        self.arguments = self.mlp(800, len(TAGS))
        self.scope = self.mlp(1568, len(SCOPES))
        self.change = self.mlp(1568, len(CHANGES))

    @staticmethod
    def mlp(input_dim: int, output_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, output_dim)
        )

    def representations(self, hidden, tokens):
        sentence = hidden[:, 0]
        intent = self.intent(sentence)
        intent_context = intent.softmax(-1) @ self.intent_vectors
        if not self.hierarchical:
            intent_context = torch.zeros_like(intent_context)
        broadcast = intent_context[:, None].expand(-1, hidden.shape[1], -1)
        arguments = self.arguments(torch.cat((hidden, broadcast), dim=-1))
        roles = arguments.softmax(-1)[..., 1:].reshape(*arguments.shape[:2], len(ROLES), 2).sum(-1)

        def pool(names):
            weights = tokens.to(hidden.dtype)
            if self.hierarchical:
                weights = weights * roles[..., [ROLES.index(name) for name in names]].sum(-1)
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
            return torch.einsum("bt,bth->bh", weights, hidden)

        scope_input = torch.cat((sentence, pool(("start", "end", "length")), intent_context), dim=-1)
        change_input = torch.cat((sentence, pool(("amount",)), intent_context), dim=-1)
        return intent, arguments, scope_input, change_input

    def forward(self, hidden, tokens):
        intent, arguments, scope_input, change_input = self.representations(hidden, tokens)
        return intent, arguments, self.scope(scope_input), self.change(change_input)


@dataclass(frozen=True)
class Semantics:
    intent: str
    scope: str
    change: str
    spans: dict[str, list[str]]
    intent_confidence: float = 1.0
    scope_confidence: float = 1.0
    change_confidence: float = 1.0


def decode(text, offsets, outputs) -> Semantics:
    intent, arguments, scope, change = outputs
    spans = {}
    current_role = None
    last_end = 0
    for (start, end), tag_index in zip(offsets, arguments.argmax(-1).tolist()):
        if start == end:
            continue
        tag = TAGS[tag_index]
        if tag == "O":
            current_role = None
            continue
        prefix, role = tag.split("-", 1)
        values = spans.setdefault(role, [])
        if prefix == "I" and current_role == role:
            values[-1] += text[last_end:end]
        else:
            values.append(text[start:end])
        current_role, last_end = role, end

    def top(logits, values):
        probabilities = logits.softmax(-1)
        index = int(probabilities.argmax())
        return values[index], float(probabilities[index])

    operation, intent_confidence = top(intent, INTENTS)
    scope_kind, scope_confidence = top(scope, SCOPES)
    adjustment, change_confidence = top(change, CHANGES)
    return Semantics(operation, scope_kind, adjustment, spans,
                     intent_confidence, scope_confidence, change_confidence)


def number(span: str) -> float:
    # Units may be included in a marked span. Values still come from the
    # original characters selected by the BIO head.
    text = re.sub(
        r"\s*(?:%|×|\bper cent|\bpercent|\bseconds?|\bsecs?|\btimes|(?<=\d)[xs])$",
        "", span.strip().lower(),
    ).strip()
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", text):
        return float(text)
    text = text.replace("-", " ")
    if text in ("half", "a half"):
        return 0.5
    if text.endswith(" and a half"):
        return number(text.removesuffix(" and a half")) + 0.5
    words = text.split()
    if len(words) == 1 and words[0] in NUMBER_WORDS:
        return float(NUMBER_WORDS[words[0]])
    if len(words) == 2 and words[0] in TENS and words[1] in SMALL[1:10]:
        return float(TENS[words[0]] + NUMBER_WORDS[words[1]])
    raise ValueError("The extracted number is incomplete or unsupported.")


def to_plan(semantics: Semantics, motion: dict, source_text: str | None = None) -> dict | None:
    operation, scope, change, spans = (
        semantics.intent, semantics.scope, semantics.change, semantics.spans
    )
    if operation == "other" or semantics.intent_confidence < 0.65 or semantics.scope_confidence < 0.55:
        return None
    duration = motion["duration_s"]

    def span(role):
        values = spans.get(role, [])
        if len(values) != 1:
            raise ValueError(f"Expected one {role} span.")
        return values[0]

    try:
        expected_time_roles = (
            {"start", "end"} if scope == "absolute" else
            {"length"} if scope in ("prefix", "suffix", "before", "after") else set()
        )
        if set(spans).intersection(("start", "end", "length")) != expected_time_roles:
            return None
        if scope == "absolute":
            start, end = number(span("start")), number(span("end"))
        elif scope in ("prefix", "before"):
            start, end = 0.0, number(span("length"))
        elif scope == "suffix":
            start, end = duration - number(span("length")), duration
        elif scope == "after":
            start, end = number(span("length")), duration
        elif scope == "whole":
            start, end = 0.0, duration
        else:
            if source_text is not None and not SELECTED_SCOPE.search(source_text):
                return None
            start, end = motion.get("selection_s") or (0, 0)
        if not 0 <= start < end <= duration:
            return None

        keep_outside = bool(spans.get("keep"))
        if operation == "crop" and keep_outside:
            return None
        params = {}
        if operation == "replace":
            target = span("target").strip(" ,.")
            if not target or not 0.5 <= end - start <= 10:
                return None
            params = {"prompt": target}
        elif operation == "retime":
            if semantics.change_confidence < 0.6:
                return None
            amount_text = re.sub(
                r"\s+(?:more|less|faster|slower|longer|shorter)$", "", span("amount").lower()
            ).strip()
            if change == "factor":
                if not re.search(r"(?:×|\d\s*x\b|\btimes\b)", amount_text):
                    return None
                raw = {"kind": "speed_factor", "value": number(amount_text)}
            else:
                if not re.search(r"%|\bper ?cent\b", amount_text):
                    return None
                raw = {
                    "kind": "relative", "percent": number(amount_text),
                    "quantity": "speed" if change.startswith("speed") else "duration",
                    "direction": "increase" if change in ("speed_up", "longer") else "decrease",
                }
            params = _ground_parameters("retime", raw, {})
    except (ResolutionError, ValueError):
        return None

    return {
        "operation": operation, "scope": {"start_s": start, "end_s": end},
        "parameters": params, "preserve_outside": keep_outside,
    }


def can_assist(text: str) -> bool:
    # Preserve explicit negation and source selection handled by the V2 parser.
    return not (NEGATIVE_EDIT.search(text) or OTHER_VERSION.search(text))


def should_assist(rule_result: dict) -> bool:
    if rule_result["plan"] or rule_result["status"] == "invalid":
        return False
    issues = rule_result["issues"]
    if len(issues) != 1:
        return False
    if not rule_result["intent"]["steps"]:
        return True
    return issues[0]["field"] == "scope" and issues[0]["kind"] == "missing"


def tokenizer_and_encoder(encoder_dir: Path, device: str):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(encoder_dir, local_files_only=True)
    encoder = AutoModel.from_pretrained(encoder_dir, local_files_only=True).to(device)
    encoder.requires_grad_(False).eval()
    return tokenizer, encoder


class NeuralParser:
    parser_name = "hierarchical"

    def __init__(self, head_path: Path, encoder_dir: Path = ENCODER_DIR, device: str = "cpu"):
        self.device = device
        self.tokenizer, self.encoder = tokenizer_and_encoder(encoder_dir, device)
        self.heads = EditHeads().to(device)
        self.heads.load_state_dict(torch.load(head_path, map_location=device, weights_only=True))
        self.heads.eval()

    @torch.inference_mode()
    def predict(self, text: str, motion: dict, rule_result: dict | None = None) -> tuple[dict, Semantics] | None:
        if not can_assist(text) or (rule_result is not None and not should_assist(rule_result)):
            return None
        encoded = self.tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
        offsets = encoded.pop("offset_mapping")[0]
        if len(offsets) > MAX_TOKENS:
            return None
        inputs = encoded.to(self.device)
        hidden = self.encoder(**inputs).last_hidden_state
        tokens = (offsets[:, 1] > offsets[:, 0]).to(self.device)[None]
        outputs = [result[0].cpu() for result in self.heads(hidden, tokens)]
        semantics = decode(text, offsets.tolist(), outputs)
        plan = to_plan(semantics, motion, text)
        return (plan, semantics) if plan is not None else None
