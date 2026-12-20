"""Token-level predicate and argument extraction plus span pair scoring."""

import torch
from torch import nn

from hierarchical_nlp import MAX_TOKENS, can_assist
from relation_corpus import ARGUMENTS, CHANGES, PREDICATES, RELATIONS
from structured_nlp import StructuredEditHeads, StructuredParser, decode_plan


PRED_MIN = 0.72
EDGE_MIN = 0.88


def bio_roles(roles):
    return ("O", *(f"{kind}-{label}" for label in roles for kind in ("B", "I")))


PRED_BIO = bio_roles(PREDICATES)
ARG_BIO = bio_roles(ARGUMENTS)


def token_ids(offsets, start, end):
    return [i for i, (a, b) in enumerate(offsets) if b > a and a < end and start < b]


def graph_tensors(graphs, offsets, device):
    length = len(offsets[0])
    p_tags = torch.full((len(graphs), length), -100, dtype=torch.long)
    a_tags = p_tags.clone()
    layouts = []
    for i, (graph, tokens) in enumerate(zip(graphs, offsets, strict=True)):
        pairs = []
        if graph and graph["supervised"]:
            endpoints = []
            for spans, tags, labels in (
                (graph["predicates"], p_tags, PRED_BIO),
                (graph["arguments"], a_tags, ARG_BIO),
            ):
                tags[i] = torch.tensor([0 if a != b else -100 for a, b in tokens])
                positions = {}
                for j, (role, a, b) in enumerate(spans):
                    ids = token_ids(tokens, a, b)
                    if not ids:
                        continue
                    tags[i, ids[0]] = labels.index("B-" + role)
                    tags[i, ids[1:]] = labels.index("I-" + role)
                    positions[j] = (ids[0], ids[-1])
                endpoints.append(positions)
            edges = {(p, a): RELATIONS.index(r) for p, a, r in graph["edges"]}
            pairs = [
                (*p, *a, edges.get((j, k), 0))
                for j, p in endpoints[0].items()
                for k, a in endpoints[1].items()
            ]
        layouts.append(pairs)
    columns = max(1, max(map(len, layouts)))
    pairs = torch.zeros((len(graphs), columns, 4), dtype=torch.long)
    targets = torch.full((len(graphs), columns), -100, dtype=torch.long)
    for i, row in enumerate(layouts):
        if row:
            values = torch.as_tensor(row)
            pairs[i, : len(row)] = values[:, :4]
            targets[i, : len(row)] = values[:, 4]
    return tuple(x.to(device) for x in (p_tags, a_tags, pairs, targets))


class RelationHeads(nn.Module):
    """All outputs depend on token representations, including the two endpoints."""

    def __init__(self):
        super().__init__()
        self.predicates = nn.Sequential(nn.Linear(768, 64), nn.GELU(), nn.Linear(64, len(PRED_BIO)))
        self.arguments = nn.Sequential(nn.Linear(768, 64), nn.GELU(), nn.Linear(64, len(ARG_BIO)))
        self.pred_span = nn.Linear(768, 48)
        self.arg_span = nn.Linear(768, 48)
        self.edges = nn.Sequential(nn.Linear(145, 64), nn.GELU(), nn.Linear(64, len(RELATIONS)))

    def span_edges(self, hidden, pairs):
        batch = torch.arange(hidden.shape[0], device=hidden.device)[:, None]
        pa, pb, aa, ab = pairs.unbind(-1)
        p = torch.tanh(self.pred_span((hidden[batch, pa] + hidden[batch, pb]) * 0.5))
        a = torch.tanh(self.arg_span((hidden[batch, aa] + hidden[batch, ab]) * 0.5))
        gap = ((aa - pa).float() / MAX_TOKENS)[..., None]
        return self.edges(torch.cat((p, a, p * a, gap), dim=-1))

    def forward(self, hidden, pairs):
        return self.predicates(hidden), self.arguments(hidden), self.span_edges(hidden, pairs)


def spans(logits, offsets, labels):
    scores, index = logits.float().softmax(-1).max(-1)
    decoded = []
    active = None
    for token, (j, prob, (start, end)) in enumerate(
        zip(index.tolist(), scores.tolist(), offsets, strict=True)
    ):
        if start == end:
            continue
        prefix, _, role = labels[j].partition("-")
        if prefix == "I" and active == role:
            last = decoded[-1]
            last.update(end=end, confidence=min(last["confidence"], prob), last_token=token)
        elif prefix != "O":
            decoded.append(
                {
                    "role": role,
                    "start": start,
                    "end": end,
                    "confidence": prob,
                    "first_token": token,
                    "last_token": token,
                }
            )
        active = role or None
    return decoded


@torch.inference_mode()
def infer_relations(heads, hidden, offsets):
    # Consume only predicted spans. Cap pair enumeration on unusually long requests.
    predicates = spans(heads.predicates(hidden), offsets, PRED_BIO)[:12]
    arguments = spans(heads.arguments(hidden), offsets, ARG_BIO)[:18]
    edges = []
    if predicates and arguments:
        pairs = torch.as_tensor(
            [
                (p["first_token"], p["last_token"], a["first_token"], a["last_token"])
                for p in predicates
                for a in arguments
            ],
            device=hidden.device,
        )
        scores, ids = heads.span_edges(hidden[None], pairs[None])[0].float().softmax(-1).max(-1)
        for i, (confidence, label) in enumerate(zip(scores.tolist(), ids.tolist())):
            if label:
                p, a = divmod(i, len(arguments))
                edges.append(
                    {"p": p, "a": a, "relation": RELATIONS[label], "confidence": confidence}
                )
    return {"predicates": predicates, "arguments": arguments, "edges": edges}


def relation_conflict(network, diagnostic):
    strong = [
        edge
        for edge in network["edges"]
        if edge["confidence"] >= EDGE_MIN
        and network["predicates"][edge["p"]]["confidence"] >= PRED_MIN
        and network["arguments"][edge["a"]]["confidence"] >= PRED_MIN
    ]
    labels = {
        edge["relation"] for edge in strong if network["predicates"][edge["p"]]["role"] == "main"
    }
    if labels.intersection({"disjoint", "negates", "condition"}):
        return "relation_unexecutable"
    if any(p["role"] == "second" and p["confidence"] >= EDGE_MIN for p in network["predicates"]):
        return "relation_second_edit"
    heads = diagnostic.get("heads", {})
    intent = heads.get("intent", ("", 0))[0]
    scope = heads.get("scope", ("", 0))[0]
    if intent == "crop":
        proposed = {
            label
            for label in labels
            if label.startswith(("keep_", "drop_")) and not label.endswith("_other")
        }
        expected = ("drop_" if heads.get("remove", (False, 0))[0] else "keep_") + scope
        # A leading length and an equal endpoint from zero name the same interval.
        normalize = lambda label: label.replace("_prefix", "_before")
        if proposed and {normalize(label) for label in proposed} != {normalize(expected)}:
            return "relation_crop_conflict"
    if intent == "retime":
        axis = heads.get("axis", ("", 0))[0]
        up = heads.get("direction", ("", 0))[0] == "increase"
        expected = (
            "factor"
            if axis == "factor"
            else (
                ("speed_up" if up else "speed_down")
                if axis == "speed"
                else ("longer" if up else "shorter")
            )
        )
        proposed = labels.intersection(CHANGES)
        if proposed and proposed != {expected}:
            return "relation_retime_conflict"
    return None


class RelationParser(StructuredParser):
    """R1 reads the existing checkpoint schema. R2 checks auxiliary evidence."""

    def __init__(self, path, device="cpu", *, relation_decoding=False):
        super().__init__(path, device=device)
        self.relation_decoding = relation_decoding
        self.relations = None
        if relation_decoding:
            state = torch.load(path, map_location="cpu", weights_only=True)
            self.relations = RelationHeads().to(device).eval()
            self.relations.load_state_dict(state["relations"])

    @torch.inference_mode()
    def predict(self, text, motion, rule_result=None, *, guarded=False, diagnostics=None):
        if not self.relation_decoding or rule_result is not None:
            return super().predict(
                text, motion, rule_result, guarded=guarded, diagnostics=diagnostics
            )
        if not can_assist(text):
            return None
        batch = self.tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
        offsets = batch.pop("offset_mapping")[0]
        trace = diagnostics if diagnostics is not None else {}
        if len(offsets) > MAX_TOKENS:
            trace["reason"] = "token_limit"
            return None
        hidden = self.encoder(**batch.to(self.device)).last_hidden_state
        tokens = (offsets[:, 1] > offsets[:, 0]).to(self.device)[None]
        output = [x[0].cpu() for x in self.heads(hidden, tokens)]
        parsed = decode_plan(
            text,
            offsets.tolist(),
            output,
            motion,
            self.threshold,
            self.confidence_floor,
            guarded=guarded,
            diagnostics=trace,
        )
        if parsed is not None:
            network = infer_relations(self.relations, hidden[0], offsets.tolist())
            trace["relation_prediction"] = network
            if reason := relation_conflict(network, trace):
                trace["reason"] = reason
                return None
        return parsed
