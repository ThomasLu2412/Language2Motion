"""Train frozen-encoder NLP heads and compare them on the same held-out commands."""

import argparse
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from generation import replacement_request
from hierarchical_nlp import (
    CHANGES, ENCODER_DIR, INTENTS, MAX_TOKENS, MODEL_DIR, PROJECT, SCOPES, TAGS,
    EditHeads, Semantics, can_assist, decode, should_assist, to_plan, tokenizer_and_encoder,
)
from nlp import interpret
from nlp_training_data import held_out, synthetic


MOTION = {"duration_s": 9.1, "selection_s": [1.4, 3.0]}
CONTEXT = {"current_version": "original", "original_version": "original",
           "versions": {"original": MOTION}}
TEST_FILE = PROJECT / "examples/hierarchical_nlp_heldout.tsv"


def rule_plan(text):
    try:
        replacement = replacement_request(text)
    except ValueError:
        return None
    if replacement:
        start, end, prompt = replacement
        if not (0 <= start < end <= MOTION["duration_s"] and 0.5 <= end - start <= 10):
            return None
        return {
            "operation": "replace", "scope": {"start_s": start, "end_s": end},
            "parameters": {"prompt": prompt}, "preserve_outside": False,
        }
    plan = interpret(text, CONTEXT)["plan"]
    if not plan or len(plan["steps"]) != 1 or plan["preserve"]:
        return None
    step = plan["steps"][0]
    return {**step, "preserve_outside": False} if step["operation"] in ("crop", "retime") else None


def golden(example):
    spans = {}
    for role, start, end in example.spans:
        spans.setdefault(role, []).append(example.text[start:end])
    return to_plan(Semantics(example.intent, example.scope, example.change, spans), MOTION)


def matches(actual, target):
    if actual is None or target is None:
        return actual is target
    if actual["operation"] != target["operation"] or actual["preserve_outside"] != target["preserve_outside"]:
        return False
    if any(not math.isclose(actual["scope"][key], value, abs_tol=1e-8)
           for key, value in target["scope"].items()):
        return False
    observed = actual["parameters"]
    for key, expected in target["parameters"].items():
        if key == "prompt":
            if observed.get(key, "").strip(" .,").casefold() != expected.casefold():
                return False
        elif not math.isclose(observed[key], expected, abs_tol=1e-8):
            return False
    return True


def label_indices(examples, offsets):
    result = torch.full(offsets.shape[:2], -100, dtype=torch.long)
    for i, (example, tokens) in enumerate(zip(examples, offsets.tolist())):
        previous_span = None
        for j, (left, right) in enumerate(tokens):
            if left == right:
                continue
            span = next((item for item in example.spans if left < item[2] and item[1] < right), None)
            if span is None:
                result[i, j] = 0
            else:
                prefix = "I" if span == previous_span else "B"
                result[i, j] = TAGS.index(f"{prefix}-{span[0]}")
            previous_span = span
    return result


def encode(examples, tokenizer, encoder, device):
    offsets, masks, hidden, labels = [], [], [], []
    for start in range(0, len(examples), 128):
        batch = examples[start:start + 128]
        tokens = tokenizer([example.text for example in batch], padding="max_length",
                           max_length=MAX_TOKENS, truncation=True,
                           return_offsets_mapping=True, return_tensors="pt")
        spans = tokens.pop("offset_mapping")
        with torch.no_grad():
            output = encoder(**tokens.to(device)).last_hidden_state
        hidden.append(output.to(torch.float16))
        offsets.append(spans)
        masks.append((spans[..., 0] < spans[..., 1]).to(device))
        tags = label_indices(batch, spans).to(device)
        labels.append(tags)
    categories = []
    for name, values in (("intent", INTENTS), ("scope", SCOPES), ("change", CHANGES)):
        categories.append(torch.tensor([values.index(getattr(e, name)) if getattr(e, name) else -100
                                        for e in examples], device=device))
    return torch.cat(hidden), torch.cat(masks), torch.cat(offsets), (categories[0], torch.cat(labels), *categories[1:])


@torch.no_grad()
def infer(heads, examples, features):
    hidden, masks, offsets, labels = features
    heads.eval()
    semantics = []
    predictions = []
    for start in range(0, len(examples), 128):
        stop = start + 128
        logits = heads(hidden[start:stop].float(), masks[start:stop])
        predictions.append(tuple(value.cpu() for value in logits))
        for example, marks, output in zip(examples[start:stop], offsets[start:stop].tolist(),
                                          zip(*predictions[-1])):
            semantics.append(decode(example.text, marks, output))
    plans = [to_plan(candidate, MOTION, example.text) if can_assist(example.text) else None
             for candidate, example in zip(semantics, examples)]
    all_predictions = [torch.cat([batch[i].argmax(-1) for batch in predictions])
                       for i in range(4)]
    slot_gold = labels[1].cpu()
    slot_pred = all_predictions[1]
    mask = slot_gold.ge(0)
    true_positive = int((slot_pred.eq(slot_gold) & slot_gold.gt(0)).sum())
    positive_total = int((slot_pred.gt(0) & mask).sum() + slot_gold.gt(0).sum())
    details = {"slot_token_micro_f1": 2 * true_positive / max(1, positive_total)}
    for key, truth, guess in zip(("intent_acc", "", "scope_acc", "change_acc"), labels,
                                 all_predictions):
        if key:
            actual = truth.cpu()
            valid = actual.ge(0)
            details[key] = float(guess[valid].eq(actual[valid]).float().mean())
    return plans, details, semantics


def loss(logits, labels, weight=None):
    return F.cross_entropy(logits.flatten(0, -2), labels.flatten(), weight=weight,
                           reduction="sum") / labels.ge(0).sum().clamp_min(1)


def fit(train, validation, validation_examples, hierarchical, seed, device, epochs):
    torch.manual_seed(seed)
    model = EditHeads(hierarchical).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
    hidden, masks, _, labels = train
    weights = torch.ones(len(TAGS), device=device)
    weights[0] = 0.35
    best = None
    gold = [golden(e) for e in validation_examples]
    for epoch in range(1, epochs + 1):
        model.train()
        for indices in torch.randperm(len(hidden), device=device).split(96):
            optimizer.zero_grad(set_to_none=True)
            predicted = model(hidden[indices].float(), masks[indices])
            i, a, s, c = [loss(scores, target[indices], weights if j == 1 else None)
                          for j, (scores, target) in enumerate(zip(predicted, labels))]
            objective = i + 2 * a + s + c
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
            optimizer.step()
        plans, detail, _ = infer(model, validation_examples, validation)
        metric = sum(matches(actual, expected) for actual, expected in zip(plans, gold))
        key = (metric, detail["slot_token_micro_f1"])
        if best is None or key > best[0]:
            best = (key, epoch, deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    return model, best[1], best[0][0] / len(gold)


def results(examples, plans, gold):
    groups = {}
    correct = 0
    incorrect_plan = 0
    accepted = 0
    for example, actual, expected in zip(examples, plans, gold):
        group = groups.setdefault(example.group, Counter())
        group["total"] += 1
        group["accepted"] += actual is not None
        right = matches(actual, expected)
        group["correct"] += right
        group["incorrect_plan"] += actual is not None and not right
        correct += right
        incorrect_plan += actual is not None and not right
        accepted += actual is not None
    return {"correct": correct, "total": len(examples), "accuracy": correct / len(examples),
            "incorrect_plan": incorrect_plan, "accepted": accepted, "groups": groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MODEL_DIR)
    parser.add_argument("--encoder", type=Path, default=ENCODER_DIR)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-size", type=int, default=5200)
    parser.add_argument("--validation-size", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 37, 71])
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    test = list(held_out(TEST_FILE))
    validation = list(synthetic(args.validation_size, seed=2179, validation=True,
                                exclude=(e.text for e in test)))
    train = list(synthetic(args.train_size, seed=2047,
                           exclude=(e.text for e in [*validation, *test])))
    gold = [golden(e) for e in test]
    assert all((p is None) == (e.group == "abstain") for e, p in zip(test, gold))
    tokenizer, encoder = tokenizer_and_encoder(args.encoder, args.device)
    data = [encode(examples, tokenizer, encoder, args.device) for examples in (train, validation, test)]
    del encoder
    print(f"Encoded {len(train)} train, {len(validation)} validation, {len(test)} test in {perf_counter()-started:.1f} s.", flush=True)

    rules = [rule_plan(e.text) for e in test]
    report = {"training_size": len(train), "validation_size": len(validation), "test_size": len(test),
              "epochs": args.epochs, "seeds": args.seeds, "rules": results(test, rules, gold),
              "runs": []}
    for kind in ("parallel", "hierarchical"):
        candidates = []
        for seed in args.seeds:
            model, epoch, validation_acc = fit(*data[:2], validation, kind == "hierarchical",
                                               seed, args.device, args.epochs)
            candidates.append((validation_acc, seed, deepcopy(model.state_dict())))
            plans, detail, _ = infer(model, test, data[2])
            summary = results(test, plans, gold)
            report["runs"].append({"architecture": kind, "seed": seed, "selected_epoch": epoch,
                                   "validation_accuracy": validation_acc, **summary, **detail})
            print(f"{kind:12s} seed={seed} epoch={epoch:2d} validation={validation_acc:.1%}"
                  f" test={summary['correct']}/{summary['total']} wrong edits={summary['incorrect_plan']}",
                  flush=True)
        validation_acc, selected_seed, weights = max(candidates, key=lambda item: item[0])
        model.load_state_dict(weights)
        torch.save(model.state_dict(), args.output / f"{kind}.pt")
        plans, detail, semantics = infer(model, test, data[2])
        report[kind] = {"selected_seed": selected_seed, "validation_accuracy": validation_acc,
                        **results(test, plans, gold), **detail}
        if kind == "hierarchical":
            hybrid = [
                rule or (learned if should_assist(interpret(e.text, CONTEXT)) else None)
                for e, rule, learned in zip(test, rules, plans)
            ]
            report["hybrid"] = results(test, hybrid, gold)
            report["examples"] = [
                {"instruction": e.text, "group": e.group, "expected": target,
                 "rules": rule, "hierarchical": learned, "hybrid": combined,
                 "predicted": candidate.__dict__}
                for e, target, rule, learned, combined, candidate in zip(test, gold, rules, plans, hybrid, semantics)
            ]
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Rules: {report['rules']['correct']}/{len(test)}. Hybrid: {report['hybrid']['correct']}/{len(test)}.")
    print(f"Completed in {perf_counter() - started:.1f} s, evaluation at {args.output / 'evaluation.json'}")


if __name__ == "__main__":
    main()
