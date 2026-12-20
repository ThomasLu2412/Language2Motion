"""Select a structured NLP parser on development data and report held-out accuracy."""

import argparse
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import torch

from hierarchical_nlp import (
    ENCODER_DIR, INTENTS, MAX_TOKENS, MODEL_DIR, PROJECT, SCOPES, TAGS,
    NeuralParser, number, should_assist, tokenizer_and_encoder,
)
from nlp import interpret
from nlp_training_data import held_out, normalized_text
from structured_nlp import AXES, DIRECTIONS, STATUSES, StructuredEditHeads, decode_plan
from structured_nlp_data import generated, training_pool
from train_hierarchical_nlp import (
    CONTEXT, MOTION, TEST_FILE, golden, label_indices, loss, results, rule_plan,
)


OUTPUT = PROJECT / "outputs/structured-nlp"
FRESH_TEST = PROJECT / "examples/structured_nlp_test.tsv"
FROZEN_BATCH = 112
TUNING_BATCH = 56


@dataclass
class BatchSet:
    rows: list
    texts: list[str]
    offsets: list
    inputs: dict
    mask: torch.Tensor
    labels: tuple
    features: torch.Tensor | None = None


def labels_for(command, values, key):
    return values.index(getattr(command, key)) if getattr(command, key) else -100


def tokenize(rows, tokenizer, device):
    commands = [row.command for row in rows]
    texts = [e.text for e in commands]
    inputs = tokenizer(texts, padding="max_length", truncation=True,
                       max_length=MAX_TOKENS, return_offsets_mapping=True, return_tensors="pt")
    offsets = inputs.pop("offset_mapping")
    tags = label_indices(commands, offsets)
    axis = {"speed_up": "speed", "speed_down": "speed", "longer": "duration",
            "shorter": "duration", "factor": "factor"}
    direction = {"speed_up": "increase", "speed_down": "decrease",
                 "longer": "increase", "shorter": "decrease"}
    columns = (
        [INTENTS.index(e.intent) for e in commands], tags,
        [labels_for(e, SCOPES, "scope") for e in commands],
        [AXES.index(axis[e.change]) if e.change else -100 for e in commands],
        [DIRECTIONS.index(direction[e.change]) if e.change in direction else -100 for e in commands],
        [int(r.remove) if r.command.intent == "crop" and r.status == "ready" else -100 for r in rows],
        [STATUSES.index(row.status) for row in rows],
    )
    return BatchSet(
        rows, texts, offsets.tolist(), dict(inputs.to(device)),
        (offsets[..., 1] > offsets[..., 0]).to(device),
        tuple(torch.as_tensor(col, device=device) for col in columns),
    )


def forward_encoder(encoder, batch, indices):
    with torch.autocast(device_type=batch.mask.device.type, dtype=torch.bfloat16, enabled=batch.mask.is_cuda):
        encoded = encoder(**{key: value[indices] for key, value in batch.inputs.items()})
    return encoded.last_hidden_state.float()


@torch.no_grad()
def cache(encoder, batch):
    batch.features = torch.cat([
        forward_encoder(encoder, batch, slice(i, i + FROZEN_BATCH)).half()
        for i in range(0, len(batch.rows), FROZEN_BATCH)
    ])


def expected(row):
    command = row.command
    if row.status != "ready":
        return None
    if row.remove:
        scope = "after" if command.scope in ("prefix", "before") else "before"
        if command.scope == "suffix":
            return suffix_crop(command)
        command = replace(command, scope=scope)
    return gold_for(command)


def suffix_crop(command):
    _, a, b = next(item for item in command.spans if item[0] == "length")
    length = number(command.text[a:b])
    return {"operation": "crop", "scope": {"start_s": 0.0, "end_s": MOTION["duration_s"] - length},
            "parameters": {}, "preserve_outside": False}


def gold_for(command):
    return suffix_crop(command) if command.scope == "drop_suffix" else golden(command)


@torch.no_grad()
def predict_logits(encoder, model, batch, use_cache):
    model.eval()
    samples = []
    for i in range(0, len(batch.rows), FROZEN_BATCH):
        index = slice(i, i + FROZEN_BATCH)
        features = batch.features[index].float() if use_cache else forward_encoder(encoder, batch, index)
        samples.extend(zip(*(out.cpu() for out in model(features, batch.mask[index]))))
    return samples


def decode(logits, batch, thresholds):
    decoded = [
        decode_plan(text, offset, output, MOTION, *thresholds)
        for text, offset, output in zip(batch.texts, batch.offsets, logits)
    ]
    return [item[0] if item else None for item in decoded]


def evaluate(metric_rows, plans, gold):
    metrics = results(metric_rows, plans, gold)
    metrics["precision"] = ((metrics["accepted"] - metrics["incorrect_plan"]) / metrics["accepted"]
                            if metrics["accepted"] else 0.0)
    return metrics


def rank(metrics):
    return metrics["correct"] - 1.25 * metrics["incorrect_plan"], metrics["correct"]


def calibrate(logits, batch, gold, exhaustive=False):
    thresholds = product((.55, .65, .75, .85, .90), (.55, .65, .75, .85)) if exhaustive else ((.65, .60),)
    commands = [row.command for row in batch.rows]
    choices = []
    for pair in thresholds:
        stats = evaluate(commands, decode(logits, batch, pair), gold)
        choices.append((rank(stats), stats, pair))
    return max(choices, key=lambda result: result[0])


def fit(encoder, model, train, development, epochs, tuned_layers, seed):
    torch.manual_seed(seed)
    encoder.requires_grad_(False).eval()
    tuned = encoder.transformer.layer[-tuned_layers:] if tuned_layers else None
    groups = [{"params": model.parameters(), "lr": .00135 if tuned is None else .00033}]
    if tuned is not None:
        tuned.requires_grad_(True)
        groups.append({"params": tuned.parameters(), "lr": .000035})
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    tag_weights = torch.ones(len(TAGS), device=train.mask.device)
    tag_weights[0] = .39
    best = None
    gold = [expected(row) for row in development.rows]

    def checkpoint(epoch):
        nonlocal best
        if tuned is not None:
            tuned.eval()
        logits = predict_logits(encoder, model, development, use_cache=tuned is None)
        score, stats, thresholds = calibrate(logits, development, gold)
        if best is None or score > best[0]:
            tail = {k: v.detach().clone() for k, v in tuned.state_dict().items()} if tuned is not None else {}
            best = (score, stats, thresholds, epoch, deepcopy(model.state_dict()), tail)
        return stats

    checkpoint(0)
    for epoch in range(1, epochs + 1):
        started = perf_counter()
        model.train()
        if tuned is not None:
            tuned.train()
        step_size = FROZEN_BATCH if tuned is None else TUNING_BATCH
        for indices in torch.randperm(len(train.rows), device=train.mask.device).split(step_size):
            optimizer.zero_grad(set_to_none=True)
            features = (train.features[indices].float() if tuned is None else
                        forward_encoder(encoder, train, indices))
            output = model(features, train.mask[indices])
            losses = [
                loss(scores, labels[indices], tag_weights if index == 1 else None)
                for index, (scores, labels) in enumerate(zip(output, train.labels))
            ]
            objective = sum(weight * value for weight, value in zip(
                (1.0, 1.9, 1.0, 1.0, 1.1, .9, 1.25), losses
            ))
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
        stats = checkpoint(epoch)
        print(f"layers={tuned_layers} seed={seed} epoch={epoch} dev={stats['correct']}/{stats['total']}"
              f" wrong={stats['incorrect_plan']} in {perf_counter()-started:.1f}s", flush=True)
    model.load_state_dict(best[4])
    if tuned is not None:
        tuned.load_state_dict(best[5])
        tuned.eval()
    logits = predict_logits(encoder, model, development, use_cache=tuned is None)
    score, stats, thresholds = calibrate(logits, development, gold, exhaustive=True)
    return {
        "heads": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "encoder_tail": {k: v.detach().cpu() for k, v in best[5].items()},
        "tuned_layers": tuned_layers, "seed": seed, "selected_epoch": best[3],
        "threshold": thresholds[0], "confidence_floor": thresholds[1], "validation": stats,
    }


@torch.no_grad()
def final_report(path, candidates, train_count, development_count, device):
    from structured_nlp import StructuredParser

    optimized = StructuredParser(path, device=device)
    previous = NeuralParser(MODEL_DIR / "hierarchical.pt", device=device)

    def plans(parser, commands, use_rules):
        predicted = []
        for command in commands:
            rule = rule_plan(command.text) if use_rules else None
            interpreted = interpret(command.text, CONTEXT) if use_rules else None
            parsed = parser.predict(command.text, MOTION, interpreted) if rule is None else None
            predicted.append(rule or (parsed[0] if parsed else None))
        return predicted

    selected = {k: v for k, v in candidates[0].items() if k not in ("heads", "encoder_tail")}
    report = {"training_size": train_count, "validation_size": development_count,
              "candidates": [{k: v for k, v in c.items() if k not in ("heads", "encoder_tail")}
                             for c in candidates],
              "selected": selected, "splits": {}}
    for name, file in (("fresh_test", FRESH_TEST), ("previous_regression", TEST_FILE)):
        commands = list(held_out(file))
        gold = [gold_for(command) for command in commands]
        assert all((plan is None) == (e.group == "abstain") for plan, e in zip(gold, commands))
        estimates = {
            "rules": [rule_plan(e.text) for e in commands],
            "previous_hybrid": plans(previous, commands, True),
            "optimized_neural": plans(optimized, commands, False),
            "optimized_hybrid": plans(optimized, commands, True),
        }
        metrics = {name: evaluate(commands, value, gold) for name, value in estimates.items()}
        detail = [
            {"instruction": command.text, "group": command.group, "expected": target,
             **{name: value[i] for name, value in estimates.items()}}
            for i, (command, target) in enumerate(zip(commands, gold))
        ]
        report["splits"][name] = {"metrics": metrics, "examples": detail}
        print(f"{name} " + " | ".join(
            f"{name}: {m['correct']}/{m['total']}, {m['incorrect_plan']} wrong" for name, m in metrics.items()
        ), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--size", type=int, default=9600)
    parser.add_argument("--dev-size", type=int, default=420)
    parser.add_argument("--frozen-epochs", type=int, default=11)
    parser.add_argument("--tuned-epochs", type=int, default=5)
    parser.add_argument("--tuned-layers", type=int, nargs="+", default=(2, 4))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    # Only text is read here to exclude duplicates. Test labels are used
    # after selecting the checkpoint and decoding thresholds on development.
    heldout = [e.text for f in (TEST_FILE, FRESH_TEST) for e in held_out(f)]
    development = list(generated(args.dev_size, 21941, validation=True, exclude=heldout))
    train_rows = training_pool(args.size, 24071, exclude=(*heldout, *(x.command.text for x in development)))
    assert len({normalized_text(r.command.text) for r in train_rows}) == len(train_rows)
    tokenizer, encoder = tokenizer_and_encoder(ENCODER_DIR, args.device)
    train = tokenize(train_rows, tokenizer, args.device)
    dev = tokenize(development, tokenizer, args.device)
    for data in (train, dev):
        cache(encoder, data)
    print(f"Prepared {len(train.rows)} training and {len(dev.rows)} development commands in {perf_counter()-start:.1f}s", flush=True)

    torch.manual_seed(19)
    model = StructuredEditHeads().to(args.device)
    frozen = fit(encoder, model, train, dev, args.frozen_epochs, 0, 19)
    candidates = [frozen]
    train.features = dev.features = None
    if args.tuned_epochs:
        for layers in args.tuned_layers:
            _, encoder = tokenizer_and_encoder(ENCODER_DIR, args.device)
            model.load_state_dict(frozen["heads"])
            candidates.append(fit(encoder, model, train, dev, args.tuned_epochs, layers, 19))
    candidates.sort(key=lambda candidate: rank(candidate["validation"]), reverse=True)
    del encoder, model
    best = candidates[0]
    path = args.output / "structured.pt"
    torch.save(best, path)
    print("Selected on development:", {k: v for k, v in best.items() if k not in ("heads", "encoder_tail")},
          flush=True)
    report = final_report(path, candidates, len(train.rows), len(dev.rows), args.device)
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Completed in {perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
