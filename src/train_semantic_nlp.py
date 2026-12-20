"""Matched-seed retraining of the seven-head model on two fixed corpora."""

import argparse
from pathlib import Path
import json
from time import perf_counter

import torch

from hierarchical_nlp import ENCODER_DIR, TAGS, tokenizer_and_encoder
from semantic_corpus import ROOT, annotation, read_rows
from structured_nlp import StructuredEditHeads, decode_plan
from train_hierarchical_nlp import MOTION, matches, loss
from train_structured_nlp import cache, forward_encoder, tokenize, predict_logits


SEEDS = (19, 37, 71)
WEIGHTS = (1, 1.9, 1, 1, 1.1, 0.9, 1.25)
THRESHOLDS = (0.65, 0.75)


def corpus(directory, file):
    manifest = json.loads((directory / "corpus.json").read_text())
    import hashlib

    path = directory / file
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["hashes"][file]:
        raise ValueError(f"Changed corpus file: {path}")
    return read_rows(path)


def validation_score(model, encoder, validation, dev, cached):
    outputs = predict_logits(encoder, model, validation, use_cache=cached)
    counts = {
        "correct": 0,
        "correct_plan": 0,
        "wrong": 0,
        "miss": 0,
        "correct_reject": 0,
        "total": len(dev),
    }
    for text, offsets, output, item in zip(
        validation.texts, validation.offsets, outputs, dev, strict=True
    ):
        parsed = decode_plan(
            text, offsets, output, {**MOTION, "selection_s": item["selection_s"]}, *THRESHOLDS
        )
        actual = parsed[0] if parsed is not None else None
        gold = item["gold"]
        is_match = matches(actual, gold)
        counts["correct"] += is_match
        counts["correct_plan"] += is_match and actual is not None
        counts["correct_reject"] += is_match and actual is None
        counts["wrong"] += not is_match and actual is not None
        counts["miss"] += not is_match and actual is None
    counts["rank"] = counts["correct"] - 1.25 * counts["wrong"]
    return counts


def fit(encoder, model, train, dev_batch, dev, seed, epochs, layers, log):
    torch.manual_seed(seed)
    encoder.requires_grad_(False).eval()
    tune = encoder.transformer.layer[-layers:] if layers else None
    params = [{"params": model.parameters(), "lr": 0.00033 if layers else 0.00135}]
    if tune is not None:
        tune.requires_grad_(True)
        params.append({"params": tune.parameters(), "lr": 0.000035})
    optimizer = torch.optim.AdamW(params, weight_decay=0.01)
    device = train.mask.device
    tag_weights = torch.ones(len(TAGS), device=device)
    tag_weights[0] = 0.39
    best_key = None
    best = None
    count = len(train.rows)
    for epoch in range(epochs + 1):
        start = perf_counter()
        sums = torch.zeros(8, device=device)
        num_batches = 0
        if epoch:
            model.train()
            if tune is not None:
                tune.train()
            for indices in torch.randperm(count, device=device).split(56 if layers else 112):
                optimizer.zero_grad(set_to_none=True)
                hidden = (
                    forward_encoder(encoder, train, indices)
                    if layers
                    else train.features[indices].float()
                )
                predictions = model(hidden, train.mask[indices])
                losses = [
                    loss(scores, labels[indices], tag_weights if i == 1 else None)
                    for i, (scores, labels) in enumerate(
                        zip(predictions, train.labels, strict=True)
                    )
                ]
                total = sum(w * x for w, x in zip(WEIGHTS, losses, strict=True))
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                optimizer.step()
                sums += torch.stack([*losses, total]).detach()
                num_batches += 1
        if tune is not None:
            tune.eval()
        val = validation_score(model, encoder, dev_batch, dev, not layers)
        losses = (sums / max(1, num_batches)).cpu().tolist() if epoch else None
        info = {
            "seed": seed,
            "tuned_layers": layers,
            "epoch": epoch,
            "seconds": perf_counter() - start,
            "losses": (
                dict(
                    zip(
                        (
                            "intent",
                            "bio",
                            "scope",
                            "axis",
                            "direction",
                            "polarity",
                            "actionability",
                            "joint",
                        ),
                        losses,
                    )
                )
                if losses is not None
                else None
            ),
            "validation": val,
        }
        line = json.dumps(info, ensure_ascii=False)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
        key = val["rank"], val["correct"]
        if best_key is None or key > best_key:
            best_key = key
            best = {
                "heads": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "encoder_tail": (
                    {k: v.detach().cpu().clone() for k, v in tune.state_dict().items()}
                    if layers
                    else {}
                ),
                "tuned_layers": layers,
                "seed": seed,
                "selected_epoch": epoch,
                "threshold": THRESHOLDS[0],
                "confidence_floor": THRESHOLDS[1],
                "validation": val,
            }
    return best


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", choices=("T1", "T2"), required=True)
    cli.add_argument("--corpus", type=Path, default=ROOT / "corpus")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = cli.parse_args()
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    from transformers.utils.logging import disable_progress_bar

    disable_progress_bar()
    train_rows = [
        annotation(item) for item in corpus(args.corpus, f"train-{args.arm.lower()}.jsonl")
    ]
    dev = corpus(args.corpus, "development.jsonl")
    tokenizer, encoder = tokenizer_and_encoder(ENCODER_DIR, args.device)
    training = tokenize(train_rows, tokenizer, args.device)
    development = tokenize([annotation(case["annotation"]) for case in dev], tokenizer, args.device)
    for batch in (training, development):
        cache(encoder, batch)
    print("Dataset sizes", len(training.rows), len(development.rows), flush=True)
    for seed in args.seeds:
        torch.manual_seed(seed)
        heads = StructuredEditHeads().to(args.device)
        # Frozen features were computed with the original encoder. Its parameters
        # are restored by loading a fresh encoder before every fine-tuning run.
        with (args.output / f"seed-{seed}.jsonl").open("x") as log:
            warm = fit(encoder, heads, training, development, dev, seed, 11, 0, log)
            _, tuned_encoder = tokenizer_and_encoder(ENCODER_DIR, args.device)
            heads.load_state_dict(warm["heads"])
            best = fit(tuned_encoder, heads, training, development, dev, seed, 5, 4, log)
        best["warmup_epoch"] = warm["selected_epoch"]
        best["arm"] = args.arm
        torch.save(best, args.output / f"seed-{seed}.pt")
        del tuned_encoder, heads
        print("Selected", args.arm, seed, best["validation"], flush=True)


if __name__ == "__main__":
    main()
