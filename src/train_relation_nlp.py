"""Matched R0/R1 training and real Workspace development selection."""

import argparse
from functools import partial
import hashlib
import json
from math import ceil
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from evaluate_edit_decisions import (
    DEFAULT_KIMODO,
    DEFAULT_SONIC,
    DEFAULT_VIEWER,
    G1_SCENE,
    KimodoClient,
    MOTION,
    OUTPUT,
    PROJECT,
    Workspace,
    evaluate,
)
from hierarchical_nlp import ENCODER_DIR, TAGS, tokenizer_and_encoder
from relation_corpus import ROOT, SEMANTIC, load
from relation_nlp import RelationHeads, graph_tensors
from semantic_corpus import annotation
from structured_nlp import StructuredEditHeads, StructuredParser, decode_plan
from train_hierarchical_nlp import loss, matches
from train_semantic_nlp import SEEDS, THRESHOLDS, WEIGHTS, corpus
from train_structured_nlp import cache, forward_encoder, tokenize, predict_logits


def workspace(parser, profile="E"):
    scene = DEFAULT_SONIC / "gear_sonic_deploy" / G1_SCENE
    motion = PROJECT / "outputs/hierarchical-nlp/walking_quip_360_R_002__A428.npz"
    return Workspace(
        motion,
        scene,
        DEFAULT_VIEWER / "scene_recon/web/vendor",
        KimodoClient(DEFAULT_KIMODO, scene),
        parser,
        profile,
    )


def rank(counts, ref):
    precision = counts["correct_plan"] / max(1, counts["accepted"])
    min_plans = ceil(0.9 * ref["correct_plan"])
    min_precision = ref["correct_plan"] / max(1, ref["accepted"]) - 0.05
    coverage_gap = max(0, min_plans - counts["correct_plan"])
    precision_gap = max(0, min_precision - precision)
    eligible = not (coverage_gap or precision_gap or not counts["accepted"])
    return (
        int(eligible),
        -coverage_gap,
        -round(precision_gap, 12),
        -counts["high_impact"],
        counts["correct_plan"],
        precision,
        counts["correct"],
    )


class CachedParser:
    parser_name = "structured"

    def __init__(self, batch, outputs):
        self.inputs = dict(zip(batch.texts, zip(batch.offsets, outputs, strict=True), strict=True))

    def predict(self, text, motion, *, guarded=False, diagnostics=None):
        offsets, output = self.inputs[text]
        return decode_plan(
            text, offsets, output, motion, *THRESHOLDS, guarded=guarded, diagnostics=diagnostics
        )


def validate(model, encoder, dev_batch, dev, ws, ref, cached):
    outputs = predict_logits(encoder, model, dev_batch, use_cache=cached)
    parser = CachedParser(dev_batch, outputs)
    ws.neural = parser
    e = evaluate(ws, dev)["counts"]
    n = {"correct": 0, "wrong": 0}
    for case in dev:
        parsed = parser.predict(case["instruction"], {**MOTION, "selection_s": case["selection_s"]})
        plan = parsed[0] if parsed else None
        is_correct = matches(plan, case["gold"])
        n["correct"] += is_correct
        n["wrong"] += not is_correct and plan is not None
    n["score"] = n["correct"] - 1.25 * n["wrong"]
    return {"system": e, "neural": n, "rank": rank(e, ref)}


def auxiliary_loss(logits, y, other_weight):
    values = logits.flatten(0, 1)
    label = y.flatten()
    weights = torch.ones(values.shape[-1], device=values.device)
    weights[0] = other_weight
    ce = nn.functional.cross_entropy(values, label, weight=weights, reduction="sum")
    denominator = weights[label.clamp_min(0)][label != -100].sum().clamp_min(1)
    return ce / denominator


def state_of(layer):
    return (
        {k: v.detach().cpu().clone() for k, v in layer.state_dict().items()}
        if layer is not None
        else {}
    )


def fit(
    encoder, model, relation, train, rel, dev_batch, dev, ws, ref, seed, epochs, layers, scale, log
):
    torch.manual_seed(seed)
    tune = encoder.transformer.layer[-layers:] if layers else None
    encoder.requires_grad_(False).eval()
    lr = 0.00033 if layers else 0.00135
    parameters = [{"params": model.parameters(), "lr": lr}]
    if relation is not None:
        parameters.append({"params": relation.parameters(), "lr": lr})
    if tune is not None:
        tune.requires_grad_(True)
        parameters.append({"params": tune.parameters(), "lr": 0.000035})
    optimizer = torch.optim.AdamW(parameters, weight_decay=0.01)
    device = train.mask.device
    tag_weights = torch.ones(len(TAGS), device=device)
    tag_weights[0] = 0.39
    best = {}
    for epoch in range(epochs + 1):
        start = perf_counter()
        totals = torch.zeros(11, device=device)
        batches = 0
        if epoch:
            model.train()
            if tune is not None:
                tune.train()
            for ids in torch.randperm(len(train.rows), device=device).split(56 if layers else 112):
                optimizer.zero_grad(set_to_none=True)
                hidden = (
                    forward_encoder(encoder, train, ids) if layers else train.features[ids].float()
                )
                outputs = model(hidden, train.mask[ids])
                losses = [
                    loss(s, t[ids], tag_weights if i == 1 else None)
                    for i, (s, t) in enumerate(zip(outputs, train.labels, strict=True))
                ]
                total = sum(w * x for w, x in zip(WEIGHTS, losses, strict=True))
                aux = [total.new_zeros(()) for _ in range(3)]
                if relation is not None:
                    p, a, pairs, edges = (x[ids] for x in rel)
                    aux = [
                        auxiliary_loss(s, t, w)
                        for s, t, w in zip(
                            relation(hidden, pairs), (p, a, edges), (0.30, 0.35, 0.25), strict=True
                        )
                    ]
                    total = total + scale * (aux[0] + aux[1] + aux[2])
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                if relation is not None:
                    torch.nn.utils.clip_grad_norm_(relation.parameters(), 3.0)
                optimizer.step()
                totals += torch.stack([*losses, *aux, total]).detach()
                batches += 1
        if tune is not None:
            tune.eval()
        score = validate(model, encoder, dev_batch, dev, ws, ref, not layers)
        keys = {
            "system": tuple(score["rank"]),
            "old": (score["neural"]["score"], score["neural"]["correct"]),
        }
        record = {
            "seed": seed,
            "layers": layers,
            "epoch": epoch,
            "seconds": perf_counter() - start,
            "validation": score,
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
                            "predicates",
                            "arguments",
                            "edges",
                            "total",
                        ),
                        (totals / max(1, batches)).tolist(),
                    )
                )
                if epoch
                else None
            ),
        }
        for method, key in keys.items():
            if method not in best or best[method][0] < key:
                checkpoint = {
                    "heads": state_of(model),
                    "encoder_tail": state_of(tune),
                    "relations": state_of(relation),
                    "tuned_layers": layers,
                    "seed": seed,
                    "epoch": epoch,
                    "threshold": THRESHOLDS[0],
                    "confidence_floor": THRESHOLDS[1],
                    "validation": score,
                    "auxiliary_weight": scale,
                }
                best[method] = key, checkpoint
        print(json.dumps(record), flush=True)
        log.write(json.dumps(record) + "\n")
        log.flush()
    return {name: checkpoint for name, (_, checkpoint) in best.items()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--data", type=Path, default=ROOT / "corpus")
    cli.add_argument("--device", default="cuda:3")
    cli.add_argument("--aux", type=float, choices=(0.0, 0.2, 0.5), required=True)
    cli.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = cli.parse_args()
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    from transformers.utils.logging import disable_progress_bar

    disable_progress_bar()
    dev = load(args.data, "development")
    rows = [annotation(r) for r in corpus(SEMANTIC / "corpus", "train-t2.jsonl")]
    token, encoder = tokenizer_and_encoder(ENCODER_DIR, args.device)
    train = tokenize(rows, token, args.device)
    dev_batch = tokenize([annotation(r["annotation"]) for r in dev], token, args.device)
    for batch in (train, dev_batch):
        cache(encoder, batch)
    rel = None
    if args.aux:
        graphs = [r["relation"] for r in load(args.data, "train-relations")]
        rel = graph_tensors(graphs, train.offsets, args.device)
    baseline = StructuredParser(OUTPUT / "structured.pt", device="cpu")
    ws = workspace(baseline)
    ref = evaluate(ws, dev)["counts"]
    del baseline
    ws.neural = None
    meta = {
        "selection_sha256": hashlib.sha256((ROOT / "selection.json").read_bytes()).hexdigest(),
        "development_t0": ref,
        "auxiliary_weight": args.aux,
    }
    (args.output / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    for seed in args.seeds:
        torch.manual_seed(seed)
        model = StructuredEditHeads().to(args.device)
        relation = RelationHeads().to(args.device) if args.aux else None
        with (args.output / f"seed-{seed}.jsonl").open("x") as log:
            warm = fit(
                encoder,
                model,
                relation,
                train,
                rel,
                dev_batch,
                dev,
                ws,
                ref,
                seed,
                11,
                0,
                args.aux,
                log,
            )
            _, tuned = tokenizer_and_encoder(ENCODER_DIR, args.device)
            model.load_state_dict(warm["system"]["heads"])
            if relation is not None:
                relation.load_state_dict(warm["system"]["relations"])
            best = fit(
                tuned,
                model,
                relation,
                train,
                rel,
                dev_batch,
                dev,
                ws,
                ref,
                seed,
                5,
                4,
                args.aux,
                log,
            )
        for method, weights in best.items():
            weights["warmup_epoch"] = warm["system"]["epoch"]
            torch.save(weights, args.output / f"seed-{seed}-{method}.pt")
        del tuned, model, relation
        print(seed, {key: value["validation"]["rank"] for key, value in best.items()}, flush=True)


if __name__ == "__main__":
    main()
