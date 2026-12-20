"""Measure raw neural predictions and the frozen E pipeline separately."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import torch

from evaluate_edit_decisions import (
    DEFAULT_KIMODO,
    DEFAULT_SONIC,
    DEFAULT_VIEWER,
    FRESH_TEST,
    G1_SCENE,
    KimodoClient,
    MOTION,
    OUTPUT,
    PROJECT,
    TEST_FILE,
    Workspace,
    evaluate,
    frozen_holdout,
    regression,
)
from hierarchical_nlp import INTENTS, MAX_TOKENS, SCOPES, TAGS
from nlp_training_data import held_out
from semantic_corpus import ROOT, annotation
from structured_nlp import (
    AXES,
    DIRECTIONS,
    NUMERIC_ROLES,
    STATUSES,
    StructuredParser,
    best_span,
    decode_plan,
    numeric_candidates,
    numeric_roles,
    token_groups,
)
from train_hierarchical_nlp import label_indices, matches
from train_semantic_nlp import corpus
from train_structured_nlp import tokenize


HEADS = (
    ("intent", INTENTS, 0),
    ("scope", SCOPES, 2),
    ("axis", AXES, 3),
    ("direction", DIRECTIONS, 4),
    ("polarity", (False, True), 5),
    ("actionability", STATUSES, 6),
)
TASK = (
    "correct",
    "correct_plan",
    "incorrect_plan",
    "missed_valid",
    "correct_reject",
    "high_impact",
)


def prediction(logits, labels):
    probs = logits.softmax(-1).tolist()
    index = max(range(len(labels)), key=probs.__getitem__)
    return {
        "label": labels[index],
        "confidence": probs[index],
        "scores": dict(zip(map(str, labels), probs)),
    }


def spans_from_bio(tags, offsets):
    result = []
    active = None
    for tag, (left, right) in zip(tags, offsets, strict=True):
        if left == right:
            continue
        kind, _, role = TAGS[tag].partition("-")
        if kind == "I" and active == role:
            result[-1] = role, result[-1][1], right
        elif kind != "O":
            result.append((role, left, right))
        active = role or None
    return result


def confidence_bin(prob):
    return str(sum(prob >= bound for bound in (0.5, 0.75, 0.9)))


def update_set(counter, actual, gold):
    counter.update({"tp": len(actual & gold), "fp": len(actual - gold), "fn": len(gold - actual)})


def prf(counter):
    tp, fp, fn = (counter[k] for k in ("tp", "fp", "fn"))
    return {
        **counter,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def legacy_cases(path):
    for case, example in zip(regression(path), held_out(path), strict=True):
        # These TSVs label the result range for crop, which need not be the
        # interval referenced by the instruction. Score only known head labels.
        case["legacy_head_gold"] = {}
        if case["gold"] is not None:
            case["legacy_head_gold"] = {"intent": example.intent, "actionability": "ready"}
            if example.intent != "crop":
                case["legacy_head_gold"]["scope"] = example.scope
            if example.change:
                case["legacy_head_gold"]["axis"] = (
                    "factor"
                    if example.change == "factor"
                    else "speed" if example.change.startswith("speed") else "duration"
                )
                if example.change != "factor":
                    case["legacy_head_gold"]["direction"] = (
                        "increase" if example.change in ("speed_up", "longer") else "decrease"
                    )
        yield case


@torch.inference_mode()
def neural_evaluate(parser, cases):
    rows = []
    totals = Counter()
    groups = defaultdict(Counter)
    heads = defaultdict(Counter)
    confusions = defaultdict(Counter)
    confidence = defaultdict(lambda: defaultdict(Counter))
    token_metrics = Counter()
    span_metrics = Counter()
    role_spans = defaultdict(Counter)
    grounded = defaultdict(Counter)
    rejects = Counter()
    annotated = "annotation" in cases[0]
    labelled = (
        tokenize([annotation(case["annotation"]) for case in cases], parser.tokenizer, "cpu")
        if annotated
        else None
    )

    for start in range(0, len(cases), 32):
        batch = cases[start : start + 32]
        texts = [case["instruction"] for case in batch]
        inputs = parser.tokenizer(
            texts, padding=True, return_offsets_mapping=True, return_tensors="pt"
        )
        offsets_all = inputs.pop("offset_mapping")
        hidden = parser.encoder(**inputs.to(parser.device)).last_hidden_state
        mask = (offsets_all[..., 1] > offsets_all[..., 0]).to(parser.device)
        outputs = [x.cpu() for x in parser.heads(hidden, mask)]

        for i, (case, offsets) in enumerate(zip(batch, offsets_all.tolist(), strict=True)):
            row_id = start + i + 1
            outputs_row = [x[i] for x in outputs]
            text = case["instruction"]
            raw = {name: prediction(outputs_row[index], labels) for name, labels, index in HEADS}
            argument = outputs_row[1]
            tags = argument.argmax(-1).tolist()
            spans = spans_from_bio(tags, offsets)
            logs = argument.log_softmax(-1).tolist()
            words = list(token_groups(text, offsets))
            kept = best_span(text, words, logs, "keep")
            target = best_span(text, words, logs, "target")
            diagnostics = {}
            if int(inputs["attention_mask"][i].sum()) <= MAX_TOKENS:
                result = decode_plan(
                    text,
                    offsets,
                    outputs_row,
                    {**MOTION, "selection_s": case["selection_s"]},
                    parser.threshold,
                    parser.confidence_floor,
                    diagnostics=diagnostics,
                )
                plan = result[0] if result is not None else None
            else:
                diagnostics["reason"] = "token_limit"
                plan = None
            gold = case["gold"]
            right = matches(plan, gold)
            counts = {
                "total": 1,
                "correct": right,
                "correct_plan": right and gold is not None,
                "incorrect_plan": not right and plan is not None,
                "missed_valid": plan is None and gold is not None,
                "correct_reject": right and gold is None,
            }
            totals.update(counts)
            groups[case["group"]].update(counts)
            if plan is None:
                rejects[diagnostics.get("reason", "lexical_gate")] += 1
            row = {
                "id": row_id,
                "parsed_plan": plan,
                "strict_match": right,
                "heads": raw,
                "bio_spans": spans,
                "numeric_candidates": [vars(c) for c in numeric_candidates(text)],
                "raw_target_span": target,
                "raw_keep_span": kept,
                "decode": diagnostics,
            }
            rows.append(row)
            for name in raw:
                confidence[name]["all"][confidence_bin(raw[name]["confidence"])] += 1
            can_execute = raw["actionability"]["label"] == "ready"
            heads["actionability_binary"].update(
                {"correct": can_execute == (gold is not None), "total": 1}
            )
            confusions["actionability_binary"][f"{gold is not None} → {can_execute}"] += 1
            head_gold = dict(case.get("legacy_head_gold", {}))
            if labelled is not None:
                for name, labels, index in HEADS:
                    label = int(labelled.labels[index][row_id - 1])
                    if label != -100:
                        head_gold[name] = labels[label]
            elif gold is not None:
                head_gold.setdefault("intent", gold["operation"])
                head_gold.setdefault("actionability", "ready")
            for name, expected in head_gold.items():
                actual = raw[name]["label"]
                correct = expected == actual
                raw[name]["gold"] = expected
                heads[name].update({"correct": correct, "total": 1})
                confusions[name][f"{expected} → {actual}"] += 1
                confidence[name]["correct" if correct else "wrong"][
                    confidence_bin(raw[name]["confidence"])
                ] += 1
            if labelled is None:
                continue
            command = labelled.rows[row_id - 1].command
            gold_tags = label_indices([command], offsets_all[i : i + 1])[0].tolist()
            update_set(
                token_metrics,
                {(k, tag) for k, tag in enumerate(tags) if tag and gold_tags[k] != -100},
                {(k, tag) for k, tag in enumerate(gold_tags) if tag > 0},
            )
            update_set(span_metrics, set(spans), set(command.spans))
            for role in {x[0] for x in (*spans, *command.spans)}:
                update_set(
                    role_spans[role],
                    {x for x in spans if x[0] == role},
                    {x for x in command.spans if x[0] == role},
                )
            gold_binding = {
                role: (left, right) for role, left, right in command.spans if role in NUMERIC_ROLES
            }
            if gold is not None and gold_binding:
                evidence = {}
                axis = raw["axis"].get("gold", raw["axis"]["label"])
                bound = numeric_roles(
                    text, offsets, logs, command.scope, command.intent, axis, diagnostics=evidence
                )
                row["gold_label_numeric_decode"] = evidence
                for role, (left, right) in gold_binding.items():
                    assignments = {
                        slot: (a, b)
                        for batch in evidence.get("numeric_batches", ())
                        for slot, (_, _, a, b) in zip(batch["roles"], batch["choices"], strict=True)
                    }
                    a, b = assignments.get(role, (-1, -1))
                    correct = bound is not None and a == left and b >= right
                    grounded[role].update({"total": 1, "correct": correct})
            if gold is not None and command.intent == "replace":
                expected = gold["parameters"]["prompt"]
                grounded["target"].update(
                    {"total": 1, "correct": target.strip(" .,").casefold() == expected.casefold()}
                )
            if gold is not None and command.intent in ("replace", "retime"):
                grounded["keep_presence"].update(
                    {"total": 1, "correct": bool(kept) == gold["preserve_outside"]}
                )

    return {
        "counts": totals,
        "groups": groups,
        "rows": rows,
        "rejections": rejects,
        "head_metrics": heads,
        "head_confusions": confusions,
        "confidence_bins": confidence,
        "bio_token": prf(token_metrics) if annotated else None,
        "bio_span": prf(span_metrics) if annotated else None,
        "bio_spans_by_role": {role: prf(count) for role, count in role_spans.items()},
        "binding": grounded,
    }


def contrast(cases, rows):
    matches_by_group = defaultdict(list)
    for case, row in zip(cases, rows, strict=True):
        if case.get("contrast"):
            matches_by_group[case["contrast"]].append(row["strict_match"])
    return {
        "correct": sum(all(rows) for rows in matches_by_group.values()),
        "total": len(matches_by_group),
    }


def baseline_cause(system, neural):
    gold, actual = system["gold"], system["actual"]
    candidate = neural["parsed_plan"]
    decision = system["decision"]
    reason = decision.get("reason")
    stages = decision["stages"]
    op = gold["operation"] if gold else None

    def classify_plan_difference(plan):
        if plan["operation"] != op:
            return "intent"
        if any(abs(plan["scope"][key] - gold["scope"][key]) > 1e-8 for key in gold["scope"]):
            if op == "crop" and "range_reversed" in system["high_impact"]:
                return "scope_or_crop_polarity"
            return "time_scope_or_numeric_binding"
        if plan["parameters"] != gold["parameters"]:
            return "replacement_target" if op == "replace" else "retime_axis_direction_or_amount"
        return "preservation"

    if gold is None:
        if (
            system["group"] == "unsupported"
            and "first" in system["instruction"]
            and "last" in system["instruction"]
        ):
            return "disjoint_range_unrepresentable_and_accepted"
        return "unsupported_or_incomplete_accepted"
    if actual is not None:
        return (
            "rule_" if decision.get("route", "").startswith("rule") else ""
        ) + classify_plan_difference(actual)
    if matches(candidate, gold):
        if stages["parsed"] and not stages["validated"]:
            return "correct_neural_plan_execution_guard"
        return "correct_neural_plan_routing_or_guarded_decode"
    if reason in (
        "multiple_edits",
        "unsupported_preservation",
        "unsupported_operation",
        "unresolved_timing",
    ):
        return "execution_contract_or_preguard"
    if decision.get("route") == "fallback_blocked":
        return "routing_and_neural_errors"
    if candidate:
        return classify_plan_difference(candidate)
    if neural["heads"]["intent"]["label"] != op:
        return "intent"
    if neural["heads"]["actionability"]["label"] != "ready":
        return "actionability"
    return {
        "numeric_binding": "numeric_binding",
        "target_ungrounded": "replacement_target",
        "unsupported_crop_complement": "crop_polarity_or_scope",
        "whole_scope_not_explicit": "time_scope_or_explicit_grounding",
        "selection_ungrounded": "selection_or_scope",
        "low_intent_or_scope_confidence": "intent_or_scope_confidence",
        "low_change_confidence": "retime_axis_or_direction_confidence",
    }.get(neural["decode"].get("reason"), "neural_decode_or_grounding")


def comparisons(result, baseline):
    old = baseline["system"]["rows"]
    new = result["system"]["rows"]
    changed = {
        "new_high_impact": [],
        "resolved_high_impact": [],
        "validation_block_to_correct_plan": [],
        "became_wrong": [],
        "became_correct": [],
    }
    for previous, current in zip(old, new, strict=True):
        row_id = previous["id"]
        if current["high_impact"] and not previous["high_impact"]:
            changed["new_high_impact"].append(row_id)
        if previous["high_impact"] and not current["high_impact"]:
            changed["resolved_high_impact"].append(row_id)
        stage = previous["decision"]["stages"]
        if (
            stage["parsed"]
            and not stage["validated"]
            and current["gold"]
            and current["strict_match"]
        ):
            changed["validation_block_to_correct_plan"].append(row_id)
        if previous["strict_match"] != current["strict_match"]:
            changed["became_correct" if current["strict_match"] else "became_wrong"].append(row_id)
    return changed


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", default="cpu")
    cli.add_argument(
        "--model", nargs=2, action="append", metavar=("NAME", "CHECKPOINT"), default=[]
    )
    cli.add_argument(
        "--arm", nargs=2, action="append", metavar=("NAME", "CHECKPOINT_DIR"), default=[]
    )
    cli.add_argument(
        "--sets",
        nargs="+",
        choices=("88", "77", "140", "216", "validation"),
        default=("88", "77", "140", "216"),
    )
    args = cli.parse_args()
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    from transformers.utils.logging import disable_progress_bar

    disable_progress_bar()
    factories = {
        "88": lambda: legacy_cases(FRESH_TEST),
        "77": lambda: legacy_cases(TEST_FILE),
        "140": frozen_holdout,
        "216": lambda: corpus(ROOT / "corpus", "frozen-test.jsonl"),
        "validation": lambda: corpus(ROOT / "corpus", "development.jsonl"),
    }
    models = [("T0", OUTPUT / "structured.pt"), *args.model]
    validation_choices = {}
    for arm, directory in args.arm:
        checkpoints = sorted(Path(directory).glob("seed-*.pt"))
        if not checkpoints:
            cli.error(f"No checkpoints in {directory}")
        ranks = {}
        for path in checkpoints:
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["arm"] != arm:
                cli.error(f"Unexpected arm in {path}")
            details = state["validation"]
            ranks[path] = (details["rank"], details["correct"], -state["seed"])
            models.append((f"{arm}-{state['seed']}", path))
            del state
        winner = max(ranks, key=ranks.get)
        validation_choices[arm] = {
            "selected": str(winner),
            "rank": ranks[winner],
            "candidate_ranks": {str(p): r for p, r in ranks.items()},
        }
    with (args.output / "validation-choices.json").open("x") as stream:
        json.dump(validation_choices, stream, indent=2)
        stream.write("\n")
    datasets = {name: list(factories[name]()) for name in args.sets}
    summary = {}
    reference = {}
    historic = json.loads((PROJECT / "outputs/decision-audit/ablation.json").read_text())[
        "profiles"
    ]["E"]
    scene = DEFAULT_SONIC / "gear_sonic_deploy" / G1_SCENE
    motion = PROJECT / "outputs/hierarchical-nlp/walking_quip_360_R_002__A428.npz"
    for name, path in models:
        parser = StructuredParser(Path(path), device=args.device)
        workspace = Workspace(
            motion,
            scene,
            DEFAULT_VIEWER / "scene_recon/web/vendor",
            KimodoClient(DEFAULT_KIMODO, scene),
            parser,
            "E",
        )
        summary[name] = {
            "checkpoint": str(path),
            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        }
        for dataset, cases in datasets.items():
            raw = neural_evaluate(parser, cases)
            system = evaluate(workspace, cases)
            raw["contrast"] = contrast(cases, raw["rows"])
            system["contrast"] = contrast(cases, system["rows"])
            result = {"neural": raw, "system": system}
            if name == "T0":
                reference[dataset] = result
                if dataset in ("88", "77", "140"):
                    prior = historic["independent" if dataset == "140" else dataset]
                    expected = prior["counts"]
                    assert all(system["counts"][key] == expected[key] for key in TASK), dataset
                    summary[name][dataset] = {"historic_counts_reproduced": True}
                failures = []
                for e, n in zip(system["rows"], raw["rows"], strict=True):
                    if e["strict_match"]:
                        continue
                    failures.append(
                        {
                            "id": e["id"],
                            "group": e["group"],
                            "instruction": e["instruction"],
                            "cause": baseline_cause(e, n),
                            "gold": e["gold"],
                            "actual": e["actual"],
                            "reason": e["decision"].get("reason"),
                            "neural": n,
                        }
                    )
                result["failure_analysis"] = failures
            else:
                result["changes_vs_t0"] = comparisons(result, reference[dataset])
            short = summary[name].setdefault(dataset, {})
            short.update(
                {
                    mode: {key: value for key, value in part.items() if key != "rows"}
                    for mode, part in (("neural", raw), ("system", system))
                }
            )
            if name == "T0":
                short["failure_causes"] = Counter(row["cause"] for row in failures)
                short["failure_causes_by_group"] = {
                    g: Counter(row["cause"] for row in failures if row["group"] == g)
                    for g in sorted({row["group"] for row in failures})
                }
            else:
                short["changes_vs_t0"] = result["changes_vs_t0"]
            with (args.output / f"{name}-{dataset}.json").open("x") as stream:
                json.dump(
                    result, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                )
            print(
                name,
                dataset,
                dict(raw["counts"]),
                {k: system["counts"][k] for k in TASK},
                flush=True,
            )
        del workspace, parser
    with (args.output / "summary.json").open("x") as stream:
        json.dump(summary, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
