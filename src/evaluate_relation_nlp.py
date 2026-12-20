"""Freeze development choices and compare relation modeling and E+ orthogonally."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from evaluate_edit_decisions import (
    FRESH_TEST,
    TEST_FILE,
    OUTPUT,
    evaluate,
    frozen_holdout,
    impact,
    physical_agreement,
)
from evaluate_semantic_nlp import contrast, legacy_cases, neural_evaluate, prf, update_set
from relation_corpus import RELATIONS, ROOT, SEMANTIC, load
from relation_nlp import RelationHeads, RelationParser, graph_tensors, infer_relations
from structured_nlp import StructuredParser
from train_hierarchical_nlp import MOTION, matches
from train_relation_nlp import workspace
from train_semantic_nlp import corpus


def write(path, data, pretty=False):
    with path.open("x") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2 if pretty else None, allow_nan=False)
        stream.write("\n")


def digest(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def choose(files, rule):
    records = [(path, load_checkpoint(path)) for path in sorted(files)]

    def key(item):
        score = item[1]["validation"]
        base = (
            (score["neural"]["score"], score["neural"]["correct"])
            if rule == "old"
            else tuple(score["rank"])
        )
        return (*base, -item[1]["seed"])

    path, state = max(records, key=key)
    return {
        "weights": str(path),
        "sha256": digest(path),
        "seed": state["seed"],
        "epoch": state["epoch"],
        "validation": state["validation"],
    }


def freeze(output, r0, r1, pilot):
    choices = {}
    for arm, directories in (("R0", (r0,)), ("R1", (pilot, r1))):
        for rule in ("system", "old"):
            paths = [p for directory in directories for p in directory.glob(f"seed-*-{rule}.pt")]
            if {int(p.name.split("-")[1]) for p in paths} != {19, 37, 71}:
                raise ValueError(f"{arm} needs all three frozen seed runs.")
            choices[f"{arm}-{rule}"] = choose(paths, rule)
    configs = {
        "T0-E": (OUTPUT / "structured.pt", "E", False),
        "T0-Eplus": (OUTPUT / "structured.pt", "E+", False),
        "T2-71-E": (SEMANTIC / "T2/seed-71.pt", "E", False),
        "T2-71-Eplus": (SEMANTIC / "T2/seed-71.pt", "E+", False),
    }
    for arm, directories in (("R0", (r0,)), ("R1", (pilot, r1))):
        for directory in directories:
            for p in directory.glob("seed-*-system.pt"):
                configs[f"{arm}-{p.name.split('-')[1]}-E"] = (p, "E", False)
        configs[f"{arm}-old-E"] = (Path(choices[f"{arm}-old"]["weights"]), "E", False)
    primary = Path(choices["R1-system"]["weights"])
    configs.update(
        {
            "R1-selected-Eplus": (primary, "E+", False),
            "R2-selected-E": (primary, "E", True),
            "R2-selected-Eplus": (primary, "E+", True),
        }
    )
    doc = {
        "selection_sha256": digest(ROOT / "selection.json"),
        "choices": choices,
        "configuration": {
            k: {"weights": str(w), "sha256": digest(w), "profile": p, "relation_decoding": b}
            for k, (w, p, b) in configs.items()
        },
    }
    write(output / "frozen-config.json", doc, True)


def conversion(raw, system, motion):
    e = system["decision"]
    n = raw["parsed_plan"]
    actual = system["actual"]
    g = system["gold"]
    route = e.get("route")
    reason = e.get("reason")
    if raw["strict_match"] and system["strict_match"]:
        case = "both_correct"
    elif raw["strict_match"]:
        if route in ("rule", "rule_replace"):
            case = "correct_neural_overridden_rule"
        elif e["stages"]["parsed"] and not e["stages"]["validated"]:
            case = "correct_neural_rejected_validation"
        elif route == "neural":
            case = "correct_neural_changed_guarded_decode"
        elif route == "fallback_blocked":
            case = "correct_neural_blocked_fallback"
        else:
            case = "correct_neural_rejected_preguard"
    elif system["strict_match"]:
        if g is not None:
            case = (
                "wrong_neural_corrected_rule"
                if route in ("rule", "rule_replace")
                else "wrong_neural_corrected_guarded_decode"
            )
        else:
            case = "wrong_neural_safely_blocked"
    elif actual is not None:
        case = "wrong_neural_wrong_plan_issued"
    elif n is not None:
        case = "wrong_neural_plan_blocked_but_valid_missed"
    else:
        case = "both_missed_valid"
    physical = None
    if n and actual:
        physical = physical_agreement(n, actual, motion)
    return {
        "id": system["id"],
        "instruction": system["instruction"],
        "group": system["group"],
        "family": system.get("family"),
        "gold": g,
        "neural_plan": n,
        "system_plan": actual,
        "conversion": case,
        "route": route,
        "fallback_allowed": e.get("fallback_allowed"),
        "reason": reason,
        "neural_reason": raw["decode"].get("reason"),
        "context_selection": system["selection_s"],
        "neural_vs_system_physics": physical,
        "frame_only_difference": bool(
            n and actual and matches(n, actual) and physical == "different_trajectory_operation"
        ),
    }


def diagnostics(output):
    old = SEMANTIC / "evaluation"
    motion = workspace(None).original.motion
    differences = {}
    for model in ("T0", "T2-71"):
        obj = json.loads((old / f"{model}-216.json").read_text())
        conversion_rows = [
            conversion(n, e, motion)
            for n, e in zip(obj["neural"]["rows"], obj["system"]["rows"], strict=True)
        ]
        differences[model] = {
            "rows": conversion_rows,
            "overall": Counter(x["conversion"] for x in conversion_rows),
            "by_group": {
                g: Counter(x["conversion"] for x in conversion_rows if x["group"] == g)
                for g in sorted({x["group"] for x in conversion_rows})
            },
        }
    a = json.loads((old / "T0-216.json").read_text())["system"]["rows"]
    b = json.loads((old / "T2-71-216.json").read_text())["system"]["rows"]
    differences["high_impact"] = changes(a, b)
    write(output, differences, True)


def changes(reference, observed):
    bins = defaultdict(list)
    for a, b in zip(reference, observed, strict=True):
        case = {
            "id": a["id"],
            "family": a.get("family", a["group"]),
            "instruction": a["instruction"],
            "before": a["high_impact"],
            "after": b["high_impact"],
            "old_plan": a["actual"],
            "plan": b["actual"],
        }
        if b["high_impact"] and not a["high_impact"]:
            bins["new"].append(case)
        if a["high_impact"] and not b["high_impact"]:
            bins["removed"].append(case)
        if a["strict_match"] != b["strict_match"]:
            bins["now_correct" if b["strict_match"] else "now_wrong"].append(case)
    return {
        name: {"rows": bins[name], "families": dict(Counter(x["family"] for x in bins[name]))}
        for name in ("new", "removed", "now_correct", "now_wrong")
    }


def without_rows(result):
    return {k: v for k, v in result.items() if k != "rows"}


@torch.inference_mode()
def relation_metrics(parser, aux, cases):
    bucket = defaultdict(Counter)
    combined = Counter()
    gold_pairs = Counter()
    rows = []
    for start in range(0, len(cases), 24):
        batch = cases[start : start + 24]
        tensors = parser.tokenizer(
            [x["instruction"] for x in batch],
            padding=True,
            return_tensors="pt",
            return_offsets_mapping=True,
        )
        offsets = tensors.pop("offset_mapping").tolist()
        hidden = parser.encoder(**tensors.to(parser.device)).last_hidden_state
        graph = [x["relation"] for x in batch]
        _, _, pairs, label = graph_tensors(graph, offsets, parser.device)
        classification = aux.span_edges(hidden, pairs).argmax(-1)
        for known, predicted in zip(
            label[label != -100].tolist(), classification[label != -100].tolist()
        ):
            gold_pairs[f"{RELATIONS[known]} → {RELATIONS[predicted]}"] += 1
            combined.update(
                {
                    "correct": known == predicted,
                    "total": 1,
                    "tp": known > 0 and known == predicted,
                    "fp": predicted > 0 and predicted != known,
                    "fn": known > 0 and predicted != known,
                }
            )
        for r, h, off in zip(graph, hidden, offsets, strict=True):
            trace = infer_relations(aux, h, off)
            p = [(x["role"], x["start"], x["end"]) for x in trace["predicates"]]
            a = [(x["role"], x["start"], x["end"]) for x in trace["arguments"]]
            pred_edges = {(p[x["p"]], a[x["a"]], x["relation"]) for x in trace["edges"]}
            gold_edges = {
                (tuple(r["predicates"][i]), tuple(r["arguments"][j]), label)
                for i, j, label in r["edges"]
            }
            update_set(bucket["predicate"], set(p), set(map(tuple, r["predicates"])))
            if r["supervised"]:
                update_set(bucket["argument"], set(a), set(map(tuple, r["arguments"])))
                update_set(bucket["end_to_end"], pred_edges, gold_edges)
                for rel in {x[-1] for x in pred_edges | gold_edges}:
                    update_set(
                        bucket[f"edge:{rel}"],
                        {x for x in pred_edges if x[-1] == rel},
                        {x for x in gold_edges if x[-1] == rel},
                    )
            rows.append(trace)
    return {
        **{k: prf(c) for k, c in bucket.items()},
        "oracle_pairs": prf(combined),
        "oracle_pair_confusions": gold_pairs,
        "rows": rows,
    }


def neural_extra(raw, cases, motion):
    joint = Counter()
    high = []
    for n, case in zip(raw["rows"], cases, strict=True):
        if case["gold"] is not None:
            required = (
                ("intent", "scope", "polarity")
                if case["gold"]["operation"] == "crop"
                else ("intent", "scope")
            )
            h = n["heads"]
            if all("gold" in h[k] for k in required):
                joint.update(
                    {"total": 1, "correct": all(h[k]["label"] == h[k]["gold"] for k in required)}
                )
            plan = n["parsed_plan"]
            if plan is not None:
                flags = impact(
                    plan, case["gold"], motion, physical_agreement(plan, case["gold"], motion)
                )
                direction_heads = (
                    ("axis", "direction") if case["gold"]["operation"] == "retime" else ()
                )
                if {"range_reversed", "speed_reversed"}.intersection(flags) and all(
                    h[k]["confidence"] >= 0.9 for k in (*required, *direction_heads)
                ):
                    high.append(
                        {"id": n["id"], "family": case.get("family", case["group"]), "flags": flags}
                    )
    raw["joint_scope_intent_polarity"] = joint
    raw["high_confidence_reversals"] = high


def latency(parser, cases):
    batch = [x for x in cases if x["gold"] is not None][:32]
    for row in batch[:5]:
        parser.predict(
            row["instruction"], {**MOTION, "selection_s": row["selection_s"]}, guarded=True
        )
    times = []
    for _ in range(2):
        for row in batch:
            start = perf_counter()
            parser.predict(
                row["instruction"], {**MOTION, "selection_s": row["selection_s"]}, guarded=True
            )
            times.append((perf_counter() - start) * 1000)
    times.sort()
    return {
        "count": len(times),
        "median_ms": median(times),
        "p95_ms": times[int(0.95 * (len(times) - 1))],
    }


def evaluate_all(directory, sets, only):
    frozen = json.loads((directory / "frozen-config.json").read_text())
    if frozen["selection_sha256"] != digest(ROOT / "selection.json"):
        raise ValueError("Changed selection protocol.")
    factories = {
        "88": lambda: list(legacy_cases(FRESH_TEST)),
        "77": lambda: list(legacy_cases(TEST_FILE)),
        "140": lambda: list(frozen_holdout()),
        "216": lambda: corpus(SEMANTIC / "corpus", "frozen-test.jsonl"),
        "240": lambda: load(ROOT / "corpus", "frozen-test"),
        "validation": lambda: load(ROOT / "corpus", "development"),
    }
    datasets = {name: factories[name]() for name in sets}
    all_configs = frozen["configuration"]
    summary = {}
    details = {}
    for config, conf in all_configs.items():
        if only and config not in only and config != "T0-E":
            continue
        if digest(Path(conf["weights"])) != conf["sha256"]:
            raise ValueError(f"Changed weights for {config}")
        parser = RelationParser(Path(conf["weights"]), relation_decoding=conf["relation_decoding"])
        ws = workspace(parser, conf["profile"])
        checkpoint = load_checkpoint(Path(conf["weights"]))
        auxiliary = None
        if checkpoint.get("relations"):
            auxiliary = RelationHeads().eval()
            auxiliary.load_state_dict(checkpoint["relations"])
        summary[config] = {
            "weights": conf["weights"],
            "bytes": Path(conf["weights"]).stat().st_size,
            "encoder_parameters": sum(p.numel() for p in parser.encoder.parameters()),
            "head_parameters": sum(p.numel() for p in parser.heads.parameters()),
            "relation_parameters": (
                sum(p.numel() for p in auxiliary.parameters()) if auxiliary else 0
            ),
            "cpu": latency(parser, next(iter(datasets.values()))),
        }
        del checkpoint
        for name, cases in datasets.items():
            cache_key = conf["sha256"], name
            if cache_key not in details:
                neural = neural_evaluate(parser, cases)
                neural["contrast"] = contrast(cases, neural["rows"])
                neural_extra(neural, cases, ws.original.motion)
                rel = (
                    relation_metrics(parser, auxiliary, cases)
                    if auxiliary and name in ("240", "validation")
                    else None
                )
                details[cache_key] = neural, rel
            neural, rel = details[cache_key]
            system = evaluate(ws, cases)
            for mode in ("raw_neural", "relation_veto_neural"):
                if mode == "relation_veto_neural" and conf["relation_decoding"]:
                    veto = Counter()
                    for r, c in zip(neural["rows"], cases, strict=True):
                        if r["parsed_plan"] is None:
                            veto["correct"] += c["gold"] is None
                            continue
                        diagnostic = {}
                        ans = parser.predict(
                            c["instruction"],
                            {**MOTION, "selection_s": c["selection_s"]},
                            diagnostics=diagnostic,
                        )
                        veto["correct"] += matches(ans[0] if ans else None, c["gold"])
                        if not ans:
                            veto[diagnostic.get("reason", "unavailable")] += 1
                    system["relation_veto_neural"] = veto
            system["contrast"] = contrast(cases, system["rows"])
            system["conversions"] = Counter(
                conversion(n, s, ws.original.motion)["conversion"]
                for n, s in zip(neural["rows"], system["rows"], strict=True)
            )
            system["rates"]["false_rejection_of_valid"] = system["counts"]["missed_valid"] / max(
                1, system["counts"]["valid_gold"]
            )
            row = {"system": system, "neural": neural, "relation": rel}
            if config != "T0-E":
                base = json.loads((directory / f"T0-E-{name}.json").read_text())
                row["changes"] = changes(base["system"]["rows"], system["rows"])
            elif name in ("88", "77", "140", "216"):
                baseline = json.loads((SEMANTIC / "evaluation" / f"T0-{name}.json").read_text())
                assert all(
                    a["actual"] == b["actual"] and a["status"] == b["status"]
                    for a, b in zip(baseline["system"]["rows"], system["rows"], strict=True)
                ), name
            write(directory / f"{config}-{name}.json", row)
            summary[config][name] = {
                k: without_rows(v) if v and k != "changes" else v for k, v in row.items()
            }
            print(
                config,
                name,
                {
                    k: system["counts"][k]
                    for k in ("correct", "correct_plan", "incorrect_plan", "high_impact")
                },
                flush=True,
            )
        del parser, ws, auxiliary
    write(directory / "summary.json", summary, True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--diagnostics", action="store_true")
    cli.add_argument("--freeze", nargs=3, type=Path, metavar=("R0", "R1_REMAINING", "R1_PILOT"))
    cli.add_argument("--sets", nargs="+", default=("88", "77", "140", "216", "240", "validation"))
    cli.add_argument("--only", nargs="+")
    args = cli.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    from transformers.utils.logging import disable_progress_bar

    disable_progress_bar()
    if args.diagnostics:
        diagnostics(args.output)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    if args.freeze:
        freeze(args.output, *args.freeze)
        return
    evaluate_all(args.output, args.sets, args.only)


if __name__ == "__main__":
    main()
