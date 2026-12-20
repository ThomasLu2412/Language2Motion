"""Evaluate interpretation and execution decisions through Workspace.edit."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from generation import DEFAULT_KIMODO, KimodoClient
from motion_ops import anchor_frames
from nlp_training_data import held_out
from structured_nlp import StructuredParser
from train_hierarchical_nlp import MOTION, TEST_FILE, matches
from train_structured_nlp import FRESH_TEST, OUTPUT, PROJECT, gold_for
from trajectory import G1_SCENE
from webapp import DEFAULT_SONIC, DEFAULT_VIEWER, Workspace


DECISION_TEST = PROJECT / "examples/decision_holdout.tsv"
MANIFEST = PROJECT / "outputs/decision-audit/holdout.sha256"


def frozen_holdout():
    digest = hashlib.sha256(DECISION_TEST.read_bytes()).hexdigest()
    if digest != MANIFEST.read_text().split()[0]:
        raise ValueError("The independent holdout differs from its frozen manifest.")
    for line in DECISION_TEST.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        group, text, spec, *selected = line.split("\t")
        selection = [float(key) for key in selected[0].split(",")] if selected else None
        expected = None
        if spec != "-":
            operation, start, end, *tail = spec.split("|")
            params = {}
            if operation == "replace":
                params["prompt"] = tail[0]
            if operation == "retime":
                numerator, _, denominator = tail[0].partition("/")
                params["speed_factor"] = float(Fraction(numerator) / Fraction(denominator or "1"))
            expected = {"operation": operation, "scope": {"start_s": float(start), "end_s": float(end)},
                        "parameters": params, "preserve_outside": len(tail) > 1 and tail[1] == "true"}
        yield {"instruction": text, "group": group, "gold": expected, "selection_s": selection}


def regression(path):
    for example in held_out(path):
        yield {"instruction": example.text, "group": example.group, "gold": gold_for(example),
               "selection_s": MOTION["selection_s"]}


def physical_agreement(actual, gold, motion, *, stable=False):
    if actual is None or gold is None:
        return "same_refusal" if actual is gold else "different_decision"
    if actual["operation"] != gold["operation"]:
        return "different_trajectory_operation"
    if actual["operation"] == "replace":
        a, b = (anchor_frames(motion, p["scope"]["start_s"], p["scope"]["end_s"], stable=stable)
                for p in (actual, gold))
        if a != b:
            return "different_trajectory_operation"
        if actual["parameters"]["prompt"].strip(" .,").casefold() != gold["parameters"]["prompt"].casefold():
            return "different_prompt_physical_effect_unknown"
        return "same_generation_request"
    try:
        a, _ = Workspace.execute_direct(motion, actual, stable=stable)
        b, _ = Workspace.execute_direct(motion, gold, stable=stable)
    except ValueError:
        return "direct_gold_or_plan_unexecutable"
    if a.fps == b.fps and np.array_equal(a.qpos, b.qpos):
        return "same_direct_trajectory"
    return "different_trajectory_operation"


def impact(actual, gold, motion, effect):
    if actual is None:
        return []
    if gold is None:
        return ["unexpected_edit"]
    if actual["operation"] != gold["operation"]:
        return ["wrong_operation"]
    if effect in ("same_direct_trajectory", "same_generation_request"):
        return []
    start, end = (actual["scope"][key] for key in ("start_s", "end_s"))
    gstart, gend = (gold["scope"][key] for key in ("start_s", "end_s"))
    eps = 1 / motion.fps + 1e-9
    flags = []
    if ((start <= eps and abs(gend-motion.duration) <= eps and gstart > eps and end < motion.duration-eps)
            or (gstart <= eps and abs(end-motion.duration) <= eps and start > eps and gend < motion.duration-eps)):
        flags.append("range_reversed")
    if start < gstart-eps or end > gend+eps:
        flags.append("range_expanded")
    if end < gstart-eps or start > gend+eps:
        flags.append("range_disjoint")
    if actual["operation"] == "retime":
        a, b = (p["parameters"]["speed_factor"] for p in (actual, gold))
        if (a-1)*(b-1) < -1e-9:
            flags.append("speed_reversed")
    return flags


def evaluate(workspace, cases):
    totals = Counter()
    groups = {}
    details = []
    motion = workspace.original.motion
    for row_id, case in enumerate(cases, 1):
        selected = case["selection_s"]
        selection = ({"version": "original", "epoch": workspace.selection_epoch,
                      "start_s": selected[0], "end_s": selected[1]} if selected else None)
        response = workspace.edit(case["instruction"], "original", selection, dispatch_only=True)
        decision = response["decision"]
        accepted = response["status"] in ("completed", "dispatchable")
        actual = decision.get("plan") if accepted else None
        gold = case["gold"]
        right = matches(actual, gold)
        effect = physical_agreement(actual, gold, motion, stable=workspace.policy.stable_frames)
        high_impact = impact(actual, gold, motion, effect)
        strict_only = not right and effect in ("same_direct_trajectory", "same_generation_request")
        count = {
            "total": 1, "valid_gold": gold is not None, "reject_gold": gold is None,
            "correct": right, "accepted": accepted, "correct_plan": right and accepted,
            "incorrect_plan": accepted and not right, "missed_valid": not accepted and gold is not None,
            "correct_reject": right and not accepted, "rejected": not accepted,
            "high_impact": bool(high_impact), "strict_only": strict_only,
            "different_trajectory_operation": effect == "different_trajectory_operation",
            "different_prompt_physical_effect_unknown": effect == "different_prompt_physical_effect_unknown",
            **decision["stages"],
        }
        totals.update(count)
        groups.setdefault(case["group"], Counter()).update(count)
        details.append({"id": row_id, **case, "actual": actual, "status": response["status"],
                        "message": response.get("message"), "decision": decision,
                        "strict_match": right, "physical_agreement": effect, "high_impact": high_impact})
    rates = {
        "correct_plan_per_utterance": totals["correct_plan"] / totals["total"],
        "incorrect_plan_per_utterance": totals["incorrect_plan"] / totals["total"],
        "correct_coverage": totals["correct_plan"] / totals["valid_gold"],
        "conditional_precision": totals["correct_plan"] / max(1, totals["accepted"]),
        "correct_rejection": totals["correct_reject"] / totals["reject_gold"],
    }
    return {"counts": totals, "rates": rates, "groups": groups, "rows": details}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True, help="New JSON file, created exclusively.")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--profiles", nargs="+", choices=list("ABCDE"), default=list("ABCDE"))
    cli.add_argument("--sets", nargs="+", choices=("88", "77", "independent"), default=("88", "77", "independent"))
    args = cli.parse_args()
    if args.output.exists():
        cli.error("--output must be a new file")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    from transformers.utils.logging import disable_progress_bar
    disable_progress_bar()

    model = StructuredParser(OUTPUT / "structured.pt", device=args.device)
    scene = DEFAULT_SONIC / "gear_sonic_deploy" / G1_SCENE
    vendor = DEFAULT_VIEWER / "scene_recon/web/vendor"
    motion = PROJECT / "outputs/hierarchical-nlp/walking_quip_360_R_002__A428.npz"
    factories = {"88": lambda: regression(FRESH_TEST), "77": lambda: regression(TEST_FILE),
                 "independent": frozen_holdout}
    datasets = {name: list(factories[name]()) for name in args.sets}
    report = {"device": args.device, "generation_mode": "preflight_only", "profiles": {}}
    for profile in args.profiles:
        generator = KimodoClient(DEFAULT_KIMODO, scene)
        workspace = Workspace(motion, scene, vendor, generator, model, profile)
        report["profiles"][profile] = {}
        for dataset in args.sets:
            result = evaluate(workspace, datasets[dataset])
            report["profiles"][profile][dataset] = result
            n = result["counts"]
            print(profile, dataset, {k: n[k] for k in ("correct", "correct_plan", "incorrect_plan", "missed_valid",
                  "correct_reject", "high_impact", "kimodo_dispatchable")}, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
