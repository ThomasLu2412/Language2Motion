"""Compare immutable E and E+ profiles with bounded contract repairs."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import torch

from evaluate_edit_decisions import FRESH_TEST, OUTPUT, PROJECT, TEST_FILE, evaluate, frozen_holdout
from evaluate_relation_nlp import changes
from evaluate_semantic_nlp import legacy_cases
from motion_ops import anchor_frames
from relation_corpus import ROOT as RELATION, load
from semantic_corpus import ROOT as SEMANTIC
from structured_nlp import StructuredParser
from train_relation_nlp import workspace
from train_semantic_nlp import corpus


PROFILES = ("E", "E+", "E-frames", "E-semantics", "E-final")


def engineering_cases():
    for row in (PROJECT / "examples/contract_final_checks.tsv").read_text().splitlines():
        if not row or row.startswith("#"):
            continue
        group, instruction, spec = row.split("\t")
        plan = None
        if spec != "-":
            operation, start, stop, *args = spec.split("|")
            params = {}
            if operation == "replace":
                params["prompt"] = args[0]
            elif operation == "retime":
                params["speed_factor"] = float(Fraction(args[0]))
            plan = {
                "operation": operation,
                "scope": {"start_s": float(start), "end_s": float(stop)},
                "parameters": params,
                "preserve_outside": len(args) > 1 and args[1] == "true",
            }
        yield {"group": group, "instruction": instruction, "gold": plan, "selection_s": None}


def physical_signature(ws, plan):
    if plan is None:
        return None
    motion = ws.original.motion
    stable = ws.policy.stable_frames
    if plan["operation"] == "replace":
        s = plan["scope"]
        return {"anchors": anchor_frames(motion, s["start_s"], s["end_s"], stable=stable)}
    output, _ = ws.execute_direct(motion, plan, stable=stable)
    return {
        "sha256_qpos": hashlib.sha256(output.qpos.tobytes()).hexdigest(),
        "shape": output.qpos.shape,
        "fps": output.fps,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    from transformers.utils.logging import disable_progress_bar

    disable_progress_bar()
    parser = StructuredParser(OUTPUT / "structured.pt")
    data = {
        "88": list(legacy_cases(FRESH_TEST)),
        "77": list(legacy_cases(TEST_FILE)),
        "140": list(frozen_holdout()),
        "216": corpus(SEMANTIC / "corpus", "frozen-test.jsonl"),
        "240": load(RELATION / "corpus", "frozen-test"),
        "40-contract": list(engineering_cases()),
    }
    reference = {}
    summary = {}
    for policy in PROFILES:
        ws = workspace(parser, policy)
        summary[policy] = {}
        for name, cases in data.items():
            res = evaluate(ws, cases)
            if policy in ("E", "E+") and name != "40-contract":
                key = "T0-Eplus" if policy == "E+" else "T0-E"
                historic = json.loads((RELATION / "evaluation" / f"{key}-{name}.json").read_text())[
                    "system"
                ]
                assert historic["counts"] == res["counts"], (policy, name)
                assert all(
                    a["actual"] == b["actual"] and a["status"] == b["status"]
                    for a, b in zip(historic["rows"], res["rows"], strict=True)
                ), (policy, name)
            for row in res["rows"]:
                row["physical_output"] = physical_signature(ws, row["actual"])
            if policy == "E":
                reference[name] = res
            else:
                old = reference[name]["rows"]
                res["changes_vs_E"] = changes(old, res["rows"])
                res["same_plan_different_samples"] = [
                    {"id": b["id"], "before": a["physical_output"], "after": b["physical_output"]}
                    for a, b in zip(old, res["rows"], strict=True)
                    if a["actual"] is not None
                    and a["actual"] == b["actual"]
                    and a["physical_output"] != b["physical_output"]
                ]
                res["normal_operation_regression"] = [
                    b["id"]
                    for a, b in zip(old, res["rows"], strict=True)
                    if a["gold"] is not None and a["strict_match"] and not b["strict_match"]
                ]
            with (args.output / f"{policy}-{name}.json").open("x") as f:
                json.dump(res, f, ensure_ascii=False)
            summary[policy][name] = {k: v for k, v in res.items() if k != "rows"}
            print(
                policy,
                name,
                res["counts"]["correct"],
                res["counts"]["incorrect_plan"],
                res["counts"]["high_impact"],
                flush=True,
            )
    with (args.output / "summary.json").open("x") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
