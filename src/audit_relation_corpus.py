"""Validate edge spans and reconstruct source plans from complete relation graphs."""

from collections import Counter
import json

from hierarchical_nlp import Semantics, number, to_plan
from relation_corpus import (
    ARGUMENTS,
    CHANGES,
    PREDICATES,
    RELATIONS,
    ROOT,
    SCOPES,
    SEMANTIC,
    load,
    scenarios,
)
from semantic_corpus import item_json
from train_hierarchical_nlp import MOTION, matches
from train_semantic_nlp import corpus


def from_edges(text, g, selection):
    spans = {}
    scope = ""
    op = "crop"
    change = ""
    remove = False
    for p, a, label in g["edges"]:
        if g["predicates"][p][0] not in ("main", "preserve"):
            continue
        role, start, end = g["arguments"][a]
        token = text[start:end]
        if label in ("start", "end", "target", "preserve"):
            spans["keep" if label == "preserve" else label] = [token]
            if label == "target":
                op = "replace"
        elif label in CHANGES:
            op, change = "retime", label
            spans["amount"] = [token]
        elif label in ("selection", "whole"):
            scope = label
        elif label in SCOPES or (label.startswith(("keep_", "drop_")) and role == "length"):
            if "_" in label:
                polarity, scope = label.split("_", 1)
                remove = polarity == "drop"
            else:
                scope = label
            spans["length"] = [token]
    if all(k in spans for k in ("start", "end")):
        scope = "absolute"
    if not scope:
        return None
    if remove:
        if scope == "suffix":
            spans["length"] = [str(MOTION["duration_s"] - number(spans["length"][0]))]
        scope = "after" if scope in ("prefix", "before") else "before"
    return to_plan(Semantics(op, scope, change, spans), {**MOTION, "selection_s": selection})


def check(items):
    stats = Counter()
    conflicts = []
    incomplete = []
    for row, gold, g in items:
        stats["total"] += 1
        if g is None:
            stats["legacy_masked"] += 1
            continue
        for field, catalog in (("predicates", PREDICATES), ("arguments", ARGUMENTS)):
            last_end = 0
            for role, a, b in g[field]:
                assert role in catalog and 0 <= a < b <= len(row["instruction"])
                if last_end > a:
                    stats["overlapping_spans"] += 1
                last_end = b
        edges = set()
        for p, a, label in g["edges"]:
            assert 0 <= p < len(g["predicates"]) and 0 <= a < len(g["arguments"])
            assert label in RELATIONS and (p, a) not in edges
            edges.add((p, a))
        if gold is None:
            continue
        stats["legal"] += 1
        result = from_edges(row["instruction"], g, row["selection_s"])
        if matches(result, gold):
            stats["legal_reconstructed"] += 1
        elif result is None:
            stats["incomplete_graph"] += 1
            incomplete.append(row["instruction"])
        else:
            stats["graph_yields_other_plan"] += 1
            conflicts.append({"instruction": row["instruction"], "gold": gold, "resolved": result})
    return {"counts": stats, "conflicts": conflicts, "incomplete": incomplete}


def main():
    t2 = corpus(SEMANTIC / "corpus", "train-t2.jsonl")
    examples = {x["instruction"]: x for x in map(item_json, scenarios("train", 73, 27109))}
    relations = load(ROOT / "corpus", "train-relations")
    train = []
    for i, (row, relation) in enumerate(zip(t2, relations, strict=True)):
        assert i == relation["index"]
        text = row["command"]["text"]
        case = examples.get(text, {"instruction": text, "gold": None})
        train.append((case, case["gold"], relation["relation"]))
    out = {"train": check(train)}
    for name in ("development", "frozen-test"):
        out[name] = check((c, c["gold"], c["relation"]) for c in load(ROOT / "corpus", name))
    with (ROOT / "graph-audit.json").open("x") as stream:
        json.dump(out, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print({name: part["counts"] for name, part in out.items()})


if __name__ == "__main__":
    main()
