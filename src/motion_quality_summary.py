"""Summarize paired motion measurements and create an unscored review sheet."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from motion_quality import differences, stats
from motion_quality_run import BASE, write_json


def grouped(rows, value):
    measured = [row for row in rows if (value(row) is not None)]
    return {
        "n": len(measured),
        "median": median(value(row) for row in measured) if measured else None,
        "distribution": stats([value(row) for row in measured]),
    }


def compare(rows, get):
    series = {s: [get(row["stages"][s]) for row in rows] for s in ("M0", "M1", "M2")}
    pair = [
        (a, b)
        for a, b in zip(series["M1"], series["M2"], strict=True)
        if a is not None and b is not None
    ]
    return {
        "stages": {s: grouped(values, lambda v: v) for s, values in series.items()},
        "paired_M2_minus_M1": grouped([b - a for a, b in pair], lambda v: v),
        "M2_smaller": sum(b < a - 1e-9 for a, b in pair),
        "M2_larger": sum(b > a + 1e-9 for a, b in pair),
        "M2_tied": sum(abs(b - a) <= 1e-9 for a, b in pair),
    }


def build(base, runs, metrics, output):
    data = json.loads((metrics / "generated.json").read_text())
    rows = [row for row in data if row["status"] == "completed"]
    out = {
        "status": dict(Counter(row["status"] for row in data)),
        "timing": {},
        "paired_segment_measures": {},
        "paired_seams": {},
        "two_seed_same_task": {},
    }
    for key in (
        "wall_seconds",
        "model_call_seconds",
        "cuda_peak_allocated_bytes",
        "cuda_peak_reserved_bytes",
        "anchor_joint_roundtrip_error_rad",
        "anchor_orientation_roundtrip_error_rad",
    ):
        out["timing"][key] = grouped(rows, lambda r: r.get(key, r["stats"].get(key)))
    out["timing"]["first_wall_seconds"] = rows[0]["wall_seconds"] if rows else None
    out["timing"]["warm_wall_seconds"] = grouped(rows[1:], lambda r: r["wall_seconds"])
    for field in (
        "ground_foot_max_penetration_m",
        "ground_foot_penetration_frames",
        "joint_limit_frames",
        "self_collision_frames",
    ):
        out["paired_segment_measures"][field] = compare(rows, lambda x: x[field])
    for h in (0.02, 0.035, 0.05):
        out["paired_segment_measures"][f"slide_speed_at_{h}m"] = compare(
            rows, lambda x: (x["contact_proxy"][str(h)]["ankle_xy_speed_m_s"] or {}).get("mean")
        )
    for name in ("root_linear", "root_angular", "joint"):
        for quantity in ("dv", "accel_window_max"):
            pairs = [
                {"stages": {s: row["stages"][s]["seam"][i] for s in ("M0", "M1", "M2")}}
                for row in rows
                for i in range(2)
            ]
            out["paired_seams"][f"{name}_{quantity}"] = compare(
                pairs, lambda x: x[name][quantity] if x is not None else None
            )
    for key in ("root_translation_m", "root_rotation_rad", "joints_abs_rad"):
        out["paired_segment_measures"][f"anchor_{key}"] = compare(
            rows, lambda x: x["anchors"][key]["max"]
        )
    out["preservation"] = {
        name: sum(row["stages"]["M2"][name]["exact"] for row in rows)
        for name in ("anchors", "outside")
    }
    for case in sorted({row["id"] for row in rows}):
        results = sorted([row for row in rows if row["id"] == case], key=lambda r: r["seed"])
        if len(results) != 2:
            continue
        segments = []
        local = []
        for row in results:
            with np.load(
                runs / case / str(row["seed"]) / "stages.npz", allow_pickle=False
            ) as store:
                m1 = store["world_unfused_qpos"]
                m2 = store["world_fused_qpos"]
            ramp = max(1, min(round(row["fps"] * 0.3), (len(m2) - 1) // 2))
            local.append(differences(m1[ramp:-ramp], m2[ramp:-ramp]))
            segments.append(m2)
        out["two_seed_same_task"][case] = {
            "seed_qpos_difference_after_fusion": differences(*segments),
            "core_M1_vs_M2": local,
        }
    output.mkdir(parents=True)
    write_json(output / "paired.json", out)
    with (output / "manual-review.tsv").open("x", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(
            [
                "task",
                "seed",
                "prompt",
                "video",
                "condition",
                "target_present_0_to_2",
                "direction_correct_0_to_2_or_na",
                "order_correct_0_to_2_or_na",
                "extra_motion_0_to_2",
                "anchor_compromise_0_to_2",
                "reviewer",
                "notes",
            ]
        )
        for row in rows:
            fn = f'{row["id"]}-{row["seed"]}.mp4'
            source = next(
                (p / fn for p in (base / "videos", base / "videos-extra") if (p / fn).is_file()),
                None,
            )
            for phase in ("M1", "M2"):
                writer.writerow(
                    [
                        row["id"],
                        row["seed"],
                        row["prompt"],
                        str(source) if source else "",
                        phase,
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                    ]
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    build(a.base, a.runs, a.metrics, a.output)
