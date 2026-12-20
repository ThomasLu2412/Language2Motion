"""Complete real T0+E crop, retime and asynchronous Kimodo HTTP requests."""

import argparse
import json
from pathlib import Path
from threading import Thread
from time import perf_counter, sleep
from urllib.request import Request, urlopen

import numpy as np
import torch

from generation import DEFAULT_KIMODO, DEMO_PROMPT, KimodoClient
from motion_quality import ForwardKinematics, differences, seam
from motion_quality_run import BASE, sha, write_json
from structured_nlp import StructuredParser
from train_hierarchical_nlp import matches
from train_structured_nlp import OUTPUT
from webapp import DEFAULT_VIEWER, WebServer, Workspace


def get(base, endpoint, payload=None):
    request = base + endpoint
    if payload is not None:
        request = Request(
            request, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
        )
    with urlopen(request, timeout=30) as result:
        return json.load(result)


def launch(plan, output, device):
    torch.set_num_threads(4)
    output.mkdir(parents=True)
    parser = StructuredParser(OUTPUT / "structured.pt")
    scene = Path(plan["scene"])
    client = KimodoClient(DEFAULT_KIMODO, scene, device=device)
    ws = Workspace(
        Path(plan["sources"]["walk-turn"]["file"]),
        scene,
        DEFAULT_VIEWER / "scene_recon/web/vendor",
        client,
        parser,
        "E",
    )
    instructions = (
        (
            "crop",
            "Crop from 1 to 3 seconds.",
            {
                "operation": "crop",
                "scope": {"start_s": 1.0, "end_s": 3.0},
                "parameters": {},
                "preserve_outside": False,
            },
        ),
        (
            "retime",
            "Speed up by 25% from 2 to 5 seconds.",
            {
                "operation": "retime",
                "scope": {"start_s": 2.0, "end_s": 5.0},
                "parameters": {"speed_factor": 1.25},
                "preserve_outside": False,
            },
        ),
        (
            "replace",
            "Replace the motion from 2 to 5 seconds with " + DEMO_PROMPT + ".",
            {
                "operation": "replace",
                "scope": {"start_s": 2.0, "end_s": 5.0},
                "parameters": {"prompt": DEMO_PROMPT},
                "preserve_outside": False,
            },
        ),
    )
    rows = []
    fk = ForwardKinematics(scene)
    with WebServer(("127.0.0.1", 0), ws) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            source = get(base, "/api/workspace")
            for kind, text, gold in instructions:
                start = perf_counter()
                initial = get(
                    base, "/api/edit", {"instruction": text, "version": source["track"]["id"]}
                )
                reply = initial
                polls = []
                while reply.get("status") == "pending" and perf_counter() - start < 610:
                    sleep(0.75)
                    reply = get(base, f"/api/jobs/{initial['job']}")
                    polls.append({"seconds": perf_counter() - start, "status": reply.get("status")})
                row = {
                    "operation": kind,
                    "instruction": text,
                    "gold": gold,
                    "initial": {k: v for k, v in initial.items() if k != "track"},
                    "polls": polls,
                    "response": {k: v for k, v in reply.items() if k != "track"},
                    "wall_seconds": perf_counter() - start,
                }
                decision = reply.get("decision", {})
                row["matches_gold"] = matches(decision.get("plan"), gold)
                track = reply.get("track")
                if track:
                    with ws.lock:
                        exact = ws.versions[track["id"]].motion
                    q = np.asarray(track["qpos"])
                    exact.save(output / f"{kind}.npz")
                    row["track"] = {k: v for k, v in track.items() if k != "qpos"}
                    row["track"]["frames"] = len(q)
                    row["http_preview_equal_to_round6"] = bool(
                        np.array_equal(q, np.round(exact.qpos, 6))
                    )
                    row["npz_sha256"] = sha(output / f"{kind}.npz")
                    row["final_kinematics"] = fk.measure(exact.qpos, exact.fps)
                    if kind == "replace":
                        a, b = reply["stats"]["source_frames"]
                        original = ws.original.motion
                        row["anchors"] = differences(exact.qpos[[a, b]], original.qpos[[a, b]])
                        row["outside"] = differences(
                            np.concatenate((exact.qpos[:a], exact.qpos[b + 1 :])),
                            np.concatenate((original.qpos[:a], original.qpos[b + 1 :])),
                        )
                        row["seams"] = [
                            seam(exact.qpos, a, exact.fps, "left"),
                            seam(exact.qpos, b, exact.fps, "right"),
                        ]
                write_json(output / f"{kind}.json", row)
                rows.append(row)
                print(kind, reply["status"], round(row["wall_seconds"], 2), flush=True)
        finally:
            server.shutdown()
            thread.join()
            client.close()
    write_json(
        output / "summary.json",
        {
            "profile": "E",
            "T0_sha256": sha(OUTPUT / "structured.pt"),
            "requests": rows,
            "browser": "not tested",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    launch(json.loads((args.base / "plan.json").read_text()), args.output, args.device)
