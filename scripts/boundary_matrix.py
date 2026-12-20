"""Real HTTP generations. All paired runs use identical input text, source and seed."""
import argparse
import json
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

CASES = [
    ("start-hands", "Replace the first 2 seconds with a person raising both hands.", "end"),
    ("end-sit", "Replace the last 3 seconds with a person sitting down.", "start"),
    ("end-turn", "Change the ending so that the person stops walking and turns around.", "start"),
    ("end-squat", "Replace the last 2.5 seconds with a person doing a shallow squat.", "start"),
    ("whole-dance", "Replace the entire motion with a person dancing.", "free"),
]


def call(base, path, data=None):
    url = base + path
    incoming = url if data is None else Request(
        url, json.dumps(data).encode(), {"Content-Type": "application/json"})
    with urlopen(incoming, timeout=45) as response:
        return json.load(response)


def wait(base, response):
    deadline = time.monotonic() + 620
    while response["status"] == "pending":
        if time.monotonic() >= deadline:
            raise TimeoutError("Kimodo did not complete")
        time.sleep(.4)
        response = call(base, "api/jobs/" + response["job"])
    return response


def run(base, out):
    out.mkdir(parents=True, exist_ok=False)
    source = call(base, "api/workspace")["track"]
    qpos, fps = np.array(source["qpos"]), source["fps"]
    np.savez_compressed(out / "original.npz", qpos=qpos, fps=fps)
    rows = []
    for name, text, explicit in CASES:
        for mode in ("both", "auto", explicit) if name in ("start-hands", "end-sit", "whole-dance") else ("both", "auto"):
            request = dict(instruction=text, version="original", motion=source["motion_id"], boundary_mode=mode)
            result = wait(base, call(base, "api/edit", request))
            decision = result["decision"]
            row = dict(case=name, mode=mode, instruction=text, status=result["status"], decision=decision,
                       stats=result.get("stats"), message=result.get("message"))
            if result["status"] == "completed":
                edited = np.array(result["track"]["qpos"])
                left, right = decision["boundary"]["frames"]
                assert len(qpos) == len(edited) and fps == result["track"]["fps"]
                assert np.array_equal(edited[:left], qpos[:left]) and np.array_equal(edited[right+1:], qpos[right+1:])
                row["outside_equal"] = True
                row["endpoint_delta"] = []
                for edge, index in (("start", left), ("end", right)):
                    delta = edited[index] - qpos[index]
                    row["endpoint_delta"].append(dict(edge=edge,
                        root_position_m=float(np.linalg.norm(delta[:3])),
                        root_angle_rad=float(2*np.arccos(np.clip(abs(np.dot(
                            edited[index, 3:7], qpos[index, 3:7]) /
                            (np.linalg.norm(edited[index, 3:7]) * np.linalg.norm(qpos[index, 3:7]))), 0, 1))),
                        joint_rms_rad=float(np.sqrt(np.mean(delta[7:]**2))),
                        exact=bool(np.array_equal(edited[index], qpos[index]))))
                    if decision["boundary"][edge] == "preserved":
                        assert row["endpoint_delta"][-1]["exact"], (name, mode, edge)
                output = out / f"{name}-{mode}.npz"
                np.savez_compressed(output, qpos=edited, fps=fps)
                row["trajectory"] = output.name
            rows.append(row)
            (out/"summary.json").write_text(json.dumps(rows, indent=2))
            print(name, mode, result["status"], decision.get("reason"), flush=True)
    invalid = call(base, "api/edit", dict(instruction="Replace the motion from 2 to 4 seconds with a wave.",
                                         version="original", motion=source["motion_id"], boundary_mode="free"))
    assert invalid["decision"]["reason"] == "boundary_conflict"
    (out/"invalid-seam.json").write_text(json.dumps(invalid, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:29867/")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.url, args.output)
