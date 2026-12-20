"""Drive the deployed page with real Chromium, and save the HTTP-returned demos."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
from playwright.sync_api import expect, sync_playwright


def plan(op, start, stop, **parameters):
    return {"operation": op, "scope": {"start_s": start, "end_s": stop},
            "parameters": parameters, "preserve_outside": False}


WALK_PROMPT = "a person walks forward with both hands raised above their head"
NEURAL_PROMPT = "raising both hands to shoulder height and holding them there"
DEMOS = (
    ("crop", "Crop from 1 to 3 seconds.", "rule", plan("crop", 1, 3), None, None, 100),
    ("retime", "Speed up by 25% from 2 to 5 seconds.", "rule",
     plan("retime", 2, 5, speed_factor=1.25), None, None, 425),
    ("selection", "Crop this section.", "rule", plan("crop", 1.4, 3), (1.4, 3.0), None, 80),
    ("rule-replace", f"Replace the motion from 2 to 5 seconds with {WALK_PROMPT}.",
     "rule_replace", plan("replace", 2, 5, prompt=WALK_PROMPT), None, None, 455),
    ("neural-replace", f"Have the initial 3.35 seconds become {NEURAL_PROMPT}.",
     "neural", plan("replace", 0, 3.35, prompt=NEURAL_PROMPT), None, None, 455),
    ("disjoint-rejection", "Export the first 2 seconds and the last 3 seconds in one clip.",
     None, None, None, "unsupported_disjoint_crop", None),
    ("missing-selection", "Crop this section.", None, None, None, "selection_missing", None),
)


def write(path, data):
    with path.open("x") as stream:
        json.dump(data,stream,indent=2,ensure_ascii=False,allow_nan=False)
        stream.write("\n")


def park(page, t):
    # Drive the real slider input listener at a deterministic time.
    page.locator("#timeline").evaluate(
        "(slider, value) => {slider.value = String(value); slider.dispatchEvent(new Event('input'));}", t)
    assert math.isclose(float(page.locator("#timeline").input_value()), t, abs_tol=0.002)


def same_plan(actual, gold):
    return (actual["operation"] == gold["operation"] and actual["parameters"] == gold["parameters"]
            and actual["preserve_outside"] == gold["preserve_outside"]
            and all(math.isclose(actual["scope"][k], gold["scope"][k], abs_tol=1e-8) for k in gold["scope"]))


def run(base, output):
    output.mkdir(parents=True)
    errors, http_errors, rows = [], [], []
    checks = {}
    with sync_playwright() as p:
        with p.chromium.launch(headless=True, args=[
            "--no-sandbox", "--disable-dev-shm-usage", "--enable-unsafe-swiftshader",
            "--use-gl=angle", "--use-angle=swiftshader",
        ]) as browser:
            page = browser.new_page(viewport={"width": 1440, "height": 930}, reduced_motion="reduce")
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.on("response", lambda response: http_errors.append([response.status,response.url])
                    if response.status >= 400 and not response.url.endswith("/favicon.ico") else None)
            start = time.perf_counter()
            with page.expect_response(lambda res: res.url.endswith("/api/workspace")) as response:
                root = page.goto(base, wait_until="domcontentloaded", timeout=120_000)
            workspace = response.value.json()
            source = workspace["track"]
            assert root.status==200 and source["id"]=="original"
            expect(page.locator("#apply")).to_be_enabled(timeout=60_000)
            expect(page.locator("canvas")).to_be_visible()
            checks["load_seconds"] = time.perf_counter()-start
            checks["canvas"] = page.locator("canvas").count()
            np.savez_compressed(output/"original.npz",qpos=np.asarray(source["qpos"]),fps=source["fps"])

            page.locator("#play").click()
            expect(page.locator("#play")).to_have_attribute("aria-label","Pause")
            page.wait_for_function("Number(document.getElementById('timeline').value) > 0.08")
            page.locator("#play").click()
            expect(page.locator("#play")).to_have_attribute("aria-label","Play")
            park(page,2)
            page.locator("#reset").click()
            checks["original_play_seek_reset"] = True
            page.screenshot(path=str(output/"original.png"))

            for name,text,route,gold,selection,reject,frames in DEMOS:
                page.locator("#original").click()
                expect(page.locator("#original")).to_have_attribute("aria-pressed", "true")
                if page.locator("#play").get_attribute("aria-label") == "Pause":
                    page.locator("#play").click()
                assert page.locator("#selection-start").input_value() == ""
                assert page.locator("#selection-end").input_value() == ""
                if selection:
                    for index, label in enumerate(("start","end")):
                        park(page,selection[index])
                        page.locator(f"#selection-{label}-here").click()
                        assert float(page.locator(f"#selection-{label}").input_value()) == selection[index]

                page.locator("#instruction").fill(text)
                poll_responses = []
                def listen(response):
                    if "/api/jobs/" in response.url:
                        poll_responses.append(response)
                page.on("response",listen)
                started=time.perf_counter()
                with page.expect_response(lambda r:r.url.endswith("/api/edit") and r.request.method=="POST") as response:
                    page.locator("#apply").click()
                initial=response.value.json()
                sent=response.value.request.post_data_json
                assert sent["version"] == "original"
                if selection:
                    assert sent["selection"] == {"version":"original","epoch":workspace["selection_epoch"],
                                                 "start_s":selection[0],"end_s":selection[1]}
                row={"id":name,"instruction":text,"request":sent,"expected_plan":gold,"expected_rejection":reject,
                     "initial_status":initial["status"],"initial_decision":initial["decision"]}
                if initial["status"]=="pending":
                    expect(page.locator("#status")).to_contain_text("Generating with Kimodo")
                    expect(page.locator("#edit-plan")).to_contain_text("replace")
                    page.screenshot(path=str(output/f"{name}-pending.png"))
                expect(page.locator("#apply")).to_be_enabled(timeout=180_000)
                page.remove_listener("response",listen)
                polls=[r.json() for r in poll_responses]
                result = polls[-1] if polls else initial
                decision=result["decision"]
                row.update(status=result["status"], decision=decision, stats=result.get("stats"),
                           polls=[r["status"] for r in polls], elapsed_seconds=time.perf_counter()-started,
                           visible_status=page.locator("#status").inner_text())
                if reject:
                    assert result["status"]!="completed" and decision["reason"]==reject and "track" not in result, row
                    expect(page.locator("#status")).to_have_attribute("data-state","attention")
                    expect(page.locator("#original")).to_have_attribute("aria-pressed","true")
                else:
                    assert result["status"]=="completed" and decision["route"]==route and decision["stages"]["validated"], row
                    assert same_plan(decision["plan"],gold), row
                    track=result["track"]
                    assert len(track["qpos"]) == frames, track["label"]
                    expect(page.locator("#status")).to_have_attribute("data-state","success")
                    expect(page.locator("#edit-plan")).to_contain_text("Neural" if route=="neural" else "Rule")
                    expect(page.locator("#edited")).to_have_attribute("aria-pressed","true")
                    expect(page.locator("#play")).to_have_attribute("aria-label","Pause")
                    if gold["operation"] == "replace":
                        assert initial["status"]=="pending" and polls and decision["stages"]["kimodo_completed"], row
                        left,right=result["stats"]["source_frames"]
                        qpos=np.asarray(track["qpos"])
                        original=np.asarray(source["qpos"])
                        boundary = decision["boundary"]
                        assert boundary["start"] == ("free" if name == "neural-replace" else "preserved")
                        assert boundary["end"] == "preserved"
                        assert np.array_equal(qpos[:left],original[:left])
                        assert np.array_equal(qpos[right:],original[right:])
                        assert bool(np.array_equal(qpos[left],original[left])) == (boundary["start"] == "preserved")
                        row["boundary"] = boundary
                        assert not np.array_equal(qpos[left+1:right],original[left+1:right])
                    np.savez_compressed(output/f"{name}.npz",qpos=np.asarray(track["qpos"]),fps=track["fps"])
                    row["track"]={k:v for k,v in track.items() if k!="qpos"}
                    row["track"]["frames"]=frames
                    row["trajectory"]=f"{name}.npz"
                    page.locator("#play").click()
                    park(page, min(2.1, track["duration_s"] / 2))
                page.screenshot(path=str(output/f"{name}.png"))
                row["screenshot"]=f"{name}.png"
                write(output/f"{name}.json",row)
                rows.append(row)
                print(name, row["status"], decision.get("route"), round(row["elapsed_seconds"],2), flush=True)

            crop=next(r["track"] for r in rows if r["id"]=="crop")
            final=next(r["track"] for r in rows if r["id"]=="neural-replace")
            page.locator("#version-history").select_option(crop["id"])
            expect(page.locator("#track-info")).to_contain_text("100 frames")
            park(page,1)
            page.locator("#original").click()
            expect(page.locator("#track-info")).to_contain_text("455 frames")
            assert math.isclose(float(page.locator("#timeline").input_value()), 1, abs_tol=0.002)
            page.locator("#edited").click()
            expect(page.locator("#version-history")).to_have_value(final["id"])
            checks["history_and_same_playhead"] = True
            checks["selection_clears_on_version_switch"] = all(
                page.locator(f"#selection-{label}").input_value()=="" for label in ("start","end"))
            assert checks["selection_clears_on_version_switch"]
            checks["browser_version"] = browser.version
            checks["browser"] = "Playwright headless Chromium with SwiftShader WebGL"
            write(output/"summary.json",{"browser_checks":checks,"demos":rows,
                                           "page_errors":errors,"http_errors":http_errors})
            assert not errors and not http_errors,(errors,http_errors)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--url",default="http://127.0.0.1:18786/")
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    run(args.url,args.output)
