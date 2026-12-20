"""Verify the portable web release without starting a second generator."""
import argparse
import json
from pathlib import Path

import numpy as np
from playwright.sync_api import expect, sync_playwright


def run(url, output):
    output.mkdir(parents=True, exist_ok=False)
    with sync_playwright() as pw, pw.chromium.launch(
        args=["--no-sandbox", "--disable-dev-shm-usage", "--enable-unsafe-swiftshader",
              "--use-gl=angle", "--use-angle=swiftshader"]
    ) as browser:
        page = browser.new_page(viewport={"width": 1440, "height": 940})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url, timeout=90000)
        expect(page.locator("#apply")).to_be_enabled(timeout=90000)
        expect(page.locator("canvas")).to_be_visible()
        workspace = page.request.get(url+"api/workspace").json()
        original = workspace["track"]
        library = page.request.get(url+"api/library").json()["motions"]
        assert len(library) == 1173 and original["fps"] == 50 and len(original["qpos"]) == 455

        def edit(text, generating=False):
            page.locator("#instruction").fill(text)
            with page.expect_response("**/api/edit") as event:
                page.locator("#apply").click()
            response = event.value.json()
            if generating:
                assert response["status"] == "pending", response
                job = url+"api/jobs/"+response["job"]
                expect(page.locator("#apply")).to_be_enabled(timeout=180000)
                response = page.request.get(job).json()
            assert response["status"] == "completed", response
            return response

        crop=edit("Crop from 1 to 3 seconds.")
        assert crop["track"]["qpos"] == original["qpos"][50:150]
        page.locator("#original").click()
        expect(page.locator("#editing-base")).to_have_text("Editing: Original")
        retime=edit("Speed up by 25% from 2 to 5 seconds.")
        assert len(retime["track"]["qpos"]) == 425 and retime["track"]["fps"] == 50
        page.locator("#original").click()
        expect(page.locator("#editing-base")).to_have_text("Editing: Original")
        motion=edit("Have the initial 3.35 seconds become raising both hands to shoulder height and holding them there.",
                    generating=True)
        trace=motion["decision"]
        assert trace["route"] == "neural" and trace["stages"]["kimodo_completed"], trace
        boundary=trace["boundary"]
        assert boundary["start"] == "free" and boundary["end"] == "preserved", boundary
        right=boundary["frames"][1]
        generated=np.asarray(motion["track"]["qpos"])
        reference=np.asarray(original["qpos"])
        assert generated.shape == reference.shape
        assert np.array_equal(generated[right:], reference[right:]) and not np.array_equal(generated[0], reference[0])
        page.screenshot(path=str(output/"real-replacement.png"))
        page.goto(url+"chair-demo.html")
        expect(page.locator("#chair-track")).to_be_enabled(timeout=90000)
        page.locator("#chair-track").select_option("connector_and_sit_B")
        expect(page.locator("canvas")).to_be_visible()
        page.locator("#chair-play").click()
        expect(page.locator("#chair-play")).to_have_text("Pause")
        page.goto(url+"chair-edit.html")
        expect(page.locator("#apply")).to_be_enabled(timeout=90000)
        page.locator("#instruction").fill("Sit on chair B instead of chair A.")
        page.locator("#apply").click()
        expect(page.locator("#track-info")).to_contain_text("Chair B")
        expect(page.locator("#edit-plan")).to_contain_text("Precomputed trajectory")
        page.locator("#instruction").fill("Return to chair A.")
        page.locator("#apply").click()
        expect(page.locator("#track-info")).to_contain_text("Chair A")
        assert not errors, errors
        report={"browser":browser.version,"catalog":len(library),"crop_frames":100,"retime_frames":425,
                "kimodo":{"real_jobs":1,"route":trace["route"],"boundary":boundary,"outside_exact":True,
                          "frames":len(generated),"fps":motion["track"]["fps"],
                          "generation_ms":motion["stats"]["generation_ms"]},
                "chair_demo_playback":True,"chair_edit_A_to_B_to_A":True,"javascript_errors":errors}
        (output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(report))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url",default="http://127.0.0.1:18787/")
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    run(args.url,args.output)
