"""Exercise lazy source loading, branching and cross-source generation in real Chromium."""
import argparse
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def run(url, output):
    output.mkdir(parents=True, exist_ok=False)
    with sync_playwright() as p, p.chromium.launch(args=[
        "--no-sandbox", "--disable-dev-shm-usage", "--enable-unsafe-swiftshader",
        "--use-gl=angle", "--use-angle=swiftshader",
    ]) as chromium:
        page = chromium.new_page(viewport={"width": 1440, "height": 930})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url, timeout=90000)
        expect(page.locator("canvas")).to_be_visible(timeout=90000)
        workspace = page.request.get(url+"api/workspace").json()
        source = workspace["track"]
        catalog = page.request.get(url+"api/library").json()["motions"]
        assert len(catalog) >= 1173 and all("qpos" not in x for x in catalog)
        motions = {row["motion_id"]: row for row in catalog}

        def edit(instruction):
            page.locator("#instruction").fill(instruction)
            with page.expect_response("**/api/edit") as hit:
                page.locator("#apply").click()
            return hit.value.json()

        def choose(motion):
            page.locator("#sample").click()
            page.locator("#motion-search").fill(motion)
            page.locator("#motion-category").select_option("")
            page.locator(f'[data-motion="{motion}"]').click()
            expect(page.locator("#motion-library")).to_be_hidden(timeout=30000)
            expect(page.locator("#sample")).to_contain_text(motions[motion]["name"])
            expect(page.locator("#track-info")).to_contain_text(f"{motions[motion]['frames']} frames")
            expect(page.locator("#selection-start")).to_have_value("")
            assert page.locator("#timeline").get_attribute("max") == str(motions[motion]["duration_s"]).removesuffix(".0")

        def original():
            page.locator("#original").click()
            expect(page.locator("#editing-base")).to_have_text("Editing: Original")

        def version(track):
            page.locator("#version-history").select_option(track["id"])
            expect(page.locator("#editing-base")).to_contain_text(f"Version {track['number']}")

        a = edit("Crop from 1 to 7 seconds.")["track"]
        assert a["number"] == 1 and a["parent_number"] == 0 and a["qpos"] == source["qpos"][50:350]
        expect(page.locator("#editing-base")).to_contain_text("Version 1")
        b = edit("Speed up the whole motion by 25%.")["track"]
        assert b["number"] == 2 and b["parent"] == a["id"] and b["fps"] == 62.5 and b["qpos"] == a["qpos"]
        original()
        c = edit("Crop from 2 to 4 seconds.")["track"]
        assert c["number"] == 3 and c["parent"] == "original" and c["qpos"] == source["qpos"][100:200]
        expect(page.locator("#editing-base")).to_contain_text("Version 3")
        version(a)
        d = edit("Crop from 1 to 3 seconds.")["track"]
        assert d["number"] == 4 and d["parent"] == a["id"] and d["qpos"] == a["qpos"][50:150]
        expect(page.locator("#editing-base")).to_contain_text("Based on Version 1")
        page.locator("#reset").click()
        expect(page.locator("#editing-base")).to_contain_text("Version 4")

        page.locator("#sample").click()
        page.locator("#motion-category").select_option("Dance")
        page.locator("#motion-search").fill("macarena")
        expect(page.locator("#motion-results li")).to_have_count(2)
        page.screenshot(path=str(output / "motion-library.png"))
        page.locator("#library-close").click()
        dance = next(k for k in motions if k.startswith("sonic-macarena"))
        choose(dance)
        one = edit("Crop from 0 to 1 seconds.")["track"]
        assert one["number"] == 1 and one["motion_id"] == dance
        expect(page.locator("#editing-base")).to_contain_text("Version 1")
        choose(source["motion_id"])
        assert page.locator("#version-history option").count() >= 5
        page.locator("#selection-start").fill("0.5")
        page.locator("#selection-end").fill("1.5")
        pending = edit("Replace the first 2 seconds with a person slowly waving both hands.")
        assert pending["status"] == "pending", pending
        choose(dance)
        if page.locator("#play").get_attribute("aria-label") == "Pause":
            page.locator("#play").click()
        page.locator("#selection-start").fill("0.5")
        page.locator("#selection-end").fill("1.0")
        expect(page.locator("#status")).to_contain_text("Edit complete", timeout=180000)
        expect(page.locator("#sample")).to_contain_text(motions[dance]["name"])
        expect(page.locator("#play")).to_have_attribute("aria-label", "Play")
        expect(page.locator("#selection-start")).to_have_value("0.5")
        done = page.request.get(url+"api/jobs/"+pending["job"]).json()
        assert done["track"]["motion_id"] == source["motion_id"] and done["track"]["parent"] == "original"
        choose(source["motion_id"])
        expect(page.locator(f'#version-history option[value="{done["track"]["id"]}"]')).to_have_count(1)
        page.screenshot(path=str(output / "version-branches.png"))

        for motion in [next(k for k,v in motions.items() if v["category"] == category and k.startswith("contact-"))
                       for category in ("Chair & sitting", "Table & objects", "Running")]:
            choose(motion)
        assert not errors, errors
        (output/"summary.json").write_text(json.dumps({
            "browser": chromium.version, "catalog_count": len(catalog), "page_errors": errors,
            "twice_edited_source": dance, "default_id": source["motion_id"],
            "branches": [{k:v for k,v in track.items() if k!="qpos"} for track in (a,b,c,d)],
            "generation": {k:v for k,v in done["track"].items() if k!="qpos"},
            "view_play_pause_selection_preserved": True,
        }, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--url", default="http://127.0.0.1:29867/")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    run(args.url, args.output)
